#!/usr/bin/env python3
"""Exact MLX implementation of Splash's DFlash2DraftModel (5-layer Qwen3 + dynamic 2-tap conv).
Matches runtime/model/DFlashDraft.cpp and runtime/metal/kernels/decode/draft.metal.
"""
import json, math
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn

MASK_TOKEN_ID = 248077
BLOCK_SIZE = 8
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 6144
NUM_LAYERS = 5
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 128
CONV_GROUP_SIZE = 16
ROPE_THETA = 10_000_000.0
RMS_EPS = 1e-6


def rms_norm(x: mx.array, weight: mx.array, eps: float = RMS_EPS) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv).astype(x.dtype) * weight


def apply_neox_rope(x: mx.array, positions: mx.array, theta: float = ROPE_THETA) -> mx.array:
    """x: [..., seq, heads, head_dim], positions: [seq]"""
    half = HEAD_DIM // 2
    freqs = 1.0 / (theta ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / HEAD_DIM)))
    angles = positions.astype(mx.float32)[:, None] * freqs[None, :]  # [seq, half]
    cos = mx.cos(angles)[:, None, :]  # [seq, 1, half]
    sin = mx.sin(angles)[:, None, :]
    xf = x.astype(mx.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return mx.concatenate([out1, out2], axis=-1).astype(x.dtype)


class DynamicConv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_kernel = mx.zeros((2, 2, HIDDEN_SIZE), dtype=mx.bfloat16)
        self.kernel_projection = nn.Linear(HIDDEN_SIZE, 512, bias=False)

    def dynamic_weights(self, normed: mx.array) -> mx.array:
        # normed: [R, 2048] -> dyn: [R, 2, 2, 128]
        dyn = self.kernel_projection(normed)
        return dyn.reshape(normed.shape[0], 2, 2, HIDDEN_SIZE // CONV_GROUP_SIZE)

    def prepare(self, normed: mx.array, dyn: mx.array) -> mx.array:
        # kind = 0
        w0 = self.base_kernel[0, 0][None, :] + mx.repeat(dyn[:, 0, 0, :], CONV_GROUP_SIZE, axis=-1)
        w1 = self.base_kernel[0, 1][None, :] + mx.repeat(dyn[:, 0, 1, :], CONV_GROUP_SIZE, axis=-1)
        prev = mx.concatenate([mx.zeros((1, HIDDEN_SIZE), dtype=normed.dtype), normed[:-1]], axis=0)
        return (normed.astype(mx.float32) * w0.astype(mx.float32) +
                prev.astype(mx.float32) * w1.astype(mx.float32)).astype(normed.dtype)

    def residual(self, projected: mx.array, dyn: mx.array, res: mx.array) -> mx.array:
        # kind = 1
        w0 = self.base_kernel[1, 0][None, :] + mx.repeat(dyn[:, 1, 0, :], CONV_GROUP_SIZE, axis=-1)
        w1 = self.base_kernel[1, 1][None, :] + mx.repeat(dyn[:, 1, 1, :], CONV_GROUP_SIZE, axis=-1)
        prev = mx.concatenate([mx.zeros((1, HIDDEN_SIZE), dtype=projected.dtype), projected[:-1]], axis=0)
        out = (res.astype(mx.float32) +
               projected.astype(mx.float32) * w0.astype(mx.float32) +
               prev.astype(mx.float32) * w1.astype(mx.float32))
        return out.astype(projected.dtype)


class DraftAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN_SIZE, NUM_Q_HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(NUM_Q_HEADS * HEAD_DIM, HIDDEN_SIZE, bias=False)
        self.q_norm = mx.ones((HEAD_DIM,), dtype=mx.bfloat16)
        self.k_norm = mx.ones((HEAD_DIM,), dtype=mx.bfloat16)

    def project_context_kv(self, ctx_h: mx.array):
        # ctx_h: [C, 2048]
        C = ctx_h.shape[0]
        k = self.k_proj(ctx_h).reshape(C, NUM_KV_HEADS, HEAD_DIM)
        v = self.v_proj(ctx_h).reshape(C, NUM_KV_HEADS, HEAD_DIM)
        k = rms_norm(k, self.k_norm)
        k = apply_neox_rope(k, mx.arange(C, dtype=mx.int32))
        return k, v  # [C, 2, 128]

    def __call__(self, x: mx.array, k_ctx: mx.array, v_ctx: mx.array, start_pos: int) -> mx.array:
        # x: [R, 2048], k_ctx/v_ctx: [start_pos, 2, 128]
        R = x.shape[0]
        q = self.q_proj(x).reshape(R, NUM_Q_HEADS, HEAD_DIM)
        kp = self.k_proj(x).reshape(R, NUM_KV_HEADS, HEAD_DIM)
        vp = self.v_proj(x).reshape(R, NUM_KV_HEADS, HEAD_DIM)

        q = rms_norm(q, self.q_norm)
        kp = rms_norm(kp, self.k_norm)
        pos = mx.arange(start_pos, start_pos + R, dtype=mx.int32)
        q = apply_neox_rope(q, pos)
        kp = apply_neox_rope(kp, pos)

        k_all = mx.concatenate([k_ctx, kp], axis=0)  # [C+R, 2, 128]
        v_all = mx.concatenate([v_ctx, vp], axis=0)

        # GQA repeat: 2 -> 16 heads
        repeat_factor = NUM_Q_HEADS // NUM_KV_HEADS
        k_exp = mx.repeat(k_all, repeat_factor, axis=1)  # [C+R, 16, 128]
        v_exp = mx.repeat(v_all, repeat_factor, axis=1)

        # [16, R, 128] @ [16, 128, C+R] -> [16, R, C+R]
        q_t = q.transpose(1, 0, 2).astype(mx.float32)
        k_t = k_exp.transpose(1, 2, 0).astype(mx.float32)
        v_t = v_exp.transpose(1, 0, 2).astype(mx.float32)

        scores = (q_t @ k_t) * (1.0 / math.sqrt(HEAD_DIM))

        # Causal mask within the R proposal rows (all C context tokens visible)
        # row i can attend to 0 .. start_pos + i
        C = k_ctx.shape[0]
        q_idx = mx.arange(R)[:, None] + C
        k_idx = mx.arange(C + R)[None, :]
        mask = mx.where(k_idx <= q_idx, 0.0, -1e9)
        scores = scores + mask[None, :, :]

        probs = mx.softmax(scores, axis=-1)
        out = (probs @ v_t).transpose(1, 0, 2).reshape(R, NUM_Q_HEADS * HEAD_DIM).astype(x.dtype)
        return self.o_proj(out)


class DraftMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.up_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = mx.ones((HIDDEN_SIZE,), dtype=mx.bfloat16)
        self.post_attention_layernorm = mx.ones((HIDDEN_SIZE,), dtype=mx.bfloat16)
        self.attention_conv = DynamicConv2()
        self.self_attn = DraftAttention()
        self.mlp_conv = DynamicConv2()
        self.mlp = DraftMLP()

    def __call__(self, h: mx.array, k_ctx: mx.array, v_ctx: mx.array, start_pos: int) -> mx.array:
        normed = rms_norm(h, self.input_layernorm)
        dyn_a = self.attention_conv.dynamic_weights(normed)
        conv_a = self.attention_conv.prepare(normed, dyn_a)
        attn_out = self.self_attn(conv_a, k_ctx, v_ctx, start_pos)
        res = self.attention_conv.residual(attn_out, dyn_a, h)

        normed_m = rms_norm(res, self.post_attention_layernorm)
        dyn_m = self.mlp_conv.dynamic_weights(normed_m)
        conv_m = self.mlp_conv.prepare(normed_m, dyn_m)
        mlp_out = self.mlp(conv_m)
        return self.mlp_conv.residual(mlp_out, dyn_m, res)


class CandidateSelector(nn.Module):
    """Exact MLX port of Splash's draft_select_edges (sampling.metal:1348-1366)."""
    def __init__(self, vocab_size: int = 248320, rank: int = 256):
        super().__init__()
        self.hidden_projection = nn.Linear(HIDDEN_SIZE, rank, bias=False)
        self.predecessor_codebook = mx.zeros((vocab_size, rank), dtype=mx.bfloat16)
        self.successor_codebook = mx.zeros((vocab_size, rank), dtype=mx.bfloat16)

    def edge_scores(self, final_hidden_rows: mx.array, pred_ids: mx.array, cand_ids: mx.array) -> mx.array:
        """
        final_hidden_rows: [7, 2048] (rows 1..7 of final_hidden after final norm)
        pred_ids:          [7] int32 (true predecessor token id for each slot)
        cand_ids:          [7, K] int32 (candidate token ids for each slot)
        Returns edge scores [7, K] float32.
        """
        row_h = self.hidden_projection(final_hidden_rows).astype(mx.float32)          # [7, 256]
        pred_vec = self.predecessor_codebook[pred_ids].astype(mx.float32)             # [7, 256]
        ctx = pred_vec * row_h                                                        # [7, 256]
        succ_vec = self.successor_codebook[cand_ids].astype(mx.float32)               # [7, K, 256]
        return mx.sum(ctx[:, None, :] * succ_vec, axis=-1)                            # [7, K]


class DFlash2DraftModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(HIDDEN_SIZE * 5, HIDDEN_SIZE, bias=False)
        self.hidden_norm = mx.ones((HIDDEN_SIZE,), dtype=mx.bfloat16)
        self.layers = [DraftLayer() for _ in range(NUM_LAYERS)]
        self.norm = mx.ones((HIDDEN_SIZE,), dtype=mx.bfloat16)
        self.candidate_selector = CandidateSelector()

    def precompute_context(self, captured_hidden: mx.array):
        """captured_hidden: [L, 10240] bfloat16 -> list of (k_ctx, v_ctx) per layer."""
        ctx_h = rms_norm(self.fc(captured_hidden), self.hidden_norm)
        kv_list = []
        for layer in self.layers:
            kv_list.append(layer.self_attn.project_context_kv(ctx_h))
        return kv_list

    def forward_block(self, proposal_embeds: mx.array, kv_list, start_pos: int) -> mx.array:
        """proposal_embeds: [8, 2048], kv_list from precompute_context sliced to [:start_pos]."""
        h = proposal_embeds
        for i, layer in enumerate(self.layers):
            k_full, v_full = kv_list[i]
            h = layer(h, k_full[:start_pos], v_full[:start_pos], start_pos)
        return rms_norm(h, self.norm)


def load_draft_weights(model: DFlash2DraftModel, safetensors_path: str):
    """Load ALL DFlash2 safetensors (including candidate_selector) into MLX module."""
    raw = mx.load(safetensors_path)
    extra = {}
    updates = {}
    for k, v in raw.items():
        if k == "hidden_norm.weight":
            updates["hidden_norm"] = v
        elif k == "norm.weight":
            updates["norm"] = v
        elif k.endswith("input_layernorm.weight"):
            updates[k[:-7]] = v
        elif k.endswith("post_attention_layernorm.weight"):
            updates[k[:-7]] = v
        elif k.endswith("q_norm.weight") or k.endswith("k_norm.weight"):
            updates[k[:-7]] = v
        else:
            updates[k] = v
    model.load_weights(list(updates.items()), strict=True)
    return extra


def save_draft_weights(model: DFlash2DraftModel, extra: dict, out_path: str):
    """Save MLX DFlash2 back to exact Splash/HF safetensors key layout in BF16."""
    from mlx.utils import tree_flatten
    out = dict(extra)
    for k, v in tree_flatten(model.parameters()):
        v_bf16 = v.astype(mx.bfloat16)
        if k in ("hidden_norm", "norm") or k.endswith(("input_layernorm", "post_attention_layernorm", "q_norm", "k_norm")):
            out[k + ".weight"] = v_bf16
        else:
            out[k] = v_bf16
    mx.save_safetensors(out_path, out)


class TargetSharedHead:
    """Loads ONLY embed_tokens and lm_head from quantized MLX target model (~350 MB)."""
    def __init__(self, target_dir: str):
        tdir = Path(target_dir)
        with open(tdir / "model.safetensors.index.json") as f:
            wm = json.load(f)["weight_map"]
        with open(tdir / "config.json") as f:
            qcfg = json.load(f).get("quantization", {})
        self.group_size = qcfg.get("group_size", 64)
        self.bits = qcfg.get("bits", 4)

        emb_file = tdir / wm["language_model.model.embed_tokens.weight"]
        head_file = tdir / wm["language_model.lm_head.weight"]

        emb_shard = mx.load(str(emb_file))
        self.emb_w = emb_shard["language_model.model.embed_tokens.weight"]
        self.emb_s = emb_shard["language_model.model.embed_tokens.scales"]
        self.emb_b = emb_shard["language_model.model.embed_tokens.biases"]
        # Infer bits from packed shape
        self.emb_bits = (self.emb_w.shape[1] * 32) // HIDDEN_SIZE

        head_shard = emb_shard if head_file == emb_file else mx.load(str(head_file))
        self.head_w = head_shard["language_model.lm_head.weight"]
        self.head_s = head_shard["language_model.lm_head.scales"]
        self.head_b = head_shard["language_model.lm_head.biases"]
        self.head_bits = (self.head_w.shape[1] * 32) // HIDDEN_SIZE
        # Clear unneeded shard refs
        del emb_shard, head_shard
        mx.eval(self.emb_w, self.emb_s, self.emb_b, self.head_w, self.head_s, self.head_b)

    def embed(self, token_ids: mx.array) -> mx.array:
        w = self.emb_w[token_ids]
        s = self.emb_s[token_ids]
        b = self.emb_b[token_ids]
        return mx.dequantize(w, s, b, group_size=self.group_size, bits=self.emb_bits).astype(mx.bfloat16)

    def lm_head(self, hidden: mx.array) -> mx.array:
        # hidden: [R, 2048] -> logits: [R, 248320]
        return mx.quantized_matmul(
            hidden, self.head_w, self.head_s, self.head_b,
            transpose=True, group_size=self.group_size, bits=self.head_bits
        ).astype(mx.float32)
