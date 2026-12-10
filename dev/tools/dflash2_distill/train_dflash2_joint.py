#!/usr/bin/env python3
"""Joint self-distillation of DFlash2DraftModel + CandidateSelector (bigram edge codebooks)
on 300 on-policy sequences (Chinese-heavy) using MLX GPU.
"""
import json, math, random, shutil, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draft_mlx import (
    DFlash2DraftModel,
    TargetSharedHead,
    load_draft_weights,
    save_draft_weights,
    MASK_TOKEN_ID,
    BLOCK_SIZE,
)

LAB = Path("/Users/audrey/.gemini/antigravity/scratch/qwen4-local-lab")
DATA_DIR = LAB / "dflash2-distill/data"
SEQ_DIR = DATA_DIR / "seqs"
DRAFT_SRC = LAB / "models/dflash2-qwen4-35b-a3b"
TARGET_DIR = LAB / "models/omlx/qwen4-35b-a3b-uncen-mlx"
DRAFT_OUT = LAB / "models/dflash2-qwen4-35b-a3b-zh-v2"

NUM_MASKS = BLOCK_SIZE - 1
TOP_K = 16
POS_WEIGHTS = mx.array([math.exp(-k / 4.0) for k in range(NUM_MASKS)], dtype=mx.float32)
POS_WEIGHTS = POS_WEIGHTS / mx.sum(POS_WEIGHTS)


def load_dataset():
    meta_path = DATA_DIR / "on_policy_corpus_v2.jsonl"
    items = []
    with open(meta_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            obj = json.loads(line)
            cap_path = SEQ_DIR / f"seq_{idx:03d}.cap.bf16"
            if not cap_path.exists():
                continue
            ids = obj["token_ids"]
            plen = obj["prompt_len"]
            if len(ids) - plen < 20:
                continue
            items.append({
                "idx": idx,
                "ids": ids,
                "prompt_len": plen,
                "cap_path": cap_path,
            })
    return items


def load_cap_bf16(path: Path, seq_len: int) -> mx.array:
    raw = np.fromfile(path, dtype=np.uint16).reshape(seq_len, 10240)
    return mx.array(raw).view(mx.bfloat16)


def build_cand_set(unary_logits: mx.array, targets: mx.array):
    """For each of 7 slots, take top-16 candidate IDs from unary_logits (stopped grad)
    and ensure the true target is present; returns (cand_ids [7, 16], true_slot [7]).
    """
    # Argpartition top-16 on GPU, no gradient through discrete selection
    u_det = mx.stop_gradient(unary_logits)
    top_ids = mx.argpartition(-u_det, kth=TOP_K, axis=-1)[:, :TOP_K]  # [7, 16]
    t_col = targets[:, None]                                          # [7, 1]
    hit = (top_ids == t_col)                                          # [7, 16]
    has_hit = mx.any(hit, axis=-1)                                    # [7]
    # If target is not in top-16, put it in slot 15
    last_col = mx.where(has_hit, top_ids[:, TOP_K - 1], targets)
    cand_ids = mx.concatenate([top_ids[:, :TOP_K - 1], last_col[:, None]], axis=-1)
    true_slot = mx.argmax((cand_ids == t_col).astype(mx.int32), axis=-1)
    return cand_ids, true_slot


def smooth_ce(logits: mx.array, targets: mx.array, eps: float = 0.05) -> mx.array:
    """Label-smoothed cross-entropy to prevent over-sharpening logits."""
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(log_probs, targets[:, None], axis=-1).squeeze(-1)
    smooth = -mx.mean(log_probs, axis=-1)
    return (1.0 - eps) * nll + eps * smooth


def eval_split(model: DFlash2DraftModel, head: TargetSharedHead, val_items):
    u_top1 = np.zeros(NUM_MASKS, dtype=np.float64)
    j_top1 = np.zeros(NUM_MASKS, dtype=np.float64)
    total_u_loss = 0.0
    total_j_loss = 0.0
    n_blocks = 0
    for item in val_items:
        ids = item["ids"]
        plen = item["prompt_len"]
        cap = load_cap_bf16(item["cap_path"], len(ids))
        kv = model.precompute_context(cap)
        anchors = list(range(plen, len(ids) - BLOCK_SIZE, 16))[:12]
        for p in anchors:
            prop_ids = mx.array([ids[p]] + [MASK_TOKEN_ID] * NUM_MASKS, dtype=mx.int32)
            emb = head.embed(prop_ids)
            h_all = model.forward_block(emb, kv, p)
            h_mask = h_all[1:]                              # [7, 2048]
            unary = head.lm_head(h_mask)                    # [7, V]
            targets = mx.array(ids[p + 1 : p + BLOCK_SIZE], dtype=mx.int32)
            preds_in = mx.array(ids[p : p + NUM_MASKS], dtype=mx.int32)

            u_loss = mx.sum(nn.losses.cross_entropy(unary, targets, reduction="none") * POS_WEIGHTS)
            cand_ids, true_slot = build_cand_set(unary, targets)
            u_cands = mx.take_along_axis(unary, cand_ids, axis=-1)  # [7, 16]
            edges = model.candidate_selector.edge_scores(h_mask, preds_in, cand_ids)
            joint_cands = u_cands + edges
            j_loss = mx.sum(nn.losses.cross_entropy(joint_cands, true_slot, reduction="none") * POS_WEIGHTS)

            u_pred = mx.argmax(unary, axis=-1)
            j_best_slot = mx.argmax(joint_cands, axis=-1)
            j_pred = mx.take_along_axis(cand_ids, j_best_slot[:, None], axis=-1).squeeze(-1)
            mx.eval(u_loss, j_loss, u_pred, j_pred)

            total_u_loss += float(u_loss.item())
            total_j_loss += float(j_loss.item())
            t_np = np.array(ids[p + 1 : p + BLOCK_SIZE])
            u_top1 += (np.array(u_pred) == t_np)
            j_top1 += (np.array(j_pred) == t_np)
            n_blocks += 1

    u_acc = u_top1 / max(n_blocks, 1)
    j_acc = j_top1 / max(n_blocks, 1)
    # Joint expected chain length (1 anchor + prod of joint conditional top-1 accuracies)
    chain = 1.0
    exp_tok = 1.0
    for a in j_acc:
        chain *= a
        exp_tok += chain
    return total_u_loss / max(n_blocks, 1), total_j_loss / max(n_blocks, 1), u_acc, j_acc, exp_tok


def clip_grads(grads, max_norm=1.0):
    from mlx.utils import tree_flatten, tree_unflatten
    flat = tree_flatten(grads)
    sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for _, g in flat)
    norm = mx.sqrt(sq_sum + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / norm)
    clipped = [(k, (g.astype(mx.float32) * scale).astype(g.dtype)) for k, g in flat]
    return tree_unflatten(clipped), norm


def main():
    random.seed(2026)
    np.random.seed(2026)

    items = load_dataset()
    print(f"Loaded {len(items)} captured sequences for JOINT v2 training.", flush=True)
    val_items = [it for i, it in enumerate(items) if i % 10 == 9]
    train_items = [it for i, it in enumerate(items) if i % 10 != 9]
    print(f"Split: {len(train_items)} train / {len(val_items)} val", flush=True)

    model = DFlash2DraftModel()
    extra = load_draft_weights(model, str(DRAFT_SRC / "model.safetensors"))
    head = TargetSharedHead(str(TARGET_DIR))

    t0 = time.perf_counter()
    u_l, j_l, u_acc, j_acc, exp_t = eval_split(model, head, val_items)
    print(
        f"[EPOCH 0 BASELINE] u_loss={u_l:.4f} j_loss={j_l:.4f} | exp_joint={exp_t:.2f} | "
        f"unary@1..4={u_acc[0]:.3f},{u_acc[1]:.3f},{u_acc[2]:.3f},{u_acc[3]:.3f} | "
        f"JOINT@1..4={j_acc[0]:.3f},{j_acc[1]:.3f},{j_acc[2]:.3f},{j_acc[3]:.3f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    if j_acc[0] < 0.25:
        print("ABORT: Step-0 joint acc@1 < 0.25!", flush=True)
        sys.exit(1)

    best_score = j_l + 0.3 * u_l
    epochs = 2
    blocks_per_seq = 16
    total_steps = epochs * len(train_items)
    lr_schedule = optim.cosine_decay(1.5e-5, total_steps, 2.0e-6)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.04)

    def seq_loss_fn(model, cap, prop_embeds_list, targets_list, preds_list, anchors):
        kv = model.precompute_context(cap)
        acc_loss = mx.array(0.0, dtype=mx.float32)
        for emb, targs, preds_in, p in zip(prop_embeds_list, targets_list, preds_list, anchors):
            h_mask = model.forward_block(emb, kv, p)[1:]
            unary = head.lm_head(h_mask)
            u_loss = mx.sum(smooth_ce(unary, targs, eps=0.04) * POS_WEIGHTS)
            cand_ids, true_slot = build_cand_set(unary, targs)
            u_cands = mx.take_along_axis(unary, cand_ids, axis=-1)
            edges = model.candidate_selector.edge_scores(h_mask, preds_in, cand_ids)
            j_loss = mx.sum(nn.losses.cross_entropy(u_cands + edges, true_slot, reduction="none") * POS_WEIGHTS)
            acc_loss = acc_loss + (u_loss + 0.6 * j_loss)
        return acc_loss / len(anchors)

    loss_and_grad = nn.value_and_grad(model, seq_loss_fn)

    DRAFT_OUT.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "configuration.json", "LICENSE", "README.md"):
        src_f = DRAFT_SRC / fn
        if src_f.exists():
            shutil.copy2(src_f, DRAFT_OUT / fn)

    for ep in range(1, epochs + 1):
        random.shuffle(train_items)
        ep_loss = 0.0
        t_ep = time.perf_counter()
        for step_i, item in enumerate(train_items, 1):
            ids = item["ids"]
            plen = item["prompt_len"]
            max_p = len(ids) - BLOCK_SIZE
            pool = list(range(plen, max_p + 1))
            k = min(blocks_per_seq, len(pool))
            anchors = sorted(random.sample(pool, k))

            cap = load_cap_bf16(item["cap_path"], len(ids))
            prop_embeds_list, targets_list, preds_list = [], [], []
            for p in anchors:
                prop_ids = mx.array([ids[p]] + [MASK_TOKEN_ID] * NUM_MASKS, dtype=mx.int32)
                prop_embeds_list.append(head.embed(prop_ids))
                targets_list.append(mx.array(ids[p + 1 : p + BLOCK_SIZE], dtype=mx.int32))
                preds_list.append(mx.array(ids[p : p + NUM_MASKS], dtype=mx.int32))

            loss, grads = loss_and_grad(model, cap, prop_embeds_list, targets_list, preds_list, anchors)
            grads, _ = clip_grads(grads, max_norm=1.0)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            ep_loss += float(loss.item())
            if step_i % 90 == 0:
                print(f"  ep {ep} step {step_i}/{len(train_items)} avg_loss={ep_loss/step_i:.4f}", flush=True)

        u_l, j_l, u_acc, j_acc, exp_t = eval_split(model, head, val_items)
        score = j_l + 0.3 * u_l
        improved = score < best_score
        marker = " *BEST*" if improved else ""
        print(
            f"[EPOCH {ep}/{epochs}] train={ep_loss/len(train_items):.4f} | u_loss={u_l:.4f} j_loss={j_l:.4f} | "
            f"exp_joint={exp_t:.2f} | JOINT@1..4={j_acc[0]:.3f},{j_acc[1]:.3f},{j_acc[2]:.3f},{j_acc[3]:.3f} | "
            f"time={(time.perf_counter()-t_ep)/60:.1f}m{marker}",
            flush=True,
        )
        if improved:
            best_score = score
            save_draft_weights(model, extra, str(DRAFT_OUT / "model.safetensors"))

    print(f"JOINT V2 COMPLETE! Best composite={best_score:.4f}, saved to {DRAFT_OUT}", flush=True)


if __name__ == "__main__":
    main()
