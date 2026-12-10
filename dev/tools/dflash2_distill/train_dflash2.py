#!/usr/bin/env python3
"""Self-distillation fine-tuning of DFlash2DraftModel on MLX GPU using Splash captured hidden states."""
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
DRAFT_OUT = LAB / "models/dflash2-qwen4-35b-a3b-uncen-v1"

NUM_MASKS = BLOCK_SIZE - 1  # rows 1..7 predict ids[p+1 .. p+7]
POS_WEIGHTS = mx.array([math.exp(-k / 4.0) for k in range(NUM_MASKS)], dtype=mx.float32)
POS_WEIGHTS = POS_WEIGHTS / mx.sum(POS_WEIGHTS)


def load_dataset():
    meta_path = DATA_DIR / "on_policy_corpus.jsonl"
    items = []
    with open(meta_path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            obj = json.loads(line)
            cap_path = SEQ_DIR / f"seq_{idx:03d}.cap.bf16"
            if not cap_path.exists():
                continue
            ids = obj["token_ids"]
            plen = obj["prompt_len"]
            # Ensure enough completion tokens for at least 4 blocks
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
    # Zero-copy view as MLX bfloat16 via uint16 -> view(bfloat16)
    return mx.array(raw).view(mx.bfloat16)


def eval_split(model: DFlash2DraftModel, head: TargetSharedHead, val_items):
    pos_top1 = np.zeros(NUM_MASKS, dtype=np.float64)
    pos_top4 = np.zeros(NUM_MASKS, dtype=np.float64)
    pos_total = 0
    total_loss = 0.0
    for item in val_items:
        ids = item["ids"]
        plen = item["prompt_len"]
        cap = load_cap_bf16(item["cap_path"], len(ids))
        kv = model.precompute_context(cap)
        anchors = list(range(plen, len(ids) - BLOCK_SIZE, 16))[:12]
        for p in anchors:
            prop_ids = mx.array([ids[p]] + [MASK_TOKEN_ID] * NUM_MASKS, dtype=mx.int32)
            emb = head.embed(prop_ids)
            h = model.forward_block(emb, kv, p)
            logits = head.lm_head(h)[1:]  # [7, V]
            targets = mx.array(ids[p + 1 : p + BLOCK_SIZE], dtype=mx.int32)
            losses = nn.losses.cross_entropy(logits, targets, reduction="none")
            loss = mx.sum(losses * POS_WEIGHTS)
            top4 = mx.argpartition(-logits, kth=4, axis=-1)[:, :4]
            preds = mx.argmax(logits, axis=-1)
            mx.eval(loss, preds, top4)
            total_loss += float(loss.item())
            preds_np = np.array(preds)
            top4_np = np.array(top4)
            targs_np = np.array(ids[p + 1 : p + BLOCK_SIZE])
            pos_top1 += (preds_np == targs_np)
            pos_top4 += np.any(top4_np == targs_np[:, None], axis=-1)
            pos_total += 1
    acc1 = pos_top1 / max(pos_total, 1)
    acc4 = pos_top4 / max(pos_total, 1)
    return total_loss / max(pos_total, 1), acc1, acc4


def clip_grads(grads, max_norm=1.0):
    from mlx.utils import tree_flatten, tree_unflatten
    flat = tree_flatten(grads)
    sq_sum = sum(mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for _, g in flat)
    norm = mx.sqrt(sq_sum + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / norm)
    clipped = [(k, (g.astype(mx.float32) * scale).astype(g.dtype)) for k, g in flat]
    return tree_unflatten(clipped), norm


def main():
    random.seed(42)
    np.random.seed(42)

    items = load_dataset()
    print(f"Loaded {len(items)} captured sequences.", flush=True)
    # Hold out every 10th sequence (6 val sequences spanning all 5 domains)
    val_items = [it for i, it in enumerate(items) if i % 10 == 9]
    train_items = [it for i, it in enumerate(items) if i % 10 != 9]
    print(f"Split: {len(train_items)} train / {len(val_items)} val", flush=True)

    model = DFlash2DraftModel()
    extra = load_draft_weights(model, str(DRAFT_SRC / "model.safetensors"))
    head = TargetSharedHead(str(TARGET_DIR))

    # Step 0 sanity & baseline check
    t0 = time.perf_counter()
    v_loss, v_acc1, v_acc4 = eval_split(model, head, val_items)
    print(
        f"[EPOCH 0 BASELINE] val_loss={v_loss:.4f} | top1@1..4={v_acc1[0]:.3f},{v_acc1[1]:.3f},{v_acc1[2]:.3f},{v_acc1[3]:.3f} | "
        f"top4@1..4={v_acc4[0]:.3f},{v_acc4[1]:.3f},{v_acc4[2]:.3f},{v_acc4[3]:.3f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    if v_acc1[0] < 0.25:
        print("ABORT: Step-0 acc@1 < 0.25 indicates alignment mismatch!", flush=True)
        sys.exit(1)

    best_loss = v_loss

    epochs = 2
    blocks_per_seq = 16
    total_steps = epochs * len(train_items)
    lr_schedule = optim.cosine_decay(1.5e-5, total_steps, 2.0e-6)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.05)

    def seq_loss_fn(model, cap, prop_embeds_list, targets_list, anchors):
        kv = model.precompute_context(cap)
        acc_loss = mx.array(0.0, dtype=mx.float32)
        for emb, targs, p in zip(prop_embeds_list, targets_list, anchors):
            h = model.forward_block(emb, kv, p)
            logits = head.lm_head(h)[1:]  # [7, V]
            losses = nn.losses.cross_entropy(logits, targs, reduction="none")
            acc_loss = acc_loss + mx.sum(losses * POS_WEIGHTS)
        return acc_loss / len(anchors)

    loss_and_grad = nn.value_and_grad(model, seq_loss_fn)

    DRAFT_OUT.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "configuration.json", "LICENSE", "README.md"):
        src_f = DRAFT_SRC / fn
        if src_f.exists():
            shutil.copy2(src_f, DRAFT_OUT / fn)

    step = 0
    for ep in range(1, epochs + 1):
        random.shuffle(train_items)
        ep_loss = 0.0
        t_ep = time.perf_counter()
        for item in train_items:
            ids = item["ids"]
            plen = item["prompt_len"]
            max_p = len(ids) - BLOCK_SIZE - 1
            pool = list(range(plen, max_p + 1))
            k = min(blocks_per_seq, len(pool))
            anchors = sorted(random.sample(pool, k))

            cap = load_cap_bf16(item["cap_path"], len(ids))
            prop_embeds_list = []
            targets_list = []
            for p in anchors:
                prop_ids = mx.array([ids[p]] + [MASK_TOKEN_ID] * NUM_MASKS, dtype=mx.int32)
                prop_embeds_list.append(head.embed(prop_ids))
                targets_list.append(mx.array(ids[p + 1 : p + BLOCK_SIZE], dtype=mx.int32))

            loss, grads = loss_and_grad(model, cap, prop_embeds_list, targets_list, anchors)
            grads, gnorm = clip_grads(grads, max_norm=1.0)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            ep_loss += float(loss.item())
            step += 1

        v_loss, v_acc1, v_acc4 = eval_split(model, head, val_items)
        improved = v_loss < best_loss
        marker = " *BEST*" if improved else ""
        print(
            f"[EPOCH {ep}/{epochs}] train_loss={ep_loss/len(train_items):.4f} | val_loss={v_loss:.4f} | "
            f"top1@1..4={v_acc1[0]:.3f},{v_acc1[1]:.3f},{v_acc1[2]:.3f},{v_acc1[3]:.3f} | "
            f"top4@1..4={v_acc4[0]:.3f},{v_acc4[1]:.3f},{v_acc4[2]:.3f},{v_acc4[3]:.3f} | "
            f"time={time.perf_counter()-t_ep:.1f}s{marker}",
            flush=True,
        )
        if improved:
            best_loss = v_loss
            save_draft_weights(model, extra, str(DRAFT_OUT / "model.safetensors"))

    print(f"TRAINING COMPLETE! Best val_loss={best_loss:.4f}, saved to {DRAFT_OUT}", flush=True)


if __name__ == "__main__":
    main()
