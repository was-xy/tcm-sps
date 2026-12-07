"""Train and evaluate temporal readout heads on cached frozen OlmoEarth-v1.2 tokens.

Unified readout protocol: AdamW (lr=1e-3, weight_decay=1e-2, no decay on ndim < 2
or query parameters), lr x 0.1 at 5/6 of total steps, batch size 8, FP32 (TF32
disabled), cross-entropy over 19 classes (void ignored), max(30 epochs, 1500 steps),
~25 validation evaluations; best validation-mIoU checkpoint evaluated on test fold.
"""

import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as tdata

from fm.config import FOLDS, IGNORE, JOINT, N_CLASSES, budget_path, cache_dir, labels_path, result_path
from fm.data import JointSet, PatchSet, TokenCache, collate, load_labels
from fm.heads import HEADS, Readout, count_parameters

DEFAULTS = dict(
    lrs=(1e-3,), epochs=30, min_steps=1500, n_evals=25, batch=8, weight_decay=1e-2,
    drop_at=5 / 6, gamma=0.1, clip=None, workers=4, dim=128,
)


def confusion(pred, target, n_classes=N_CLASSES):
    keep = target != IGNORE
    idx = target[keep] * n_classes + pred[keep]
    return torch.bincount(idx, minlength=n_classes * n_classes).view(n_classes, n_classes)


def scores(conf):
    conf = conf.double()
    tp = conf.diag()
    union = conf.sum(0) + conf.sum(1) - tp
    iou = torch.where(union > 0, tp / union.clamp(min=1), torch.full_like(tp, float("nan")))
    return {
        "miou": float(np.nanmean(iou.cpu().numpy()) * 100),
        "oa": float(tp.sum() / conf.sum().clamp(min=1) * 100),
        "per_class_iou": [None if math.isnan(v) else round(v * 100, 3) for v in iou.tolist()],
    }


class Member:
    def __init__(self, head, lr, readout, steps, args):
        self.head, self.lr, self.model = head, lr, readout
        decay = [p for n, p in readout.named_parameters() if p.ndim >= 2 and "query" not in n]
        rest = [p for n, p in readout.named_parameters() if not (p.ndim >= 2 and "query" not in n)]
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args["weight_decay"]}, {"params": rest, "weight_decay": 0.0}],
            lr=lr,
        )
        drop = int(round(args["drop_at"] * steps))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda step: args["gamma"] if step >= drop else 1.0
        )
        self.best, self.best_state, self.curve = {"miou": -1.0}, None, []
        self.step_ms, self.peak_mb = [], 0.0

    @property
    def key(self):
        return f"{self.head}@{self.lr:g}"


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        v = v.to(device, non_blocking=True)
        out[k] = v.float() if v.dtype == torch.float16 else v
    return out


@torch.no_grad()
def evaluate(members, loader, device, grid):
    confs = {m.key: torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long, device=device) for m in members}
    for m in members:
        m.model.eval()
    for batch in loader:
        batch = to_device(batch, device)
        for m in members:
            pred = m.model(batch["feats"], batch["valid"], batch["times"], grid).argmax(dim=1)
            confs[m.key] += confusion(pred, batch["target"])
    for m in members:
        m.model.train()
    return {k: scores(c) for k, c in confs.items()}


def run(paths, model, regime, condition, fold, seed, heads=None, device="cuda", log=print, **overrides):
    from data.pastis_meta import read_patch_table
    args = dict(DEFAULTS, **overrides)
    joint = regime == JOINT
    cache = TokenCache(cache_dir(paths, model, f"{JOINT}_s2" if joint else regime))
    cache1 = TokenCache(cache_dir(paths, model, f"{JOINT}_s1")) if joint else None
    in_dim = cache.dim + (cache1.dim if joint else 0)
    labels = load_labels(labels_path(paths))
    folds = read_patch_table(paths["pastis_root"])["fold"]
    with open(budget_path(paths, fold, seed, condition), encoding="utf-8") as handle:
        budget = json.load(handle)
    cached = set(cache.index)
    _, val_folds, test_folds = FOLDS[fold]
    train_ids = [p for p in budget["patches"] if p in cached]
    val_ids = sorted(p for p in cached if folds[p] in val_folds)
    test_ids = sorted(p for p in cached if folds[p] in test_folds)
    if not train_ids or not val_ids or not test_ids:
        raise SystemExit(f"[fm] empty split (train {len(train_ids)}, val {len(val_ids)}, test {len(test_ids)})")
    heads = list(heads or HEADS)

    def loader(ids, shuffle, budget_=None, gen=None):
        dataset = JointSet(cache, cache1, labels, ids, budget_) if joint else PatchSet(cache, labels, ids, budget_, False)
        return tdata.DataLoader(
            dataset, batch_size=args["batch"], shuffle=shuffle, generator=gen,
            num_workers=args["workers"], collate_fn=collate,
            pin_memory=str(device).startswith("cuda"), drop_last=False,
            persistent_workers=args["workers"] > 0,
        )

    gen = torch.Generator().manual_seed(seed)
    train_loader = loader(train_ids, True, budget, gen)
    val_loader, test_loader = loader(val_ids, False), loader(test_ids, False)
    per_epoch = len(train_loader)
    steps = max(args["epochs"] * per_epoch, args["min_steps"])
    eval_every = max(per_epoch, steps // args["n_evals"])
    grid = cache.grid
    members = []
    for head in heads:
        h_i = HEADS.index(head)
        for lr in args["lrs"]:
            torch.manual_seed(10007 * seed + 101 * h_i + 7)
            readout = Readout(head, in_dim, N_CLASSES, cache.patch_size, grid, dim=args["dim"]).to(device)
            members.append(Member(head, lr, readout, steps, args))
    log(
        f"[fm] {model} {regime} {condition} fold {fold} seed {seed}: "
        f"train {len(train_ids)} / val {len(val_ids)} / test {len(test_ids)} patches, "
        f"{len(members)} heads, {steps} steps ({per_epoch}/epoch)"
    )
    step, started = 0, time.time()
    cuda = str(device).startswith("cuda")
    while step < steps:
        for batch in train_loader:
            if step >= steps:
                break
            batch = to_device(batch, device)
            labelled = bool((batch["target"] != IGNORE).any())
            for m in members:
                timed = cuda and 5 <= step < 25
                if timed:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                if labelled:
                    logits = m.model(batch["feats"], batch["valid"], batch["times"], grid)
                    loss = F.cross_entropy(logits, batch["target"], ignore_index=IGNORE)
                    m.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if args["clip"]:
                        torch.nn.utils.clip_grad_norm_(m.model.parameters(), args["clip"])
                    m.opt.step()
                m.sched.step()
                if timed:
                    torch.cuda.synchronize()
                    m.step_ms.append((time.perf_counter() - t0) * 1000)
                    m.peak_mb = max(m.peak_mb, torch.cuda.max_memory_allocated() / 2 ** 20)
            step += 1
            if step % eval_every == 0 or step == steps:
                val = evaluate(members, val_loader, device, grid)
                for m in members:
                    s = val[m.key]
                    m.curve.append([step, round(s["miou"], 3)])
                    if s["miou"] > m.best["miou"]:
                        m.best = dict(s, step=step)
                        m.best_state = copy.deepcopy({k: v.detach().cpu() for k, v in m.model.state_dict().items()})
                best = {h: max(x.best["miou"] for x in members if x.head == h) for h in heads}
                log(
                    f"[fm] step {step}/{steps} ({(time.time() - started) / 60:.1f} min) best val mIoU: "
                    + ", ".join(f"{h.split('_')[0]} {v:.2f}" for h, v in best.items())
                )
    selected = []
    for head in heads:
        group = [m for m in members if m.head == head]
        chosen = max(group, key=lambda m: m.best["miou"])
        chosen.model.load_state_dict(chosen.best_state)
        selected.append(chosen)
    test = evaluate(selected, test_loader, device, grid)
    result = {
        "model": model, "regime": regime, "condition": condition, "fold": fold, "seed": seed,
        "splits": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
        "steps": steps, "eval_every": eval_every, "protocol": {k: v for k, v in args.items()},
        "cache": {
            "dim": in_dim, "n_tokens": cache.n_tokens, "patch_size": cache.patch_size,
            "frames_mean": float(np.mean([e["length"] for e in cache.done.values()])),
        },
        "minutes": round((time.time() - started) / 60, 2),
        "heads": {},
    }
    for m in selected:
        result["heads"][m.head] = {
            "lr": m.lr, "val": m.best, "test": test[m.key], "params": count_parameters(m.model),
            "step_ms": round(float(np.median(m.step_ms)), 3) if m.step_ms else None,
            "peak_mb": round(m.peak_mb, 1) if m.peak_mb else None,
            "all_lrs": {
                f"{x.lr:g}": {"best_val_miou": round(x.best["miou"], 3), "best_step": x.best.get("step"), "curve": x.curve}
                for x in members if x.head == m.head
            },
        }
        log(f"[fm] {m.head:14s} lr {m.lr:g}: val {m.best['miou']:.2f}  test mIoU {test[m.key]['miou']:.2f}")
    out = result_path(paths, model, regime, condition, fold, seed)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pt_path = (out[:-5] if out.endswith(".json") else out) + "_heads.pt"
    head_weights = {}
    if os.path.isfile(pt_path) and os.path.isfile(out):
        try:
            with open(out, encoding="utf-8") as handle:
                prev = json.load(handle)
            prev_w = torch.load(pt_path, map_location="cpu", weights_only=True)
            prev_heads = prev.get("heads") if isinstance(prev, dict) else None
            if isinstance(prev_heads, dict) and isinstance(prev_w, dict):
                merged = dict(prev_heads)
                merged.update(result["heads"])
                result["heads"] = merged
                head_weights.update(prev_w)
        except (OSError, json.JSONDecodeError, RuntimeError, ValueError, EOFError):
            pass
    for m in selected:
        head_weights[m.head] = {k: v.detach().cpu() for k, v in m.model.state_dict().items()}
    pt_tmp = f"{pt_path}.{os.getpid()}.tmp"
    with open(pt_tmp, "wb") as fh:
        torch.save(head_weights, fh, pickle_protocol=2)
    os.replace(pt_tmp, pt_path)
    tmp = f"{out}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    os.replace(tmp, out)
    log(f"[fm] wrote {out}")
    return result
