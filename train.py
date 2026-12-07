"""Train end-to-end semantic segmentation models on PASTIS-R, SODAS, or PLANTEUR.

Examples:
    python train.py --list
    python train.py --exp pastis_mm_tcm_sps --folds all --seed 1 --paths configs/paths.json
    python train.py --exp sodas_mm_tcm_sps --seed 1-5 --paths configs/paths.json
    python train.py --exp planteur_mm_tcm_sps --folds all --seed 1-3 --paths configs/paths.json
    python train.py --exp pastis_mm_tcm_sps --folds 1 --status --paths configs/paths.json

Outputs per fold are written to:
    <results>/<exp_name>/seed<s>/Fold_<k>/{train.log, model.pth.tar, test_metrics.json, confusion_matrix.npy}
"""

import argparse
import gc
import math
import os
import time
import traceback
from contextlib import nullcontext
from functools import partial

import numpy as np
import torch
import torch.utils.data as tdata

from configs.experiments import get_config, list_experiments_text, parse_exp_names
from configs.paths import PROJECT_ROOT, load_paths, run_root
from data.build import build_cross_domain, build_splits
from data.collate import pad_collate
from models.network import build_model, count_parameters, parameter_groups
from utils.engine import evaluate_seg, to_device
from utils.metrics import analyse_confusion_matrix
from utils.runtime import (
    CLAIM, claim_fold, close_logger, fold_dir, fold_done, get_logger,
    parse_folds, parse_seeds, release_claim, set_seed, summarise_run,
    touch_claim, write_json,
)
from utils.schedulers import build_scheduler

SUMMARY_KEYS = ("mIoU", "mIoU_present", "mIoU_all", "Accuracy")
STOP_FILE = "STOP_AFTER_FOLD"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", default=None, type=str,
                        help="comma-separated experiment name(s), e.g. 'pastis_mm_tcm_sps,pastis_mm_late'")
    parser.add_argument("--folds", default="all", type=str, help="'all', '1', or '1,3'")
    parser.add_argument("--seed", default="1", type=str, help="'1', '2,3', or '1-3'")
    parser.add_argument("--status", action="store_true", help="print completion status and exit")
    parser.add_argument("--share", action="store_true", help="share folds across concurrent processes (implies --skip_done)")
    parser.add_argument("--stale_minutes", default=90.0, type=float, help="claim timeout in minutes for --share")
    parser.add_argument("--paths", default=None, help="path to JSON paths config (default: $TCM_SPS_PATHS or configs/paths.json)")
    parser.add_argument("--data_root", default=None, help="override PASTIS-R root directory")
    parser.add_argument("--norm_file", default=None, help="override single-stream normalization JSON")
    parser.add_argument("--res_dir", default=None, help="override output results directory")
    parser.add_argument("--skip_done", action="store_true", help="skip folds with existing test_metrics.json")
    parser.add_argument("--epochs", default=None, type=int, help="override epoch count (debugging)")
    parser.add_argument("--max_steps", default=None, type=int, help="cap steps per epoch (debugging)")
    parser.add_argument("--batch_size", default=None, type=int, help="override training batch size")
    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no_tf32", action="store_true", help="disable CUDA matmul and cuDNN TF32")
    parser.add_argument("--allow_slow", action="store_true", help="allow PyTorch reference path on CUDA when Triton is absent")
    parser.add_argument("--branch_checkpoint", action="store_true",
                        help="enable per-branch gradient checkpointing on multi-branch baselines to reduce memory")
    parser.add_argument("--list", action="store_true", help="list all registered experiment names and exit")
    return parser.parse_args()


def make_loader(dataset, batch_size, shuffle, args):
    return tdata.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle,
        num_workers=args.num_workers, pin_memory=(args.device != "cpu" and torch.cuda.is_available()),
        persistent_workers=args.num_workers > 0,
        collate_fn=partial(pad_collate, pad_value=0.0),
    )


def frontend_path(model, device) -> str:
    """Report whether time/space operators use fused Triton kernels or reference PyTorch."""
    import models.pooling as pooling
    import models.tcm as tcm
    from models import sps
    from models.backbones import BackboneSegmentor
    from models.composite import CompositeUTAE
    from models.fixed import FixedWindows
    from models.fusion_baselines import CrossAttentionUTAE, EarlyFusionUTAE, use_sdpa
    from models.segmentor import PixelStem, pixel_stem_fused

    probe = torch.zeros(1, device=device)
    kinds = {type(m) for m in model.modules()}
    parts = []
    if tcm.TCM in kinds:
        cal_flags = {m.calendar for m in model.modules() if isinstance(m, tcm.TCM)}
        tag = "TCM(calendar=False)" if cal_flags == {False} else "TCM"
        parts.append(f"{tag} fused Triton" if tcm._use_fused(probe) else f"{tag} REFERENCE (slow)")
    if pooling.LTAEFront in kinds:
        ok = pooling._use_fused(probe) and pooling._use_full()
        parts.append("L-TAE front fused Triton" if ok else "L-TAE front REFERENCE (slow)")
    if FixedWindows in kinds:
        parts.append("fixed windows cuBLAS + Triton stem" if tcm._use_fused(probe) else "fixed windows REFERENCE stem")
    if CompositeUTAE in kinds:
        parts.append("monthly composites cuBLAS (no gradient)")
    if sps.SoftParcelStatistics in kinds:
        parts.append("SPS fused Triton" if sps._use_fused(probe) else "SPS REFERENCE (slow)")
    if PixelStem in kinds:
        parts.append("pixel stem fused Triton" if pixel_stem_fused(probe) else "pixel stem REFERENCE (slow)")
    if EarlyFusionUTAE in kinds:
        parts.append("early fusion: SAR interpolated to S2 dates")
    if CrossAttentionUTAE in kinds:
        parts.append("cross-attention SDPA" if use_sdpa(probe) else "cross-attention REFERENCE (slow)")
    if BackboneSegmentor in kinds:
        names = {m.cfg.backbone for m in model.modules() if isinstance(m, BackboneSegmentor)}
        parts.append(f"backbone {'/'.join(sorted(names))}")
    if not parts:
        parts.append("U-TAE (cuDNN)")
    return ", ".join(parts)


def make_scaler(enabled: bool):
    if not enabled:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda")
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler()


def save_checkpoint(path: str, payload: dict) -> None:
    """Atomically save checkpoint via file object (protocol 2, neutral archive/ ZIP prefix)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as handle:
        torch.save(payload, handle, pickle_protocol=2)
    os.replace(tmp, path)


def train_epoch(model, loader, optimizer, scheduler, device, logger, max_steps, epoch, epochs,
                num_classes, ignore, display=50, scaler=None):
    model.train()
    total, count, start = 0.0, 0, time.time()
    confusion = torch.zeros(num_classes * num_classes + 1, dtype=torch.int64, device=device)
    n_steps = len(loader) if max_steps is None else min(len(loader), max_steps)
    for step, (inputs, target) in enumerate(loader, start=1):
        if step > n_steps:
            break
        inputs, target = to_device(inputs, device), target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        ctx = torch.autocast(device_type=device.type, dtype=torch.float16) if scaler is not None else nullcontext()
        with ctx:
            outputs = model(inputs)
            loss = model.loss(outputs, target)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        with torch.no_grad():
            pred = outputs["logits"].argmax(1).reshape(-1)
            tgt = target.reshape(-1)
            keep = (tgt >= 0) & (tgt < num_classes) & (tgt != ignore)
            index = torch.where(keep, tgt * num_classes + pred, torch.full_like(tgt, num_classes * num_classes))
            confusion.index_add_(0, index, torch.ones_like(index))
        total += loss.item()
        count += 1
        if step % display == 0:
            logger.info(
                f"  step {step}/{n_steps}  loss {total / count:.4f}  "
                f"lr {optimizer.param_groups[0]['lr']:.2e}  {(time.time() - start) / step:.2f} s/it"
            )
    metrics = analyse_confusion_matrix(confusion[:-1].view(num_classes, num_classes).cpu().numpy())
    return dict(loss=total / max(count, 1), mIoU=metrics["mIoU"], OA=metrics["Accuracy"])


def train_fold(cfg, args, seed, paths, fold, run_dir, device, claim=None):
    set_seed(seed)
    out_dir = fold_dir(run_dir, seed, fold)
    os.makedirs(out_dir, exist_ok=True)
    logger = get_logger(f"{cfg.name}/seed{seed}/Fold_{fold}", os.path.join(out_dir, "train.log"))
    if cfg.dataset == "pastis":
        data_root = args.data_root or paths["pastis_root"]
        norms = dict(paths["norm"])
        if args.norm_file:
            if cfg.multi_stream:
                raise SystemExit("--norm_file is only for single-stream runs; multi-stream runs read paths.json")
            norms[cfg.modality] = args.norm_file
        splits = build_splits(cfg, data_root, fold, norms, logger=logger)
    else:
        splits = build_cross_domain(cfg, paths, logger=logger, fold=fold)
    info = splits.info
    batch_size = args.batch_size or cfg.batch_size
    train_loader = make_loader(splits.train, batch_size, True, args)
    eval_batch = cfg.protocol.get("eval_batch") or batch_size
    val_loader = make_loader(splits.val, eval_batch, False, args) if splits.val is not None else None
    test_loader = make_loader(splits.test, eval_batch, False, args)
    n_val = len(splits.val) if splits.val is not None else 0
    logger.info(
        f"seed {seed}, samples: train={len(splits.train)} val={n_val} test={len(splits.test)}; "
        f"selection: {cfg.protocol['select']} ({cfg.select_metric})"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = build_model(cfg, info).to(device)
    path = frontend_path(model, device)
    logger.info(f"trainable parameters: {count_parameters(model):,}; front-end path: {path}")
    if device.type == "cuda" and "REFERENCE" in path and not args.allow_slow:
        raise RuntimeError(f"{path}: reference path on CUDA; install Triton or pass --allow_slow")
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg.lr, weight_decay=cfg.weight_decay), lr=cfg.lr)
    scaler = make_scaler(cfg.amp and device.type == "cuda")
    if cfg.amp:
        logger.info("FP16 mixed precision training enabled; validation and test run in FP32"
                    if scaler is not None else "cfg.amp ignored on CPU")
    max_steps = args.max_steps or cfg.max_steps_per_epoch
    iters = len(train_loader) if max_steps is None else min(len(train_loader), max_steps)
    epochs = args.epochs or cfg.epochs
    scheduler = build_scheduler(
        optimizer, cfg.scheduler, epochs * iters,
        warmup_iters=cfg.warmup_epochs * iters,
        milestone_iters=[m * iters for m in cfg.milestones],
    )
    ignore, num_classes = info["ignore_index"], info["num_classes"]
    checkpoint_path = os.path.join(out_dir, "model.pth.tar")
    best, best_epoch, history = -1.0, -1, []
    fold_start = time.time()

    for epoch in range(epochs):
        start = time.time()
        tr = train_epoch(model, train_loader, optimizer, scheduler, device, logger,
                         max_steps, epoch, epochs, num_classes, ignore, scaler=scaler)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.time() - start
        entry = {
            "epoch": epoch + 1, "train_loss": tr["loss"], "train_mIoU": tr["mIoU"],
            "train_OA": tr["OA"], "train_seconds": train_seconds,
        }
        validate = val_loader is not None and (cfg.dataset == "pastis" or cfg.validate_epoch(epoch, epochs))
        if validate:
            val_start = time.time()
            metrics = evaluate_seg(model, val_loader, device, num_classes, ignore, logger=None)
            if device.type == "cuda":
                torch.cuda.synchronize()
            val_seconds = time.time() - val_start
            entry.update(
                val_mIoU=metrics["mIoU"], val_mIoU_present=metrics["mIoU_present"],
                val_OA=metrics["Accuracy"], val_loss=metrics["loss"], val_seconds=val_seconds,
            )
            logger.info(
                f"epoch {epoch + 1}/{epochs}  train loss {tr['loss']:.4f} mIoU {tr['mIoU']:.2f} | "
                f"val loss {metrics['loss']:.4f} {cfg.select_metric} {metrics[cfg.select_metric]:.2f} "
                f"OA {metrics['Accuracy']:.2f} | train {train_seconds:.1f} s, val {val_seconds:.1f} s"
            )
            score = float(metrics[cfg.select_metric])
            val_loss = float(metrics["loss"])
            finite = math.isfinite(val_loss) and math.isfinite(score)
            if not finite:
                logger.warning(f"epoch {epoch + 1}/{epochs}: non-finite validation (loss={val_loss}, {cfg.select_metric}={score}); skipping selection")
            better = finite and (score >= best if cfg.dataset == "pastis" else score > best)
            if better:
                best, best_epoch = score, epoch
                save_checkpoint(checkpoint_path, {"epoch": epoch, "val_score": best, "state_dict": model.state_dict()})
        else:
            logger.info(
                f"epoch {epoch + 1}/{epochs}  train loss {tr['loss']:.4f} mIoU {tr['mIoU']:.2f} | "
                f"train {train_seconds:.1f} s (no validation)"
            )
        entry["seconds"] = train_seconds + entry.get("val_seconds", 0.0)
        history.append(entry)
        touch_claim(claim, epoch + 1, epochs)

    if best_epoch < 0 or not os.path.isfile(checkpoint_path):
        close_logger(logger)
        raise RuntimeError(f"{cfg.name} seed {seed} fold {fold}: no finite validation checkpoint was saved in this run")
    logger.info(f"restoring best validation checkpoint (epoch {best_epoch + 1})")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    metrics = evaluate_seg(model, test_loader, device, num_classes, ignore, logger=logger, tag="test")
    cm_arr = np.asarray(metrics["confusion"], dtype=np.int64)
    cm_path = os.path.join(out_dir, "confusion_matrix.npy")
    cm_tmp = f"{cm_path}.{os.getpid()}.tmp"
    with open(cm_tmp, "wb") as handle:
        np.save(handle, cm_arr, allow_pickle=False)
    os.replace(cm_tmp, cm_path)
    results = {k: v for k, v in metrics.items() if k != "confusion"}
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0
    results.update(
        fold=fold, seed=seed, experiment=cfg.name, best_val_mIoU=best,
        best_epoch=best_epoch, n_parameters=count_parameters(model), frontend_path=path,
        hours=(time.time() - fold_start) / 3600, peak_gb=peak, domain=info.get("domain"),
        val_history=history, amp=scaler is not None,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    write_json(os.path.join(out_dir, "test_metrics.json"), results)
    logger.info(
        f"seed {seed} fold {fold}: best val {best:.2f}, test mIoU {results['mIoU']:.2f}, "
        f"mIoU_present {results['mIoU_present']:.2f}, mIoU_all {results['mIoU_all']:.2f}, OA {results['Accuracy']:.2f}"
    )
    close_logger(logger)
    del model, optimizer, train_loader, val_loader, test_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def print_status(jobs, args, paths):
    count = {"#": 0, ">": 0, ".": 0}
    for idx, (exp_name, seed) in enumerate(jobs, start=1):
        cfg = get_config(exp_name)
        res_dir = args.res_dir or run_root(paths, cfg)
        marks = ""
        for fold in range(1, cfg.n_folds + 1):
            claim = os.path.join(fold_dir(os.path.join(res_dir, cfg.name), seed, fold), CLAIM)
            mark = "#" if fold_done(os.path.join(res_dir, cfg.name), seed, fold) else (">" if os.path.exists(claim) else ".")
            count[mark] += 1
            marks += mark
        print(f"{idx:>3}. {cfg.name:<30s} seed {seed}  {marks}")
    print(f"folds: {count['#']} done, {count['>']} running, {count['.']} left")


def main():
    args = parse_args()
    if args.branch_checkpoint:
        os.environ["SITS_BRANCH_CHECKPOINT"] = "1"
    if args.list or not args.exp:
        print(list_experiments_text())
        return
    if args.no_tf32 and torch.cuda.is_available():
        from utils.runtime import disable_tf32
        disable_tf32()
    paths = load_paths(args.paths)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    exp_names = parse_exp_names(args.exp)
    seeds = parse_seeds(args.seed)
    jobs = [(name, seed) for seed in seeds for name in exp_names]
    if args.status:
        print_status(jobs, args, paths)
        return
    skip = args.skip_done or args.share
    stop_file = os.path.join(PROJECT_ROOT, STOP_FILE)
    failed = []
    stopped = False
    for job_idx, (exp_name, seed) in enumerate(jobs, start=1):
        if stopped:
            break
        cfg = get_config(exp_name)
        res_dir = args.res_dir or run_root(paths, cfg)
        run_dir = os.path.join(res_dir, cfg.name)
        os.makedirs(run_dir, exist_ok=True)
        write_json(os.path.join(run_dir, "config.json"), dict(vars(cfg)))
        logger = get_logger(f"queue_{os.getpid()}", os.path.join(res_dir, "queue.log"))
        logger.info(f"[job {job_idx}/{len(jobs)}] {cfg.name}, seed {seed}, device={device}")
        try:
            for fold in parse_folds(args.folds, cfg.n_folds):
                if skip and fold_done(run_dir, seed, fold):
                    logger.info(f"seed {seed} fold {fold} already done, skipping")
                    continue
                if os.path.exists(stop_file):
                    logger.info(f"{STOP_FILE} detected; stopping before seed {seed} fold {fold}")
                    stopped = True
                    break
                claim = claim_fold(run_dir, seed, fold, args.stale_minutes) if args.share else None
                if args.share and claim is None:
                    logger.info(f"seed {seed} fold {fold} claimed by another worker, skipping")
                    continue
                try:
                    train_fold(cfg, args, seed, paths, fold, run_dir, device, claim)
                finally:
                    release_claim(claim)
                summarise_run(run_dir, cfg.n_folds, SUMMARY_KEYS)
            summary = summarise_run(run_dir, cfg.n_folds, SUMMARY_KEYS)
            if summary is not None:
                own = summary["seeds"].get(str(seed), {})
                if own.get("test_mIoU_mean") is not None:
                    logger.info(
                        f"{cfg.name} seed {seed}: mIoU {own['test_mIoU_mean']:.2f} +/- "
                        f"{own['test_mIoU_sd']:.2f} ({len(own['folds_done'])} folds)"
                    )
        except Exception as err:
            failed.append(f"{exp_name}/seed{seed}")
            logger.error(f"{exp_name} seed {seed} failed: {type(err).__name__}: {err}")
            logger.error(traceback.format_exc())
        finally:
            close_logger(logger)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed experiments: {failed}")


if __name__ == "__main__":
    main()
