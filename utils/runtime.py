"""Folds, seeds, seeding, logging, fold summaries, result layout, and fold claims for train.py --share."""

import contextlib
import json
import logging
import os
import random
import socket
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

# Official PASTIS cross-validation: (train folds, validation fold, test fold).
FOLD_SEQUENCE = {
    1: ([1, 2, 3], [4], [5]),
    2: ([2, 3, 4], [5], [1]),
    3: ([3, 4, 5], [1], [2]),
    4: ([4, 5, 1], [2], [3]),
    5: ([5, 1, 2], [3], [4]),
}


def disable_tf32() -> None:
    """Disable CUDA matmul and cuDNN TF32 across PyTorch 2.x (incl. 2.9+ fp32_precision)."""
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        try:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
        except (AttributeError, RuntimeError, ValueError):
            pass
    if hasattr(torch.backends.cudnn, "fp32_precision"):
        try:
            torch.backends.cudnn.fp32_precision = "ieee"
        except (AttributeError, RuntimeError, ValueError):
            pass


def parse_folds(spec: str, n_folds: int) -> List[int]:
    """'all', '1' or '1,3,5' -> list of fold numbers (1-based)."""
    if str(spec).lower() == "all":
        return list(range(1, n_folds + 1))
    folds = [int(f) for f in str(spec).split(",") if f.strip()]
    bad = [f for f in folds if not 1 <= f <= n_folds]
    if bad:
        raise ValueError(f"folds {bad} outside 1..{n_folds}")
    return folds


def parse_seeds(spec) -> List[int]:
    """Parse '1', '2,3', '1-3' (or an int) into an ordered list of integer seeds."""
    seeds: List[int] = []
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            first, last = (int(v) for v in token.split("-", 1))
            seeds.extend(range(first, last + 1))
        else:
            seeds.append(int(token))
    out = list(dict.fromkeys(seeds))
    if not out or any(s < 0 for s in out):
        raise ValueError(f"bad seed list {spec!r}")
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(name: str, path: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for handler in (logging.FileHandler(path), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


# ---------------------------------------------------------------------------
# Result layout of train.py
#
#   <res_dir>/<experiment name>/                run directory
#       config.json, summary.json                       (summary over seeds x folds)
#       seed<s>/summary.json                            (summary over the folds of seed s)
#       seed<s>/Fold_<k>/{model.pth.tar, test_metrics.json, train.log, ...}
#
# ---------------------------------------------------------------------------



def _replace(tmp: str, path: str) -> None:
    """os.replace; on Windows a concurrent reader / writer of `path` makes it fail for a moment (two --share processes
    writing the same config.json): retry briefly.  On Linux the first attempt always succeeds."""
    for attempt in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)

def seed_dir(run_dir: str, seed: int) -> str:
    return os.path.join(run_dir, f"seed{seed}")


def fold_dir(run_dir: str, seed: int, fold: int) -> str:
    return os.path.join(seed_dir(run_dir, seed), f"Fold_{fold}")


def fold_done(run_dir: str, seed: int, fold: int) -> bool:
    return os.path.isfile(os.path.join(fold_dir(run_dir, seed, fold), "test_metrics.json"))


def write_json(path: str, obj) -> None:
    """Write through a temporary file, so that concurrent jobs never leave a
    half-written JSON behind."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as handle:
        json.dump(obj, handle, indent=2, default=str)
    _replace(tmp, path)


def read_fold_results(run_dir: str, n_folds: int) -> Dict[int, List[Dict]]:
    """{seed: [test_metrics of each finished fold]} of one run directory."""
    out = {}
    for name in sorted(os.listdir(run_dir)) if os.path.isdir(run_dir) else []:
        if not (name.startswith("seed") and name[4:].isdigit()):
            continue
        seed = int(name[4:])
        folds = []
        for fold in range(1, n_folds + 1):
            path = os.path.join(run_dir, name, f"Fold_{fold}", "test_metrics.json")
            if os.path.isfile(path):
                with open(path) as handle:
                    folds.append(json.load(handle))
        if folds:
            out[seed] = folds
    return out


# ---------------------------------------------------------------------------
# Compact JSON summaries (dictionaries one entry per line, lists of numbers on one line), rounded curves.
#   <run>/seed<s>/summary.json   every fold of the seed: test mIoU / OA, best epoch, the last epoch, and the curves
#                                train / val loss, train / val mIoU, train / val OA
#   <run>/summary.json           every seed: five-fold mean and sd; over the complete seeds: mean and sd of the seed
#                                means, the fold means over seeds; and every (seed, fold) record as above
# Full precision stays in Fold_<k>/test_metrics.json (the report reads those).
# ---------------------------------------------------------------------------

#: curves kept in the summaries (key, decimals)
CURVES = (("train_loss", 4), ("val_loss", 4), ("train_mIoU", 2), ("val_mIoU", 2), ("train_OA", 2), ("val_OA", 2))


def _r(value, digits):
    return None if value is None else round(float(value), digits)


def compact_json(obj, indent: int = 0) -> str:
    """JSON text that is easy to read and small: lists of scalars and small flat dictionaries on one line."""
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        flat = all(not isinstance(v, (dict, list)) for v in obj.values())
        if flat and len(obj) <= 10:
            return json.dumps(obj, ensure_ascii=False)
        items = [f"{pad} {json.dumps(str(k), ensure_ascii=False)}: {compact_json(v, indent + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, (list, tuple)):
        if all(not isinstance(v, (dict, list, tuple)) for v in obj):
            return json.dumps(list(obj), ensure_ascii=False)
        items = [f"{pad} {compact_json(v, indent + 1)}" for v in obj]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(obj, ensure_ascii=False)


def write_compact(path: str, obj) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(compact_json(obj) + "\n")
    _replace(tmp, path)


def _curve_columns(history):
    cols = {}
    for key, digits in CURVES:
        if not any(key in e for e in history):
            continue
        values = [e.get(key) for e in history]
        if any(isinstance(v, dict) for v in values):                 # per-stream scalar dictionaries
            names = sorted({n for v in values if isinstance(v, dict) for n in v})
            for name in names:
                cols[f"{key}.{name}"] = [_r(v.get(name), digits) if isinstance(v, dict) else None for v in values]
        else:
            cols[key] = [_r(v, digits) for v in values]
    return cols


def fold_record(m: Dict) -> Dict:
    """Compact record of one fold (test_metrics.json of train.py): best_epoch is 1-based here."""
    hist = m.get("val_history") or []
    best = m.get("best_epoch")
    rec = {"test_mIoU": _r(m.get("mIoU"), 4), "test_OA": _r(m.get("Accuracy"), 4),
           "best_epoch": None if best is None else int(best) + 1, "best_val_mIoU": _r(m.get("best_val_mIoU"), 4),
           "epochs": len(hist), "hours": _r(m.get("hours"), 3), "peak_gb": _r(m.get("peak_gb"), 2),
           "params": m.get("n_parameters")}
    if hist:
        cols = _curve_columns(hist)
        rec["last_epoch"] = {k: v[-1] for k, v in cols.items() if v and v[-1] is not None}
        secs = [e.get("seconds") for e in hist if e.get("seconds") is not None]
        if secs:
            rec["seconds_per_epoch"] = _r(sum(secs) / len(secs), 1)
        rec["curves"] = cols
    return {k: v for k, v in rec.items() if v is not None}


def _stats(values):
    values = [float(v) for v in values]
    if not values:
        return None, None
    mean = float(np.mean(values))
    return mean, (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)


def load_confusion(path: str) -> np.ndarray:
    """Load one fold's integer confusion matrix from Fold_<k>/confusion_matrix.npy (allow_pickle=False)."""
    cm = np.load(path, allow_pickle=False)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or not np.issubdtype(cm.dtype, np.integer):
        raise ValueError(f"Invalid confusion matrix in {path}: shape={cm.shape}, dtype={cm.dtype}")
    return np.asarray(cm, dtype=np.int64)


def cm_pooled(run_dir: str, seed: int, n_folds: int = 5) -> Optional[Dict]:
    """Compute CM-pooled metrics for one (run, seed) by summing integer test confusion matrices
    across all folds and evaluating with utils.metrics.analyse_confusion_matrix.
    Returns None unless every fold is finished and has confusion_matrix.npy."""
    from utils.metrics import analyse_confusion_matrix
    total = None
    for fold in range(1, n_folds + 1):
        out = fold_dir(run_dir, seed, fold)
        path = os.path.join(out, "confusion_matrix.npy")
        if not (os.path.isfile(path) and os.path.isfile(os.path.join(out, "test_metrics.json"))):
            return None
        cm = load_confusion(path)
        total = cm if total is None else total + cm
    m = analyse_confusion_matrix(total)
    iou = [None if v["IoU"] is None else round(v["IoU"], 4) for v in m["per_class"].values()]
    return {"folds": list(range(1, n_folds + 1)), "mIoU": m["mIoU"], "OA": m["Accuracy"], "IoU": iou,
            "cm": total.tolist()}


def summarise_run(run_dir: str, n_folds: int, keys: Sequence[str] = ("mIoU", "Accuracy")) -> Optional[Dict]:
    """Write seed<s>/summary.json and the run-level summary.json; returns the run summary.
    Also retains summary keys mIoU_mean / mIoU_std aggregated over all completed seed-folds."""
    results = read_fold_results(run_dir, n_folds)
    if not results:
        return None
    name = os.path.basename(os.path.normpath(run_dir))
    seeds_out, folds_out, seed_means, seed_oa, pooled_out = {}, {}, {}, {}, {}
    for seed, folds in sorted(results.items()):
        by_fold = {int(m.get("fold", i + 1)): m for i, m in enumerate(folds)}
        miou = {f: m["mIoU"] for f, m in sorted(by_fold.items()) if "mIoU" in m}
        oa = {f: m["Accuracy"] for f, m in sorted(by_fold.items()) if "Accuracy" in m}
        mean, sd = _stats(miou.values())
        oa_mean, oa_sd = _stats(oa.values())
        complete = len(miou) == n_folds
        records = {str(f): fold_record(m) for f, m in sorted(by_fold.items())}
        seed_summary = {"experiment": name, "seed": seed, "folds_done": sorted(miou), "complete": complete,
                        "test_mIoU": {"per_fold": {str(f): _r(v, 4) for f, v in miou.items()}, "mean": _r(mean, 4),
                                      "sd": _r(sd, 4)},
                        "test_OA": {"per_fold": {str(f): _r(v, 4) for f, v in oa.items()}, "mean": _r(oa_mean, 4),
                                    "sd": _r(oa_sd, 4)},
                        "folds": records}
        pooled = cm_pooled(run_dir, seed, n_folds) if complete else None      # CM-pooled metrics across folds
        if pooled is not None:
            seed_summary["cm_pooled"] = pooled
            pooled_out[str(seed)] = pooled["mIoU"]
        os.makedirs(seed_dir(run_dir, seed), exist_ok=True)
        write_compact(os.path.join(seed_dir(run_dir, seed), "summary.json"), seed_summary)
        seeds_out[str(seed)] = {"folds_done": sorted(miou), "complete": complete,
                                "test_mIoU_per_fold": {str(f): _r(v, 4) for f, v in miou.items()},
                                "test_mIoU_mean": _r(mean, 4), "test_mIoU_sd": _r(sd, 4), "test_OA_mean": _r(oa_mean, 4)}
        folds_out[str(seed)] = records
        if complete:
            seed_means[seed], seed_oa[seed] = mean, oa_mean
    pooled = [m["mIoU"] for folds in results.values() for m in folds if "mIoU" in m]
    pooled_oa = [m["Accuracy"] for folds in results.values() for m in folds if "Accuracy" in m]
    over_mean, over_sd = _stats(seed_means.values())
    fold_mean = {}
    for seed in seed_means:
        for m in results[seed]:
            fold_mean.setdefault(int(m["fold"]), []).append(m["mIoU"])
    summary = {"experiment": name, "complete_seeds": sorted(seed_means),
               "over_seeds": {"test_mIoU_mean": _r(over_mean, 4), "test_mIoU_sd_over_seeds": _r(over_sd, 4),
                              "test_OA_mean": _r(_stats(seed_oa.values())[0], 4), "n_seeds": len(seed_means),
                              "fold_mean_over_seeds": {str(f): _r(np.mean(v), 4) for f, v in sorted(fold_mean.items())}},
               "seeds": seeds_out,
               "mIoU_mean": _r(np.mean(pooled), 4), "mIoU_std": _r(np.std(pooled), 4),
               "Accuracy_mean": _r(np.mean(pooled_oa), 4) if pooled_oa else None,
               "folds": folds_out}
    if len(seed_means) > 1:
        summary["mIoU_seed_std"] = _r(np.std(list(seed_means.values())), 4)
    if pooled_out:                                       # CM-pooled per seed, plus mean/sd over seeds
        p_mean, p_sd = _stats(pooled_out.values())
        summary["cm_pooled"] = {"by_seed": pooled_out, "mean": p_mean, "sd": p_sd}
    write_compact(os.path.join(run_dir, "summary.json"), summary)
    return summary


# ---------------------------------------------------------------------------
# Fold claims for train.py --share.  Several processes (two GPUs, or two processes on one GPU) run the SAME
# command; each fold is taken by exactly one of them.  A claim is <run>/seed<s>/Fold_<k>/.claim (host, pid), created
# under an exclusive lock of <results>/.claims.lock; the owner touches it every epoch.  A claim is stale when its
# process is gone (same host) or when it was not touched for stale_minutes (any host); a stale claim is taken over.
# ---------------------------------------------------------------------------

CLAIM = ".claim"


@contextlib.contextmanager
def _locked(path: str):
    try:
        import fcntl
    except ImportError:                                               # not Linux: O_EXCL alone
        yield
        return
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
            locked = True
        except OSError:                                               # a network disk without flock: O_EXCL alone
            locked = False
        try:
            yield
        finally:
            if locked:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim_fold(run_dir: str, seed: int, fold: int, stale_minutes: float = 90.0,
               verify_seconds: float = 0.0) -> Optional[str]:
    """Claim (seed, fold) of a run for this process -> the claim path, or None (done, or taken by a live process).

    verify_seconds > 0 (shared filesystem across machines): after writing the claim, wait and read it
    back; if another machine's claim replaced it in the meantime, give the fold up."""
    out = fold_dir(run_dir, seed, fold)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, CLAIM)
    lock = os.path.join(os.path.dirname(os.path.abspath(os.path.normpath(run_dir))), ".claims.lock")
    with _locked(lock):
        if fold_done(run_dir, seed, fold):
            return None
        if os.path.exists(path):
            try:
                with open(path) as handle:
                    owner = json.load(handle)
            except (OSError, ValueError):
                owner = {}
            age = (time.time() - os.path.getmtime(path)) / 60.0
            gone = owner.get("host") == socket.gethostname() and not _alive(int(owner.get("pid", -1)))
            if not (gone or age > stale_minutes):
                return None
            os.remove(path)
        token = f"{socket.gethostname()}:{os.getpid()}:{time.time():.6f}:{random.SystemRandom().random():.12f}"
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:                                       # another machine was faster
            return None
        with os.fdopen(fd, "w") as handle:
            json.dump(dict(host=socket.gethostname(), pid=os.getpid(), start=time.strftime("%Y-%m-%d %H:%M:%S"),
                           start_ts=time.time(),
                           cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "unset"), token=token), handle)
    if verify_seconds > 0:
        time.sleep(verify_seconds)
        try:
            with open(path) as handle:
                if json.load(handle).get("token") != token:
                    return None
        except (OSError, ValueError):
            return None
    return path


def touch_claim(path: Optional[str], epoch: Optional[int] = None, epochs: Optional[int] = None) -> None:
    """Mark the claim alive; with epoch / epochs also record the progress (train.py --status shows the time left)."""
    try:                                                              # a network disk hiccup must not stop training
        if not (path and os.path.exists(path)):
            return
        if epoch is not None:
            with open(path) as handle:
                owner = json.load(handle)
            if owner.get("pid") == os.getpid() and owner.get("host") == socket.gethostname():
                owner.update(epoch=epoch, epochs=epochs, epoch_ts=time.time())
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "w") as handle:
                    json.dump(owner, handle)
                _replace(tmp, path)
                return
        os.utime(path, None)
    except (OSError, ValueError):
        pass


def mark_pool_done(pool_run_dir: str, seed: int, fold: int, metrics_path: str) -> bool:
    """Copy a completed fold's test_metrics.json into a shared directory (so fold_done is true there and no other
    machine trains the fold).  A failure is reported, not raised: the result itself is on the local disk."""
    try:
        out = fold_dir(pool_run_dir, seed, fold)
        os.makedirs(out, exist_ok=True)
        with open(metrics_path, "rb") as handle:
            data = handle.read()
        tmp = os.path.join(out, f"test_metrics.json.{socket.gethostname()}.{os.getpid()}.tmp")
        with open(tmp, "wb") as handle:
            handle.write(data)
        _replace(tmp, os.path.join(out, "test_metrics.json"))
        return True
    except OSError:
        return False


def release_claim(path: Optional[str]) -> None:
    if not path:
        return
    try:
        with open(path) as handle:
            owner = json.load(handle)
        if owner.get("pid") == os.getpid() and owner.get("host") == socket.gethostname():
            os.remove(path)
    except (OSError, ValueError):
        pass
