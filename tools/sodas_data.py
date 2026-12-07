"""Convert raw SODAS NetCDF (Dataset_2017-21.nc) to patch directories and verify against sodas_reference.zip.

Usage:
    python -m tools.sodas_data prepare --src <SODAS_RAW>/Dataset_2017-21.nc \
        --reference sodas_reference.zip --dst <SODAS_PATCHES>
    python -m tools.sodas_data verify --root <SODAS_PATCHES> --reference sodas_reference.zip

Supports both ``.zip`` (release default) and ``.tgz``/``.tar.gz`` reference archives.
Requires optional dependencies: netCDF4, scipy.
"""

import argparse
import hashlib
import json
import os
import stat
import sys
import tarfile
import time
import zipfile

import numpy as np

STREAMS = ("S2", "S1", "S1coh")
CHANNELS = {"S2": 5, "S1": 3, "S1coh": 2}
YEARS = [2017, 2018, 2019, 2020, 2021]
SPLIT_FILE = "split_4yr_2017-2020_test2021.json"
SODAS_RAW_LABELS = ['Alfalfa', 'Barley', 'Carrot', 'Chickpea', 'Cotton', 'Fallow', 'Maize', 'Oats', 'Onion', 'Pepper',
                    'Potato', 'Pumpkin', 'Quinoa', 'Rice', 'SugarBeet', 'Sunflower', 'SweetPotato', 'Tomato', 'Wheat']
LABEL_MAP = {0: -100, **{i: i - 1 for i in range(1, 20)}}


# ------------------------------------------------------------------------------------------------ the fingerprint
def _sha(array) -> str:
    return hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()


#: streams that involve no transcendental function (S2: copy and NaN -> 0; coherence: copy): bit-identical on any CPU.
#: S1 goes through log10, whose float32 result may differ in the last bit between numpy builds / CPUs (SIMD paths).
EXACT = ("S2", "S1coh")


def array_print(x):
    """sha1 + per-channel float64 statistics of a (T, C, H, W) array."""
    x64 = x.astype(np.float64)
    per = []
    for c in range(x.shape[1]):
        v = x64[:, c]
        finite = v[np.isfinite(v)]
        per.append(dict(sum=float(np.nansum(v)), sumsq=float(np.nansum(v ** 2)), sumabs=float(np.nansum(np.abs(v))),
                        min=float(finite.min()) if finite.size else None,
                        max=float(finite.max()) if finite.size else None))
    return dict(shape=list(x.shape), dtype=str(x.dtype), sha1=_sha(x), nan=int(np.isnan(x64).sum()), channels=per)


def fingerprint(root, log=print):
    with open(os.path.join(root, "metadata.json")) as handle:
        meta = json.load(handle)
    out = {}
    start = time.time()
    for k, rec in enumerate(meta["samples"], start=1):
        pid, year = int(rec["id_patch"]), int(rec["year"])
        entry = {}
        for s in STREAMS:
            entry[s] = array_print(np.load(os.path.join(root, f"DATA_{s}", f"{s}_{pid}_{year}.npy")))
        target = np.load(os.path.join(root, "ANNOTATIONS", f"TARGET_{pid}_{year}.npy"))
        entry["target"] = dict(shape=list(target.shape), dtype=str(target.dtype), sha1=_sha(target))
        with open(os.path.join(root, "DATES", f"dates_{pid}_{year}.json")) as handle:
            dates = json.load(handle)
        entry["dates"] = hashlib.sha1(json.dumps(dates, sort_keys=True).encode()).hexdigest()
        out[f"{pid}_{year}"] = entry
        if k % 1000 == 0:
            log(f"  fingerprint {k}/{len(meta['samples'])} ({time.time() - start:.0f} s)")
    return out


def _close(a, b, scale):
    return abs(a - b) <= 1e-6 * max(abs(scale), 1.0)


def _channels_close(g, r):
    for gc, rc in zip(g["channels"], r["channels"]):
        if not (_close(gc["sum"], rc["sum"], rc["sumabs"]) and _close(gc["sumsq"], rc["sumsq"], rc["sumsq"])
                and _close(gc["sumabs"], rc["sumabs"], rc["sumabs"])):
            return False
        for m in ("min", "max"):
            if (gc[m] is None) != (rc[m] is None) or (rc[m] is not None and abs(gc[m] - rc[m]) > 1e-5 * (1 + abs(rc[m]))):
                return False
    return True


def compare(root, ref_meta, ref_print, log=print):
    """-> number of problems (0 = PASS)."""
    problems = []
    with open(os.path.join(root, "metadata.json")) as handle:
        meta = json.load(handle)
    for key in ("patch_size", "stride", "min_valid_ratio", "erosion_size", "coh_baseline", "n_patches", "n_samples",
                "scene_H", "scene_W", "label_map_raw_to_model", "samples"):
        if meta.get(key) != ref_meta.get(key):
            problems.append(f"metadata.json {key} differs")
    mine = fingerprint(root, log)
    exact = close = 0
    for name, ref in ref_print.items():
        got = mine.get(name)
        if got is None:
            problems.append(f"{name}: missing")
            continue
        if got["target"] != ref["target"]:
            problems.append(f"{name}: target differs")
        if got["dates"] != ref["dates"]:
            problems.append(f"{name}: dates differ")
        for s in STREAMS:
            g, r = got[s], ref[s]
            if g["shape"] != r["shape"] or g["dtype"] != r["dtype"] or g["nan"] != r["nan"]:
                problems.append(f"{name} {s}: shape / dtype / NaN count {g['shape']} {g['dtype']} {g['nan']} != "
                                f"{r['shape']} {r['dtype']} {r['nan']}")
            elif g["sha1"] == r["sha1"]:
                exact += 1
            elif s not in EXACT and _channels_close(g, r):
                close += 1
            else:
                problems.append(f"{name} {s}: values differ"
                                + (" (this stream must be bit-identical)" if s in EXACT else ""))
    extra = sorted(set(mine) - set(ref_print))
    if extra:
        problems.append(f"{len(extra)} samples not in the reference, e.g. {extra[:3]}")
    n = len(ref_print) * len(STREAMS)
    log(f"arrays: {exact} of {n} bit-identical, {close} S1 arrays equal per channel within 1e-6 "
        f"(log10 rounding in the last digit), {n - exact - close} different")
    for p in problems[:15]:
        log(f"  FAIL {p}")
    if len(problems) > 15:
        log(f"  ... {len(problems) - 15} more")
    return len(problems)


# ------------------------------------------------------------------------------------------------ the reference pack
MAX_REF_MEMBER_BYTES = 32 * 1024 * 1024
MAX_REF_TOTAL_BYTES = 64 * 1024 * 1024


def _validate_ref_name(name, seen):
    if (not name or not name.isascii() or "\x00" in name or "/" in name or "\\" in name
            or ".." in name or name.startswith(".") or not name.endswith(".json")):
        raise ValueError(f"Invalid archive member name: {name!r}")
    if name in seen:
        raise ValueError(f"Duplicate archive member: {name!r}")


def _read_bounded(fh, name, total):
    blob = fh.read(MAX_REF_MEMBER_BYTES + 1)
    if len(blob) > MAX_REF_MEMBER_BYTES or total + len(blob) > MAX_REF_TOTAL_BYTES:
        raise ValueError(f"Reference archive member exceeds size limit: {name!r}")
    return blob


def read_reference(path):
    """Safely stream-read and validate a flat SODAS reference archive (.zip or .tgz/.tar.gz) into memory."""
    with open(path, "rb") as probe:
        magic = probe.read(4)
    low = os.path.basename(path).lower()
    is_zip = magic.startswith(b"PK\x03\x04")
    is_gz = magic.startswith(b"\x1f\x8b")
    if low.endswith(".zip") and not is_zip:
        raise ValueError(f"Expected ZIP header for {path!r}")
    if low.endswith((".tgz", ".tar.gz")) and not is_gz:
        raise ValueError(f"Expected gzip header for {path!r}")
    if not (is_zip or is_gz):
        raise ValueError(f"Unsupported reference archive format (expected .zip or .tgz/.tar.gz): {path!r}")

    files = {}
    total = 0
    if is_zip:
        with zipfile.ZipFile(path, "r") as zf:
            for count, info in enumerate(zf.infolist(), start=1):
                if count > 16:
                    raise ValueError("Reference archive exceeds maximum member count (16)")
                name = info.filename
                if info.flag_bits & 0x1:
                    raise ValueError(f"Encrypted archive member disallowed: {name!r}")
                mode = info.external_attr >> 16
                if info.is_dir() or (stat.S_IFMT(mode) != 0 and not stat.S_ISREG(mode)):
                    raise ValueError(f"Non-regular archive member disallowed: {name!r}")
                _validate_ref_name(name, files)
                if info.file_size < 0 or info.file_size > MAX_REF_MEMBER_BYTES or total + info.file_size > MAX_REF_TOTAL_BYTES:
                    raise ValueError(f"Reference archive member exceeds size limit: {name!r}")
                with zf.open(info, "r") as fh:
                    blob = _read_bounded(fh, name, total)
                total += len(blob)
                files[name] = blob
    else:
        with tarfile.open(path, "r:gz") as tar:
            for count, member in enumerate(tar, start=1):
                if count > 16:
                    raise ValueError("Reference archive exceeds maximum member count (16)")
                name = member.name
                if not member.isfile() or member.issym() or member.islnk():
                    raise ValueError(f"Non-regular archive member disallowed: {name!r}")
                _validate_ref_name(name, files)
                if member.size < 0 or member.size > MAX_REF_MEMBER_BYTES or total + member.size > MAX_REF_TOTAL_BYTES:
                    raise ValueError(f"Reference archive member exceeds size limit: {name!r}")
                fh = tar.extractfile(member)
                if fh is None:
                    raise ValueError(f"Unreadable archive member: {name!r}")
                blob = _read_bounded(fh, name, total)
                total += len(blob)
                files[name] = blob
    for req in ("metadata.json", SPLIT_FILE, "fingerprint.json"):
        if req not in files:
            raise ValueError(f"Reference archive missing required file: {req}")
    tag = json.loads(files[SPLIT_FILE].decode("utf-8"))["norm_tag"]
    allowed = {"metadata.json", SPLIT_FILE, "fingerprint.json", "crop_class_names.json"}
    allowed.update(f"NORM_{s}_{tag}.json" for s in STREAMS)
    for req_norm in (f"NORM_{s}_{tag}.json" for s in STREAMS):
        if req_norm not in files:
            raise ValueError(f"Reference archive missing normalization file: {req_norm}")
    extra = sorted(set(files) - allowed)
    if extra:
        raise ValueError(f"Unexpected member(s) in reference archive: {extra}")
    return files


def cmd_verify(args):
    ref = read_reference(args.reference)
    bad = compare(args.root, json.loads(ref["metadata.json"]), json.loads(ref["fingerprint.json"]))
    for name, blob in ref.items():
        if name not in ("fingerprint.json", "metadata.json"):
            path = os.path.join(args.root, name)
            same = False
            if os.path.isfile(path):
                with open(path, "rb") as handle:
                    same = handle.read() == blob
            if not same:
                print(f"  FAIL {name} differs from the reference (copy it from the reference pack)")
                bad += 1
    print("SODAS DATA VERIFICATION: PASS" if bad == 0 else f"SODAS DATA VERIFICATION: FAIL ({bad} problems)")
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ prepare
def remap_labels(label_arr):
    out = np.full_like(label_arr, fill_value=-100, dtype=np.int16)
    for raw, model in LABEL_MAP.items():
        if model != -100:
            out[label_arr == raw] = model
    return out


def erode_label_map(label_arr, erosion_size):
    from scipy import ndimage
    if erosion_size <= 1:
        return label_arr
    binary = (label_arr > 0).astype(int)
    eroded = ndimage.binary_erosion(binary, structure=np.ones((erosion_size, erosion_size))).astype(int)
    return label_arr * eroded


def process_s1_c2(c2):
    eps = 1e-6
    c11, c22 = c2[:, 0], c2[:, 3]
    c11 = np.where((c11 <= 0) | ~np.isfinite(c11), eps, c11)
    c22 = np.where((c22 <= 0) | ~np.isfinite(c22), eps, c22)
    vv, vh = 10.0 * np.log10(c11), 10.0 * np.log10(c22)
    return np.stack([vv, vh, vh - vv], axis=1).astype(np.float32)


def process_s1_coh(coh):
    coh = coh.astype(np.float32)
    return np.where(np.isfinite(coh), coh, 0.0)


def s2_clean(s2):
    """Replace NaN with 0 in float64 precision and cast back to float32 to match the reference pipeline."""
    x = s2.astype(np.float32).astype(np.float64)
    return np.where(np.isnan(x), 0.0, x).astype(np.float32)


def year_indices(stamps, year):
    from datetime import datetime
    out = []
    for i, s in enumerate(stamps):
        s = s.strip()
        if not s:
            continue
        try:
            if datetime.strptime(s, "%Y-%m-%d").year == year:
                out.append(i)
        except Exception:  # noqa: BLE001  (skip unparsable dates)
            continue
    return out


def doy(stamp, year):
    from datetime import datetime
    return (datetime.strptime(stamp.strip(), "%Y-%m-%d") - datetime(year, 1, 1)).days


def cmd_prepare(args):
    from netCDF4 import Dataset
    ref = read_reference(args.reference)
    ref_meta = json.loads(ref["metadata.json"])
    ps, stride = int(ref_meta["patch_size"]), int(ref_meta["stride"])
    ratio, erosion, base = float(ref_meta["min_valid_ratio"]), int(ref_meta["erosion_size"]), int(ref_meta["coh_baseline"])
    print(f"parameters from the reference metadata.json: patch {ps}, stride {stride}, min_valid_ratio {ratio}, "
          f"erosion {erosion}, coherence baseline {base} days", flush=True)
    dst = args.dst
    for sub in ("DATA_S2", "DATA_S1", "DATA_S1coh", "DATES", "ANNOTATIONS"):
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
    ds = Dataset(args.src, mode="r")
    t_s2 = list(ds.variables["times_optical"][:])
    t_s1 = list(ds.variables["times_C2"][:])
    t_coh = list(ds.variables[f"times_coher_{base:02d}days"][:])
    assert list(ds.variables["crops"][:]) == SODAS_RAW_LABELS, "crop labels differ from SODAS v1.1"
    H, W = len(ds.variables["y"][:]), len(ds.variables["x"][:])
    print(f"scene {H} x {W}; S2 {len(t_s2)}, S1 {len(t_s1)}, coherence {len(t_coh)} frames", flush=True)
    ctm = np.array(ds.variables["crop_type_map"][:])
    assert ctm.shape == (5, H, W), ctm.shape
    if erosion > 1:
        for i in range(5):
            ctm[i] = erode_label_map(ctm[i], erosion)
    records, next_pid = [], 0
    for r in range(0, H - ps + 1, stride):
        for c in range(0, W - ps + 1, stride):
            kept = [y for y in YEARS
                    if (ctm[YEARS.index(y), r:r + ps, c:c + ps] > 0).sum() / (ps * ps) >= ratio]
            if not kept:
                continue
            for y in kept:
                records.append(dict(id_patch=next_pid, year=int(y), row=int(r), col=int(c), patch_size=ps))
            next_pid += 1
    print(f"{next_pid} grid cells, {len(records)} (cell, year) samples "
          f"(reference: {ref_meta['n_patches']}, {ref_meta['n_samples']})", flush=True)
    if records != ref_meta["samples"]:
        sys.exit("the sample table differs from the reference metadata.json: is the NetCDF the same file "
                 "(Dataset_2017-21.nc, SODAS v1.1)? stop")
    start = time.time()
    for y in YEARS:
        idx = {"S2": year_indices(t_s2, y), "S1": year_indices(t_s1, y), "S1coh": year_indices(t_coh, y)}
        days = {"S2": [doy(t_s2[i], y) for i in idx["S2"]], "S1": [doy(t_s1[i], y) for i in idx["S1"]],
                "S1coh": [doy(t_coh[i], y) for i in idx["S1coh"]]}
        mine = [rec for rec in records if rec["year"] == y]
        rows = sorted({rec["row"] for rec in mine})
        # bytes per scene row: S2 5 + C2 4 + S1 3 + coherence 2 channels per frame, float32, plus float64 temporaries
        per_row = (len(idx["S2"]) * 5 * 3 + len(idx["S1"]) * (4 + 3 * 3) + len(idx["S1coh"]) * 2 * 2) * W * 4
        band_rows = max(ps, int(args.max_gb * 2 ** 30 / max(per_row, 1)))
        n_per_band = max(1, (band_rows - ps) // stride + 1)
        print(f"year {y}: {len(mine)} samples; S2 {len(idx['S2'])}, S1 {len(idx['S1'])}, coherence "
              f"{len(idx['S1coh'])} frames; {n_per_band} patch rows per read", flush=True)
        for b in range(0, len(rows), n_per_band):
            band = rows[b:b + n_per_band]
            r0, r1 = band[0], band[-1] + ps
            s2 = np.zeros((len(idx["S2"]), 5, r1 - r0, W), dtype=np.float32)
            for k, t in enumerate(idx["S2"]):
                s2[k] = ds.variables["S2"][t, :, r0:r1, :]
            c2 = np.zeros((len(idx["S1"]), 4, r1 - r0, W), dtype=np.float32)
            for k, t in enumerate(idx["S1"]):
                c2[k] = ds.variables["S1_C2"][t, :, r0:r1, :]
            s1 = process_s1_c2(c2)
            del c2
            coh = np.zeros((len(idx["S1coh"]), 2, r1 - r0, W), dtype=np.float32)
            for k, t in enumerate(idx["S1coh"]):
                coh[k] = ds.variables[f"S1_{base:02d}days_coherence"][t, :, r0:r1, :]
            coh = process_s1_coh(coh)
            in_band = set(band)
            for rec in mine:
                if rec["row"] not in in_band:
                    continue
                pid, r, c = rec["id_patch"], rec["row"] - r0, rec["col"]
                np.save(os.path.join(dst, "DATA_S2", f"S2_{pid}_{y}.npy"), s2_clean(s2[:, :, r:r + ps, c:c + ps]))
                np.save(os.path.join(dst, "DATA_S1", f"S1_{pid}_{y}.npy"),
                        s1[:, :, r:r + ps, c:c + ps].astype(np.float32))
                np.save(os.path.join(dst, "DATA_S1coh", f"S1coh_{pid}_{y}.npy"),
                        coh[:, :, r:r + ps, c:c + ps].astype(np.float32))
                np.save(os.path.join(dst, "ANNOTATIONS", f"TARGET_{pid}_{y}.npy"),
                        remap_labels(ctm[YEARS.index(y), rec["row"]:rec["row"] + ps, c:c + ps]).astype(np.int16))
                with open(os.path.join(dst, "DATES", f"dates_{pid}_{y}.json"), "w") as handle:
                    json.dump(dict(S2=days["S2"], S1=days["S1"], S1coh=days["S1coh"]), handle)
            del s2, s1, coh
            print(f"  rows {r0}-{r1}: done ({time.time() - start:.0f} s)", flush=True)
    ds.close()
    for name, blob in ref.items():          # metadata, split, norms, class names from reference pack
        if name != "fingerprint.json":
            with open(os.path.join(dst, name), "wb") as handle:
                handle.write(blob)
    print("written; checking against the reference fingerprint ...", flush=True)
    args.root = dst
    return cmd_verify(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--src", required=True, help="Dataset_2017-21.nc")
    p.add_argument("--reference", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--max_gb", type=float, default=16.0, help="memory for one read of scene rows")
    p = sub.add_parser("verify")
    p.add_argument("--root", required=True)
    p.add_argument("--reference", required=True)
    args = parser.parse_args()
    return {"prepare": cmd_prepare, "verify": cmd_verify}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
