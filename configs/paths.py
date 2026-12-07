"""Dataset and output path resolution via configs/paths.json (or $TCM_SPS_PATHS)."""

import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
DEFAULT_PATHS = os.path.join(_HERE, "paths.json")


def _resolve(value: str) -> str:
    if not isinstance(value, str) or not value:
        return value
    expanded = os.path.expanduser(value)
    return expanded if os.path.isabs(expanded) else os.path.join(PROJECT_ROOT, expanded)


def load_paths(path: str = None) -> dict:
    """Load and resolve dataset/output paths relative to repository root."""
    cfg_path = path or os.environ.get("TCM_SPS_PATHS") or DEFAULT_PATHS
    cfg_path = os.path.expanduser(cfg_path)
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(
            f"Paths file not found: {cfg_path}. Copy configs/paths.example.json to "
            f"configs/paths.json or pass --paths <file>."
        )
    with open(cfg_path, encoding="utf-8") as handle:
        paths = json.load(handle)
    paths.pop("_comment", None)
    for key, value in list(paths.items()):
        if key == "sodas_split":
            if isinstance(value, str) and value:
                paths[key] = os.path.expanduser(value)
            continue
        if isinstance(value, str):
            paths[key] = _resolve(value)
        elif isinstance(value, dict):
            paths[key] = {k: _resolve(v) if isinstance(v, str) else v for k, v in value.items()}
    root = paths.get("pastis_root")
    if isinstance(root, str) and root and not os.path.isfile(os.path.join(root, "metadata.geojson")):
        for sub in ("PASTIS-R", "pastis-r", "PASTIS_R"):
            if os.path.isfile(os.path.join(root, sub, "metadata.geojson")):
                paths["pastis_root"] = os.path.join(root, sub)
                break
    paths.setdefault("planteur_root", "")
    paths.setdefault("planteur_norm", "")
    paths.setdefault("sodas_root", "")
    paths.setdefault("sodas_split", "")
    paths.setdefault("fm_cache", "")
    paths.setdefault("fm_weights", "")
    paths.setdefault("results", os.path.join(PROJECT_ROOT, "results"))
    paths.setdefault("analysis", os.path.join(PROJECT_ROOT, "analysis"))
    paths["_file"] = cfg_path
    return paths


def norm_file(paths: dict, modality: str) -> str:
    return paths["norm"][modality]


def run_root(paths: dict, cfg=None) -> str:
    return paths["results"]


def check_paths(path: str = None) -> int:
    """Print each configured path and return the number of missing paths."""
    paths = load_paths(path)
    print(f"paths file: {paths['_file']}")
    created = ("results", "analysis", "planteur_norm")
    optional = ("planteur_root", "sodas_root", "sodas_split", "fm_cache", "fm_weights")
    entries = [(k, v) for k, v in paths.items() if k not in ("_file", "norm")]
    entries += [(f"norm[{mod}]", v) for mod, v in paths.get("norm", {}).items()]
    missing = 0
    for key, value in entries:
        check_val = value
        if key == "sodas_split" and value:
            expanded = os.path.expanduser(value)
            if not os.path.isabs(expanded):
                if not paths.get("sodas_root"):
                    print(f"  {'optional (no sodas_root)':<26s} {key:<16s} {value}")
                    continue
                check_val = os.path.join(paths["sodas_root"], expanded)
            else:
                check_val = expanded
        exists = bool(check_val) and os.path.exists(check_val)
        if exists:
            state = "ok"
        elif key in created:
            state = "created automatically"
        elif key in optional and not value:
            state = "optional (not configured)"
        else:
            state = "MISSING"
            missing += 1
        print(f"  {state:<26s} {key:<16s} {check_val}")
        if key == "pastis_root" and exists and not os.path.isfile(os.path.join(check_val, "metadata.geojson")):
            print("  MISSING                    metadata.geojson inside pastis_root")
            missing += 1
    return missing


if __name__ == "__main__":
    import sys
    sys.exit(1 if check_paths(sys.argv[1] if len(sys.argv) > 1 else None) else 0)
