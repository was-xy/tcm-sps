"""Experiment configuration registry for PASTIS-R, SODAS, and PLANTEUR.

Run `python -m configs.experiments` to list all registered experiment names.
All end-to-end runs share the unified optimization protocol: AdamW (lr=1e-3,
weight_decay=1e-2, no learning-rate search), 60 epochs, lr x 0.1 at epoch 50,
cross-entropy loss, batch size 4. Cross-attention and TSViT train with FP16
mixed precision (evaluation always uses FP32).
"""

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

MM = ("S2", "S1A", "S1D")

DATASETS = {
    "pastis": dict(
        streams=MM, num_classes=19, n_folds=5, select="val",
        metric="mIoU", drop_on_val=True, val_every=(1, 1, 0), seeds=(1,),
    ),
    "planteur": dict(
        streams=MM, num_classes=8, n_folds=5, select="val",
        metric="mIoU", drop_on_val=False, val_every=(1, 1, 0),
        seeds=(1, 2, 3), eval_batch=1,
    ),
    "sodas": dict(
        streams=("S2", "S1", "S1coh"), num_classes=20, n_folds=1, select="val",
        metric="mIoU_present", drop_on_val=False, val_every=(10, 1, 50),
        seeds=(1, 2, 3, 4, 5),
    ),
}

RAW_MODELS = ("utae", "late_raw", "composite", "early", "decision", "xattn")


@dataclass
class Config:
    name: str
    table: str
    description: str
    model: str                      # frontend | fusion | utae | late_raw | composite | early | decision | xattn | backbone
    frontend: str = "none"          # tcm | nocal | fixed | ltae | none
    streams: Tuple[str, ...] = ("S2",)
    modality: str = "S2"
    dataset: str = "pastis"         # pastis | planteur | sodas
    # Temporal front-end
    dispersion: str = "std"         # std (mean + std) | mean
    slots: int = 4                  # K seasonal windows (or content queries for nocal; 1 for ltae)
    flat: bool = False              # False: separate K window maps; True: concatenated feature map
    window_mask: bool = True        # empty-window masking for TCM
    fixed_mode: str = "calendar"    # calendar | monthly
    dim: int = 64
    heads: int = 4
    pe_dim: int = 32
    tcm_sigma: float = 0.5
    # Soft-Parcel Statistics (applied per fused window map with shared weights)
    sps: bool = False
    sps_heads: int = 4
    sps_qk_dim: int = 8
    sps_radius: int = 3             # 7x7 dilated neighborhood (13x13 pixel footprint) with dilation=2
    sps_dilation: int = 2
    # Data augmentation and label fraction
    drop_rate: Tuple[float, float] = (0.4, 0.4)
    sar_drop_rate: Tuple[float, float] = (0.2, 0.2)
    drop_on_val: bool = True
    train_fraction: float = 1.0
    # Training protocol
    epochs: int = 60
    batch_size: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-2
    milestones: Tuple[int, ...] = (50,)
    loss: str = "ce"
    select_metric: str = "mIoU"
    max_steps_per_epoch: Optional[int] = None
    scheduler: str = "multistep"
    warmup_epochs: int = 0
    amp: bool = False               # FP16 mixed precision for cross-attention and TSViT training
    # Cross-backbone options
    backbone: str = ""              # uconvlstm | unet3d | tsvit
    tsvit_patch: int = 4

    @property
    def num_classes(self) -> int:
        return DATASETS[self.dataset]["num_classes"]

    @property
    def n_folds(self) -> int:
        return DATASETS[self.dataset]["n_folds"]

    @property
    def protocol(self) -> dict:
        return DATASETS[self.dataset]

    @property
    def multi_stream(self) -> bool:
        return len(self.streams) > 1

    def validate_epoch(self, epoch: int, epochs: int) -> bool:
        """Whether to evaluate on validation after 0-indexed `epoch`."""
        every = self.protocol["val_every"]
        if every is None:
            return False
        early, late, phase = every
        e1 = epoch + 1
        step = early if e1 <= phase else late
        return e1 % step == 0 or epoch == epochs - 1

    def validate(self) -> "Config":
        if self.model not in ("frontend", "fusion", "utae", "late_raw", "composite",
                              "early", "decision", "xattn", "backbone"):
            raise ValueError(f"Invalid model type: {self.model!r}")
        if self.frontend not in ("tcm", "nocal", "fixed", "ltae", "none"):
            raise ValueError(f"Invalid frontend: {self.frontend!r}")
        if self.model != "backbone" and (self.frontend == "none") != (self.model in RAW_MODELS):
            raise ValueError(f"Incompatible model/frontend: {(self.model, self.frontend)}")
        if (self.model == "backbone") != (self.backbone in ("uconvlstm", "unet3d", "tsvit")):
            raise ValueError(f"Invalid backbone: {self.backbone!r}")
        if self.model == "backbone" and self.frontend not in ("none", "tcm"):
            raise ValueError(f"Unsupported backbone frontend: {self.frontend!r}")
        if self.dispersion not in ("std", "mean") or self.fixed_mode not in ("calendar", "monthly"):
            raise ValueError("Invalid dispersion or fixed_mode")
        if self.dispersion == "mean" and self.frontend != "tcm":
            raise ValueError("dispersion='mean' is only defined for TCM")
        if self.flat and self.frontend != "tcm":
            raise ValueError("flat=True is only defined for TCM")
        if self.frontend == "nocal" and self.window_mask:
            raise ValueError("empty-window masking requires frontend='tcm' (calendar=True)")
        if self.frontend == "ltae" and self.slots != 1:
            raise ValueError("ltae front-end outputs 1 map (slots=1)")
        if self.sps and self.model not in ("frontend", "fusion", "backbone"):
            raise ValueError("SPS applies to front-end window maps")
        if self.dataset not in DATASETS:
            raise ValueError(f"Unknown dataset: {self.dataset!r}")
        proto = DATASETS[self.dataset]
        if not all(s in proto["streams"] for s in self.streams) or self.modality != self.streams[0]:
            raise ValueError(f"Invalid stream specification: {self.streams}")
        if self.select_metric != proto["metric"] or self.drop_on_val != proto["drop_on_val"]:
            raise ValueError(f"Protocol mismatch for dataset {self.dataset!r}")
        if self.model == "early" and tuple(self.sar_drop_rate) != (0.0, 0.0):
            raise ValueError("Early fusion keeps all SAR dates for interpolation onto kept S2 dates")
        if self.dim % self.heads != 0 or (self.dim // self.heads) % 2 != 0:
            raise ValueError("dim must be divisible by 2 * heads")
        if not (0.0 < self.train_fraction <= 1.0):
            raise ValueError("train_fraction must lie in (0, 1]")
        if self.amp and not (self.model == "xattn" or self.backbone == "tsvit"):
            raise ValueError("AMP is enabled only for cross-attention and TSViT")
        return self


MAIN = dict(frontend="tcm", dispersion="std", slots=4, flat=False, window_mask=True, sps=True)

FUSION_BASELINES = (
    ("early", "Early fusion (SAR interpolated onto kept S2 dates)", dict(model="early", sar_drop_rate=(0.0, 0.0))),
    ("late", "Late fusion (one U-TAE per stream, concatenated decoder features)", dict(model="late_raw")),
    ("decision", "Decision fusion (one U-TAE per stream, averaged logits)", dict(model="decision")),
    ("xattn", "S2-centered temporal cross-attention (FP16 training)", dict(model="xattn", amp=True)),
)


def _mm(name: str, table: str, desc: str, **kw) -> Config:
    kw.setdefault("model", "fusion")
    return Config(name=f"pastis_mm_{name}", table=table, description=desc, streams=MM, **kw)


def _s2(name: str, table: str, desc: str, **kw) -> Config:
    kw.setdefault("model", "frontend")
    return Config(name=f"pastis_s2_{name}", table=table, description=desc, streams=("S2",), **kw)


def _xd(dataset: str, name: str, table: str, desc: str, **kw) -> Config:
    kw.setdefault("model", "fusion")
    proto = DATASETS[dataset]
    return Config(
        name=f"{dataset}_{name}", table=table, description=desc,
        streams=proto["streams"], dataset=dataset,
        select_metric=proto["metric"], drop_on_val=proto["drop_on_val"], **kw,
    )


def _build_registry() -> List[Config]:
    cfgs: List[Config] = []

    # Table 1: Multi-modal comparison on PASTIS-R (official 5-fold CV, seed 1)
    cfgs.append(_mm("tcm_sps", "Table 1", "Ours (MM): TCM (mu, sigma, K=4, separate maps) + SPS", **MAIN))
    for key, desc, kw in FUSION_BASELINES:
        cfgs.append(_mm(key, "Table 1", desc, **kw))

    # Table 2a: Full-model component and window-count ablations (with SPS, PASTIS-R MM)
    cfgs += [
        _mm("tcm", "Table 2a", "w/o SPS", **dict(MAIN, sps=False)),
        _mm("nocal_sps", "Table 2a", "w/o Calendar Prior (TCM calendar=False, K=4, mu+sigma, +SPS)",
            frontend="nocal", slots=4, sps=True, window_mask=False),
        _mm("tcm_mean_sps", "Table 2a", "Mean only (w/o std, +SPS)", **dict(MAIN, dispersion="mean")),
        _mm("tcm_flat_sps", "Table 2a", "Concatenated window interface (+SPS)", **dict(MAIN, flat=True)),
        _mm("tcm_k1_sps", "Table 2a", "Window count K=1 (+SPS)", **dict(MAIN, slots=1)),
        _mm("tcm_k2_sps", "Table 2a", "Window count K=2 (+SPS)", **dict(MAIN, slots=2)),
        _mm("tcm_k8_sps", "Table 2a", "Window count K=8 (+SPS)", **dict(MAIN, slots=8)),
    ]

    # Table 2b & Table S2a note: Temporal aggregation strategies (without SPS, PASTIS-R MM)
    cfgs += [
        _mm("composite_monthly", "Table 2b", "Pre-network monthly composite (mean+std)", model="composite"),
        _mm("fixed_calendar", "Table 2b", "In-network fixed equal-width windows (4 x 106.5-day win, mean+std)",
            frontend="fixed", slots=4, window_mask=False),
        _mm("ltae_front", "Table 2b", "L-TAE-style attentive mean front-end (16 heads)",
            frontend="ltae", slots=1, window_mask=False),
        _mm("nocal", "Table 2b", "w/o Calendar Prior (w/o SPS)", frontend="nocal", slots=4, window_mask=False),
        _mm("tcm_flat", "Table S2a", "Concatenated window interface (w/o SPS)", **dict(MAIN, flat=True, sps=False)),
    ]

    # Table 2c: Low-label ablations (10% training patches per fold, PASTIS-R MM)
    cfgs += [
        _mm("tcm_sps_lab10", "Table 2c", "Ours (MM), 10% labels", **MAIN, train_fraction=0.10),
        _mm("nocal_sps_lab10", "Table 2c", "w/o Calendar Prior (+SPS), 10% labels",
            frontend="nocal", slots=4, sps=True, window_mask=False, train_fraction=0.10),
        _mm("tcm_lab10", "Table 2c", "w/o SPS, 10% labels", **dict(MAIN, sps=False), train_fraction=0.10),
        _mm("nocal_lab10", "Table 2c", "w/o Calendar Prior (w/o SPS), 10% labels",
            frontend="nocal", slots=4, window_mask=False, train_fraction=0.10),
    ]

    # Table S2a & Table 3a (U-TAE row): S2-only comparison on PASTIS-R
    cfgs += [
        _s2("utae", "Table 3a/S2a", "S2 U-TAE (raw sequence, shared PixelStem)", model="utae"),
        _s2("composite_monthly", "Table S2a", "S2 pre-network monthly composite (mean+std)", model="composite"),
        _s2("fixed_monthly", "Table S2a", "S2 in-network fixed equal-width windows (14 win over 426-day span, mean+std)",
            frontend="fixed", fixed_mode="monthly", window_mask=False),
        _s2("ltae_front", "Table S2a", "S2 L-TAE-style attentive mean front-end",
            frontend="ltae", slots=1, window_mask=False),
        _s2("tcm", "Table S2a", "S2 TCM (w/o SPS)", **dict(MAIN, sps=False)),
        _s2("tcm_sps", "Table 3a/S2a", "Ours (S2): U-TAE + TCM + SPS", **MAIN),
    ]

    # Table 3a: Cross-backbone generality on PASTIS-R (S2, 5-fold CV, seed 1)
    for bb, label in (("uconvlstm", "U-ConvLSTM"), ("unet3d", "3D U-Net"), ("tsvit", "TSViT")):
        raw_kw = dict(drop_rate=(0.0, 0.0)) if bb == "unet3d" else {}
        shared_kw = dict(tsvit_patch=2, amp=True) if bb == "tsvit" else {}
        raw_name = f"{bb}_nodrop" if raw_kw else bb
        cfgs.append(_s2(raw_name, "Table 3a", f"{label} (raw sequence)",
                        model="backbone", backbone=bb, window_mask=False, **raw_kw, **shared_kw))
        cfgs.append(_s2(f"{bb}_tcm_sps", "Table 3a", f"{label} + TCM + SPS",
                        model="backbone", backbone=bb, **MAIN, **shared_kw))

    # Table 3c & Table S7: Cross-year SODAS 2021 (5 seeds, present-class mIoU)
    cfgs.append(_xd("sodas", "mm_tcm_sps", "Table 3c", "SODAS Ours (MM): TCM + SPS", **MAIN))
    for key, desc, kw in FUSION_BASELINES:
        cfgs.append(_xd("sodas", f"mm_{key}", "Table 3c", f"SODAS {desc}", **kw))
    proto_s = DATASETS["sodas"]
    cfgs.append(Config(
        name="sodas_s2_utae", table="Table 3c", description="SODAS S2 U-TAE (raw sequence)",
        streams=("S2",), dataset="sodas", model="utae", frontend="none",
        select_metric=proto_s["metric"], drop_on_val=proto_s["drop_on_val"],
    ))

    # Table 3d: Tropical cross-island PLANTEUR LOIO (3 seeds x 5 folds, official mIoU)
    cfgs.append(_xd("planteur", "mm_tcm_sps", "Table 3d", "PLANTEUR Ours (MM): TCM + SPS", **MAIN))
    for key, desc, kw in FUSION_BASELINES:
        cfgs.append(_xd("planteur", f"mm_{key}", "Table 3d", f"PLANTEUR {desc}", **kw))
    proto_p = DATASETS["planteur"]
    cfgs.append(Config(
        name="planteur_s2_utae", table="Table 3d", description="PLANTEUR S2 U-TAE (raw sequence)",
        streams=("S2",), dataset="planteur", model="utae", frontend="none",
        select_metric=proto_p["metric"], drop_on_val=proto_p["drop_on_val"],
    ))

    return [c.validate() for c in cfgs]


_LIST = _build_registry()
ALL: Dict[str, Config] = {c.name: c for c in _LIST}
if len(ALL) != len(_LIST):
    raise RuntimeError("Duplicate experiment name in registry")


def get_config(name: str) -> Config:
    key = name.strip()
    if key not in ALL:
        raise KeyError(f"Unknown experiment {name!r}. Run `python -m configs.experiments` to list valid names.")
    return copy.deepcopy(ALL[key])


def parse_exp_names(spec: str) -> List[str]:
    names = [tok.strip() for tok in str(spec).split(",") if tok.strip()]
    out = list(dict.fromkeys(names))
    unknown = [n for n in out if n not in ALL]
    if unknown:
        raise KeyError(f"Unknown experiment(s): {unknown}. Run `python -m configs.experiments` to list valid names.")
    return out


def list_experiments_text() -> str:
    lines = [f"{'NAME':<30s} {'TABLE':<14s} {'DATASET':<9s} DESCRIPTION", "-" * 96]
    for c in _LIST:
        lines.append(f"{c.name:<30s} {c.table:<14s} {c.dataset:<9s} {c.description}")
    lines.append(f"\nTotal: {len(_LIST)} end-to-end experiments.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(list_experiments_text())
