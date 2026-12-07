"""Confusion matrix and derived semantic segmentation metrics."""

from typing import Dict, Optional, Sequence

import numpy as np
import torch


class ConfusionMatrix:
    """Rows are ground truth, columns are predictions."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.matrix.fill(0)

    def add(self, predicted, target, ignore_index: Optional[int] = None) -> None:
        if torch.is_tensor(predicted):
            predicted = predicted.detach().cpu().numpy()
        if torch.is_tensor(target):
            target = target.detach().cpu().numpy()
        predicted = np.asarray(predicted).reshape(-1).astype(np.int64)
        target = np.asarray(target).reshape(-1).astype(np.int64)
        keep = (target >= 0) & (target < self.num_classes)
        if ignore_index is not None:
            keep &= target != ignore_index
        index = self.num_classes * target[keep] + predicted[keep]
        self.matrix += np.bincount(index, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes
        )

    def value(self) -> np.ndarray:
        return self.matrix.copy()


def analyse_confusion_matrix(matrix: np.ndarray, class_names: Sequence[str] = None) -> Dict:
    """Overall accuracy, mIoU, and macro precision / recall / F1 in percent.

    Classes absent from both ground truth and predictions are omitted from
    `mIoU`; `mIoU_all` assigns 0 IoU to absent classes; `mIoU_present` averages
    only over classes present in ground truth.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    tp = np.diag(matrix)
    fp = matrix.sum(axis=0) - tp
    fn = matrix.sum(axis=1) - tp
    seen = (tp + fp + fn) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(seen, tp / (tp + fp + fn), np.nan)
        precision = np.where(seen, np.nan_to_num(tp / (tp + fp)), np.nan)
        recall = np.where(seen, np.nan_to_num(tp / (tp + fn)), np.nan)
        f1 = np.where(seen, 2 * tp / (2 * tp + fp + fn), np.nan)
    total = matrix.sum()
    names = class_names or [str(i) for i in range(len(tp))]
    return {
        "Accuracy": float(100 * tp.sum() / max(total, 1)),
        "mIoU": float(100 * np.nanmean(iou)),
        # On PLANTEUR, all 5 folds contain all 8/8 classes in both val and test splits (mIoU == mIoU_all).
        "mIoU_all": float(100 * np.mean(np.nan_to_num(iou))),
        "mIoU_present": float(np.mean(np.nan_to_num(iou[matrix.sum(axis=1) > 0]))) * 100
        if (matrix.sum(axis=1) > 0).any()
        else float("nan"),
        "MACRO_F1": float(100 * np.nanmean(f1)),
        "MACRO_Precision": float(100 * np.nanmean(precision)),
        "MACRO_Recall": float(100 * np.nanmean(recall)),
        "per_class": {
            name: {
                "IoU": float(100 * iou[i]) if seen[i] else None,
                "F1": float(100 * f1[i]) if seen[i] else None,
                "support": int(matrix[i].sum()),
            }
            for i, name in enumerate(names)
        },
    }
