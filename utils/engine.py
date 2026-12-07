"""Training and evaluation loops shared by the classification and the
segmentation scripts.

Every model returns a dict with at least `logits` and implements
`model.loss(outputs, target)`, so the loops do not depend on the model.
"""

import time
from typing import Dict, Optional

import torch

from utils.metrics import ConfusionMatrix, analyse_confusion_matrix


def to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device,
    logger=None,
    display_step: int = 50,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    max_steps: Optional[int] = None,
) -> float:
    model.train()
    total, count, start = 0.0, 0, time.time()
    n_steps = len(loader) if max_steps is None else min(len(loader), max_steps)
    for step, (inputs, target) in enumerate(loader, start=1):
        if step > n_steps:
            break
        inputs, target = to_device(inputs, device), target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            outputs = model(inputs)
            loss = model.loss(outputs, target)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item()
        count += 1
        if logger is not None and step % display_step == 0:
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"  step {step}/{n_steps}  loss {total / count:.4f}  lr {lr:.2e}  "
                f"{(time.time() - start) / step:.2f} s/it"
            )
    return total / max(count, 1)


@torch.no_grad()
def evaluate_cls(model, loader, device, num_classes: int, class_names=None,
                 use_amp: bool = False, logger=None, tag: str = "val") -> Dict:
    """Metrics of the main head and, when the model has slot heads, of the
    ensemble mean head + every slot head (average of the probabilities)."""
    model.eval()
    main = ConfusionMatrix(num_classes)
    ensemble = None
    total, count = 0.0, 0
    for inputs, target in loader:
        inputs, target = to_device(inputs, device), target.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(inputs)
            loss = model.loss(outputs, target)
        total += loss.item()
        count += 1
        main.add(outputs["logits"].argmax(1), target)
        if "slot_logits" in outputs:
            ensemble = ensemble or ConfusionMatrix(num_classes)
            probs = outputs["logits"].float().softmax(-1) + outputs["slot_logits"].float().softmax(-1).sum(1)
            ensemble.add(probs.argmax(1), target)
    metrics = analyse_confusion_matrix(main.value(), class_names)
    metrics["loss"] = total / max(count, 1)
    metrics["confusion"] = main.value()
    if ensemble is not None:
        metrics["ensemble"] = analyse_confusion_matrix(ensemble.value(), class_names)
        metrics["ensemble"]["confusion"] = ensemble.value()
    if logger is not None:
        line = (f"  {tag}: loss {metrics['loss']:.4f}  OA {metrics['Accuracy']:.2f}  "
                f"F1 {metrics['MACRO_F1']:.2f}  mIoU {metrics['mIoU']:.2f}")
        if ensemble is not None:
            line += f"  | ensemble F1 {metrics['ensemble']['MACRO_F1']:.2f}"
        logger.info(line)
    return metrics


@torch.no_grad()
def evaluate_seg(model, loader, device, num_classes: int, ignore_index: int,
                 use_amp: bool = False, logger=None, tag: str = "val") -> Dict:
    model.eval()
    matrix = ConfusionMatrix(num_classes)
    total, count = 0.0, 0
    for inputs, target in loader:
        inputs, target = to_device(inputs, device), target.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(inputs)
            loss = model.loss(outputs, target)
        total += loss.item()
        count += 1
        matrix.add(outputs["logits"].argmax(1), target, ignore_index=ignore_index)
    metrics = analyse_confusion_matrix(matrix.value())
    metrics["loss"] = total / max(count, 1)
    metrics["confusion"] = matrix.value()
    if logger is not None:
        logger.info(f"  {tag}: loss {metrics['loss']:.4f}  mIoU {metrics['mIoU']:.2f}  "
                    f"OA {metrics['Accuracy']:.2f}")
    return metrics
