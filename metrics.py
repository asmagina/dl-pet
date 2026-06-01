import torch


def pixel_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def _preds_targets(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    preds = logits.argmax(dim=1)  # (B, H, W)
    return preds, targets


def iou_per_class(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """IoU для каждого класса, shape (num_classes,)."""
    preds, targets = _preds_targets(logits, targets)
    ious = []

    for c in range(num_classes):
        if ignore_index is not None and c == ignore_index:
            continue
        pred_c = preds == c
        target_c = targets == c
        inter = (pred_c & target_c).sum().float()
        union = (pred_c | target_c).sum().float()
        iou = inter / union if union > 0 else torch.tensor(1.0, device=logits.device)
        ious.append(iou)

    return torch.stack(ious)


def mean_iou(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int | None = None,
) -> float:
    return iou_per_class(logits, targets, num_classes, ignore_index).mean().item()


def dice_per_class(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    preds, targets = _preds_targets(logits, targets)
    dices = []

    for c in range(num_classes):
        pred_c = preds == c
        target_c = targets == c
        inter = (pred_c & target_c).sum().float()
        denom = pred_c.sum().float() + target_c.sum().float()
        dice = (2 * inter / denom) if denom > 0 else torch.tensor(1.0, device=logits.device)
        dices.append(dice)

    return torch.stack(dices)


def mean_dice(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    return dice_per_class(logits, targets, num_classes).mean().item()


# --- только класс "машина" (class 1), часто полезнее для Carvana ---
def foreground_iou(logits: torch.Tensor, targets: torch.Tensor, fg_class: int = 1) -> float:
    preds = logits.argmax(dim=1)
    pred_fg = preds == fg_class
    target_fg = targets == fg_class
    inter = (pred_fg & target_fg).sum().float()
    union = (pred_fg | target_fg).sum().float()
    return (inter / union).item() if union > 0 else 1.0


def foreground_dice(logits: torch.Tensor, targets: torch.Tensor, fg_class: int = 1) -> float:
    preds = logits.argmax(dim=1)
    pred_fg = preds == fg_class
    target_fg = targets == fg_class
    inter = (pred_fg & target_fg).sum().float()
    denom = pred_fg.sum().float() + target_fg.sum().float()
    return (2 * inter / denom).item() if denom > 0 else 1.0



import numpy as np


def binary_iou(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """pred_mask, true_mask: bool или 0/1, одна картинка H×W."""
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)
    inter = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    return 1.0 if union == 0 else inter / union


def binary_dice(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)
    inter = np.logical_and(pred, true).sum()
    denom = pred.sum() + true.sum()
    return 1.0 if denom == 0 else 2 * inter / denom


pip install torchmetrics

import torch
from torchmetrics.classification import MulticlassJaccardIndex, MulticlassF1Score
num_classes = 2
iou_metric = MulticlassJaccardIndex(num_classes=num_classes, average="macro").to(device)
dice_metric = MulticlassF1Score(num_classes=num_classes, average="macro").to(device)
# F1 для сегментации = Dice (для бинарного случая)
for images, targets in loader:
    images = images.to(device)
    targets = targets.to(device)
    logits = model(images)
    iou_metric.update(logits, targets)
    dice_metric.update(logits, targets)
print("mIoU:", iou_metric.compute().item())
print("mDice (via F1 macro):", dice_metric.compute().item())
# только foreground (class 1):
iou_fg = MulticlassJaccardIndex(num_classes=2, average="none").to(device)
iou_fg.update(logits, targets)
print("IoU per class:", iou_fg.compute())  # [IoU_bg, IoU_car]



from torchmetrics.classification import BinaryF1Score
dice_fg = BinaryF1Score().to(device)
preds = logits.argmax(dim=1)
dice_fg.update(preds == 1, targets == 1)
print("Dice (fg):", dice_fg.compute().item())

import numpy as np
from sklearn.metrics import jaccard_score, f1_score
# одна маска H×W, классы 0/1
pred = logits.argmax(dim=1)[0].cpu().numpy().ravel()
true = targets[0].cpu().numpy().ravel()
iou_car = jaccard_score(true, pred, labels=[1], average="macro")  # IoU класса 1
dice_car = f1_score(true, pred, labels=[1], average="macro")      # F1 = Dice для binary



