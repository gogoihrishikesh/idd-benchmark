"""One 26x26 confusion matrix, merged to get the 16-class and 7-class scores."""
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .labels import L3_TO_L1, L3_TO_L2, NUM_CLASSES, IGNORE


def confusion(pred, gt):
    keep = gt != IGNORE
    return torch.bincount(gt[keep] * NUM_CLASSES + pred[keep], minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def merge(cm, mapping):
    M = np.eye(max(mapping) + 1)[mapping]
    return M.T @ cm @ M


def iou_from(cm):
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    return np.where(union > 0, tp / np.maximum(union, 1), np.nan)


def scores(cm):
    cm = cm.astype(np.float64)
    return dict(miou26=100*np.nanmean(iou_from(cm)),
                miou16=100*np.nanmean(iou_from(merge(cm, L3_TO_L2))),
                miou7=100*np.nanmean(iou_from(merge(cm, L3_TO_L1))),
                pixacc=100*np.diag(cm).sum()/max(cm.sum(), 1))


@torch.no_grad()
def evaluate(net, loader, device, tq, desc="Validating", show=True, distributed=False):
    net.eval()
    amp = device == "cuda"
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64, device=device)
    loss_sum, n = 0.0, 0
    for x, y in tq(loader, desc=desc, unit="batch", leave=False, disable=not show):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device, enabled=amp):
            out = net(x)
            loss = F.cross_entropy(out, y, ignore_index=IGNORE)
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
        cm += confusion(out.argmax(1), y)
    if distributed:                                  # add up the shards from all GPUs
        totals = torch.tensor([loss_sum, n], dtype=torch.float64, device=device)
        dist.all_reduce(cm)
        dist.all_reduce(totals)
        loss_sum, n = totals.tolist()
    return cm.cpu().numpy(), loss_sum / n
