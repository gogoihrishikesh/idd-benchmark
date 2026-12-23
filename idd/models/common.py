import importlib.util, math, os, subprocess
from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F

from ..labels import IGNORE

SCRATCH = Path(os.environ.get("IDD_SCRATCH", "/kaggle/temp"))


def cross_entropy(out, y):
    """Mean over labelled pixels (0 if a batch has none)."""
    total = F.cross_entropy(out, y, ignore_index=IGNORE, reduction="sum")
    return total / (y != IGNORE).sum().clamp(min=1)


def make_criterion(cfg):
    """Pixel loss chosen by the recipe: plain cross-entropy, or OHEM (hardest pixels only)."""
    if cfg.get("loss", "ce") == "ce":
        return cross_entropy
    limit, keep = -math.log(cfg["ohem_thresh"]), int(cfg["ohem_keep"])

    def ohem(out, y):
        losses = F.cross_entropy(out.float(), y, ignore_index=IGNORE, reduction="none")[y != IGNORE]
        if not losses.numel():
            return out.sum() * 0
        n_min = min(keep or losses.numel() // 16, losses.numel())
        hard = losses[losses > limit]
        if hard.numel() < n_min:
            hard = losses.topk(max(n_min, 1)).values
        return hard.mean()
    return ohem


def standard_loss(out, y, criterion):
    return criterion(out, y)


def cbr(i, o, k=1, d=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=d*(k//2), dilation=d, groups=g, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def sep(i, o, d=1):
    return nn.Sequential(cbr(i, i, 3, d=d, g=i), cbr(i, o))


def upsample(t, like):
    return F.interpolate(t, size=like.shape[-2:], mode="bilinear", align_corners=False)


def deploy_params(net):                           # without the training-only heads
    return sum(p.numel() for n, p in net.named_parameters() if "seghead_" not in n and ".aux" not in n)


def get_repo(name, url, commit):
    repo = SCRATCH / name
    if not repo.exists():
        SCRATCH.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", "-q", url, str(repo)])
        subprocess.check_call(["git", "-C", str(repo), "checkout", "-q", commit])
    return repo


def load_py(path, name):                          # import one file without running the repo's package __init__
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def action_needed(lines):
    bar = "!" * 78
    print("\n".join(["", bar, "  ACTION NEEDED", bar, *["  " + l for l in lines], bar, ""]), flush=True)


def gdrive_weights(pattern, filename, gdrive_id, help_text):
    import glob
    found = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if found:
        print(f"weights: using attached {found[0]}")
        return found[0]
    out = SCRATCH / filename
    if not out.exists():
        print(f"weights: {filename} is not attached, trying to download it")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        try:
            import gdown
            if gdrive_id.startswith("folder:"):             # the authors only share a folder
                got = SCRATCH / (filename + ".folder")
                gdown.download_folder(id=gdrive_id[7:], output=str(got), quiet=True)
                for f in got.rglob(filename):
                    f.rename(out)
            else:
                gdown.download(id=gdrive_id, output=str(out), quiet=True)
        except Exception as e:
            print("download failed:", e)
    if not out.exists():
        action_needed([f"Add the pretrained weights file  {filename}",
                       "1. " + help_text,
                       "2. Upload it to your private Kaggle dataset (for example idd-pretrained)",
                       "3. Attach that dataset to this notebook (Add Input) and run again"])
        raise FileNotFoundError(f"missing pretrained weights: {filename}")
    return str(out)


def load_matching(net, path, label):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    own = net.state_dict()
    weights = next((ck[k] for k in ("state_dict_ema", "state_dict", "model") if k in ck), ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in weights.items()}
    good = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
    if len(good) <= 100:
        raise RuntimeError(f"only {len(good)} pretrained tensors matched: wrong weights file?")
    own.update(good)
    net.load_state_dict(own)
    print(f"{label}: loaded {len(good)} ImageNet tensors")
