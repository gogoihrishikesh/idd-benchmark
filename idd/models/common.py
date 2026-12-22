import importlib.util, os, subprocess
from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F

from ..labels import IGNORE

SCRATCH = Path(os.environ.get("IDD_SCRATCH", "/kaggle/temp"))


def cross_entropy(out, y):
    return F.cross_entropy(out, y, ignore_index=IGNORE)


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


def gdrive_weights(pattern, filename, gdrive_id, help_text):
    import glob
    found = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if found:
        return found[0]
    out = SCRATCH / filename
    if not out.exists():
        try:
            import gdown
            gdown.download(id=gdrive_id, output=str(out), quiet=False)
        except Exception as e:
            print("download failed:", e)
    if not out.exists():
        raise FileNotFoundError(help_text)
    return str(out)


def load_matching(net, path, label):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    own = net.state_dict()
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ck.get("state_dict", ck).items()}
    good = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
    if len(good) <= 100:
        raise RuntimeError(f"only {len(good)} pretrained tensors matched: wrong weights file?")
    own.update(good)
    net.load_state_dict(own)
    print(f"{label}: loaded {len(good)} ImageNet tensors")
