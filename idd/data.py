"""Index IDD Part I + II, build and cache 26-class masks, dataset and augmentation."""
import glob, hashlib, json, random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from . import datasets
from .labels import NAME_TO_L3, IGNORE

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def key_of(p, marker):
    # (split, drive, frame) from .../<split>/<drive>/<frame><marker>...
    return (p.parent.parent.name, p.parent.name, p.name.split(marker)[0])


def index_part(part, root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} not found. Copy the path from the Kaggle 'Input' panel into configs/common.yaml")
    imgs, jsons = {}, {}
    for p in root.rglob("*_leftImg8bit.*"):
        imgs[key_of(p, "_leftImg8bit")] = p
    for p in root.rglob("*_polygons.json"):
        jsons[key_of(p, "_gtFine")] = p
    rows = []
    for k, j in sorted(jsons.items()):
        split, drive, frame = k
        if split in ("train", "val") and k in imgs:
            rows.append(dict(part=part, split=split, img=str(imgs[k]), json=str(j),
                             key=f"{part}__{split}__{drive}__{frame}"))
    missing = sum(1 for k in jsons if k not in imgs)
    print(f"{part}: {len(rows)} labelled pairs | labels without an image: {missing}")
    return rows


def index_cityscapes(part, root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} not found. Copy the path from the Kaggle 'Input' panel into configs/cityscapes.yaml")
    imgs = {key_of(p, "_leftImg8bit"): p for p in root.rglob("*_leftImg8bit.png")}
    labels = {key_of(p, "_gtFine"): p for p in root.rglob("*_gtFine_labelIds.png")}
    rows = [dict(part=part, split=k[0], img=str(imgs[k]), json=str(j), key=f"{part}__{k[0]}__{k[1]}__{k[2]}")
            for k, j in sorted(labels.items()) if k[0] in ("train", "val") and k in imgs]
    print(f"{part}: {len(rows)} labelled pairs")
    return rows


def index_dataset(cfg, smoke=False, allow_count_mismatch=False):
    index = index_cityscapes if cfg.get("dataset", "").startswith("cityscapes") else index_part
    df = pd.DataFrame([r for part, root in cfg["roots"].items() for r in index(part, root)])
    if not len(df):
        raise RuntimeError(f"no labelled images found under {list(cfg['roots'].values())}")
    if smoke:
        df = pd.concat([df[(df.split == s) & (df.part == p)].head(n)
                        for s, n in (("train", 16), ("val", 4)) for p in cfg["roots"]])
    df = df.reset_index(drop=True)
    print(df.groupby(["part", "split"]).size())
    if not smoke:
        found = df.split.value_counts().to_dict()
        wrong = {s: (found.get(s, 0), n) for s, n in cfg["expected_counts"].items() if found.get(s, 0) != n}
        if wrong:
            msg = f"image counts differ (found, expected): {wrong}"
            if not allow_count_mismatch:
                raise RuntimeError(msg + ". Check the attached dataset, or pass --allow-count-mismatch.")
            print("WARNING:", msg)
    return df


def rasterize(json_path):
    """Same drawing rules as the official json2labelImg.py."""
    with open(json_path) as f:
        ann = json.load(f)
    mask = Image.new("L", (int(ann["imgWidth"]), int(ann["imgHeight"])), IGNORE)
    draw, unknown = ImageDraw.Draw(mask), []
    for obj in ann["objects"]:
        name, poly = obj["label"], obj["polygon"]
        if obj.get("deleted", 0) or len(poly) < 3:
            continue
        if name not in NAME_TO_L3 and name.endswith("group"):
            name = name[:-5]
        if name not in NAME_TO_L3:
            unknown.append(name)
            continue
        draw.polygon([tuple(pt) for pt in poly], fill=NAME_TO_L3[name])
    return mask, unknown


def cache_one(job):
    row, cache, (H, W) = job
    out_img, out_lbl = cache / "img" / f"{row['key']}.jpg", cache / "lbl" / f"{row['key']}.png"
    if out_img.exists() and out_lbl.exists():
        return []
    img = cv2.imread(row["img"], cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"unreadable image: {row['img']}")
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    mask, unknown = rasterize(row["json"])
    mask.resize((W, H), Image.NEAREST).save(out_lbl)
    cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return unknown


CACHE_INFO = "idd_cache_info.json"


def cache_signature(cfg):
    """A saved cache is only valid for the same size and label table."""
    labels = json.dumps(NAME_TO_L3, sort_keys=True).encode()
    return {"eval_size": list(cfg["eval_size"]), "labels_sha1": hashlib.sha1(labels).hexdigest()}


def find_prebuilt(df, cfg):
    """Use an attached cache dataset (made by notebooks/make_cache.ipynb) if there is one."""
    pattern = cfg.get("prebuilt_cache", "/kaggle/input/**/" + CACHE_INFO)
    found = sorted(glob.glob(pattern, recursive=True)) if pattern else []
    if not found:
        return None
    if len(found) > 1:
        raise RuntimeError(f"more than one saved cache attached: {found}. Attach only one.")
    info = json.loads(Path(found[0]).read_text())
    wrong = {k: (info.get(k), v) for k, v in cache_signature(cfg).items() if info.get(k) != v}
    if wrong:
        raise RuntimeError(f"saved cache does not match the config (cache, config): {wrong}. Rebuild it or remove it.")
    root = Path(found[0]).parent
    have = {p.stem for p in (root / "img").glob("*.jpg")} & {p.stem for p in (root / "lbl").glob("*.png")}
    missing = sum(1 for k in df.key if k not in have)
    if missing:
        raise RuntimeError(f"saved cache at {root} lacks {missing} of {len(df)} images. Rebuild it or remove it.")
    return root


def with_cache_paths(df, cache):
    df = df.copy()
    df["img_c"] = [str(cache / "img" / f"{k}.jpg") for k in df.key]
    df["lbl_c"] = [str(cache / "lbl" / f"{k}.png") for k in df.key]
    return df


def city_one(job):
    """Resize one Cityscapes pair and map labelIds to the 19 trainIds. JPEG loads much faster than the PNG."""
    row, out, (H, W) = job
    out_img, out_lbl = out / f"{row['key']}.jpg", out / f"{row['key']}.png"
    if out_img.exists() and out_lbl.exists():
        return
    img = cv2.imread(row["img"], cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"unreadable image: {row['img']}")
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    lut = np.full(256, IGNORE, np.uint8)
    lut[datasets.CITY_IDS] = np.arange(19)
    Image.fromarray(lut[np.array(Image.open(row["json"]))]).resize((W, H), Image.NEAREST).save(out_lbl)
    cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def build_cityscapes_cache(df, cfg, smoke, tq):
    H, W = cfg["eval_size"]
    out = Path(cfg["cache_dir"]) / f"{H}x{W}" / ("smoke" if smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(r, out, (H, W)) for r in df.to_dict("records")]
    with Pool(cfg["num_workers"]) as pool:
        for _ in tq(pool.imap_unordered(city_one, jobs, chunksize=8), total=len(jobs),
                    desc="Caching images", unit="img", leave=False):
            pass
    df = df.copy()
    df["img_c"] = [str(out / f"{k}.jpg") for k in df.key]
    df["lbl_c"] = [str(out / f"{k}.png") for k in df.key]
    print(f"cached {len(df)} pairs at {W}x{H}")
    return df


def build_cache(df, cfg, smoke, tq):
    if cfg.get("dataset", "").startswith("cityscapes"):
        return build_cityscapes_cache(df, cfg, smoke, tq)
    saved = find_prebuilt(df, cfg)
    if saved:
        print(f"using saved cache: {saved}")
        return with_cache_paths(df, saved)
    cache = Path(cfg["cache_dir"]) / ("smoke" if smoke else "full")
    (cache / "img").mkdir(parents=True, exist_ok=True)
    (cache / "lbl").mkdir(parents=True, exist_ok=True)
    jobs = [(r, cache, tuple(cfg["eval_size"])) for r in df.to_dict("records")]
    unknown = []
    with Pool(cfg["num_workers"]) as pool:
        for u in tq(pool.imap_unordered(cache_one, jobs, chunksize=8), total=len(jobs),
                    desc="Caching images", unit="img", leave=False):
            unknown += u
    df = with_cache_paths(df, cache)
    print(f"cached {len(df)} pairs | unknown label names:",
          pd.Series(unknown).value_counts().to_dict() if unknown else "none")
    return df


class IDD(Dataset):
    def __init__(self, frame, train, cfg):
        self.imgs, self.lbls, self.train = frame.img_c.tolist(), frame.lbl_c.tolist(), train
        self.crop, self.scale = tuple(cfg["crop_size"]), tuple(cfg["scale_range"])
        self.lut = datasets.get(cfg.get("dataset", "idd")).lut      # 16- or 7-class training

    def __len__(self):
        return len(self.imgs)

    def augment(self, img, m):
        ch, cw = self.crop
        s = random.uniform(*self.scale)
        h, w = m.shape
        rh, rw = round(ch / s), round(cw / s)          # region that becomes the crop
        y = random.randint(0, max(h - rh, 0))
        x = random.randint(0, max(w - rw, 0))
        img, m = img[y:y+rh, x:x+rw], m[y:y+rh, x:x+rw]
        ph, pw = rh - m.shape[0], rw - m.shape[1]
        if ph or pw:
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(124, 116, 104))
            m = cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
        img = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(m, (cw, ch), interpolation=cv2.INTER_NEAREST)
        if random.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        if random.random() < 0.5:
            alpha, beta = random.uniform(0.75, 1.25), random.uniform(-25, 25)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255)
        return img, m

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.imgs[i]), cv2.COLOR_BGR2RGB)
        m = np.array(Image.open(self.lbls[i]))
        if self.lut is not None:
            m = self.lut[m]
        if self.train:
            img, m = self.augment(img, m)
        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(m.astype(np.int64).copy())


class Stream:
    """Sampler for one block of iterations [start, end) out of an endless shuffled stream.
    The order depends only on the seed, so a resumed run continues with the same images."""
    def __init__(self, n, batch, seed, rank=0, world=1):
        self.n, self.batch, self.seed, self.rank, self.world = n, batch, seed, rank, world
        self.start = self.end = 0

    def __len__(self):
        return (self.end - self.start) * (self.batch // self.world)

    def __iter__(self):
        per_pass = self.n // self.batch                  # full batches in one pass over the data
        number, order = None, None
        for it in range(self.start, self.end):
            p, k = divmod(it, per_pass)
            if p != number:
                number, order = p, np.random.default_rng((self.seed, p)).permutation(self.n)
            yield from order[k * self.batch:(k + 1) * self.batch][self.rank::self.world].tolist()


def seed_worker(_):
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)
    cv2.setNumThreads(0)
