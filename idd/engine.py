"""Optimiser, learning rate, one block of iterations, and the per-GPU training worker."""
import math, os, random, sys, time, warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm as _tqdm

from . import storage
from .data import IDD, Stream, seed_worker
from .metrics import evaluate, scores

# harmless DDP notices
warnings.filterwarnings("ignore", message="Grad strides do not match")
warnings.filterwarnings("ignore", message=r"barrier\(\): using the device")

DEVICE = None


def device():
    global DEVICE
    if DEVICE is None:
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return DEVICE


def section(title, run_dir=None):
    log(f"\n{'=' * 78}\n  {title}\n{'=' * 78}", run_dir)


def pairs(items, run_dir=None):
    width = max(len(k) for k in items)
    for k, v in items.items():
        log(f"  {k:<{width}} : {v}", run_dir)


def tq(it=None, **kw):
    kw.setdefault("file", sys.stdout)
    kw.setdefault("ncols", 90)
    kw.setdefault("mininterval", 10)
    kw.setdefault("dynamic_ncols", False)
    return _tqdm(it, **kw)


def log(msg, run_dir=None):
    print(msg, flush=True)
    if run_dir is not None:
        with open(run_dir / "train.log", "a") as f:
            f.write(str(msg) + "\n")


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_optimizer(net, cfg, is_head):
    # groups: (is decoder head, no weight decay). Norm, bias and position embeddings get none.
    groups = {}
    for n, p in net.named_parameters():
        groups.setdefault((is_head(n), p.ndim <= 1 or "pos_emb" in n), []).append(p)
    param_groups = [{"params": ps, "weight_decay": 0.0 if no_wd else cfg["weight_decay"],
                     "lr_mult": cfg["head_lr_mult"] if head else 1.0}
                    for (head, no_wd), ps in groups.items()]
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(param_groups, lr=cfg["lr"], momentum=cfg["momentum"])
    return torch.optim.AdamW(param_groups, lr=cfg["lr"], betas=(0.9, 0.999))


def lr_at(it, total, cfg):
    warm = min(1.0, (it + 1) / max(cfg["warmup_iters"], 1))
    return cfg["lr"] * warm * (1 - it / total) ** 0.9


def train_block(job, block, net, loader, optimizer, scaler, rank):
    """Train from iteration block*val_every up to the next validation."""
    cfg, DEV = job["cfg"], device()
    amp = DEV == "cuda"
    net.train()
    set_seed(job["seed"] * 1000 + block + 100000 * rank)      # different augmentation on each GPU
    start = loader.sampler.start = block * cfg["val_every"]
    end = loader.sampler.end = min(start + cfg["val_every"], cfg["max_iters"])
    total, seen, lr = 0.0, 0, 0.0
    bar = tq(loader, desc=f"Iter {end}/{cfg['max_iters']}", unit="it", leave=False, disable=rank != 0)
    for i, (x, y) in enumerate(bar, 1):
        it = start + i - 1
        lr = lr_at(it, cfg["max_iters"], cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(DEV, enabled=amp):
            loss = job["module"].loss(net(x), y, job["criterion"])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"loss became {value} on GPU {rank} at iteration {it}")
        total += value
        seen += 1
        if i % 10 == 0 or i == len(loader):
            bar.set_postfix(loss=f"{value:.3f}", avg=f"{total/seen:.3f}", lr=f"{lr:.1e}")
    bar.close()
    if dist.is_initialized():
        t = torch.tensor([total, seen], dtype=torch.float64, device=DEV)
        dist.all_reduce(t)
        total, seen = t.tolist()
    return total / seen, lr, end


def fmt(sec):
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


LABELS = {"miou26": "mIoU-26", "miou19": "mIoU-19", "miou16": "mIoU-16", "miou7": "mIoU-7", "pixacc": "pix acc"}


def header(spec):
    cols = f"{'iter':>12} | {'train':>7} | {'val':>7} | " + " | ".join(f"{LABELS[k]:>7}" for k in [*spec.score_keys, "pixacc"])
    cols += f" | {'time':>7} | {'ETA':>8} | best"
    return cols, "-" * len(cols)


def row_text(h, cfg, spec):
    it = f"{h['iter']}/{cfg['max_iters']}"
    text = f"{it:>12} | {h['train_loss']:>7.4f} | {h['val_loss']:>7.4f} | "
    text += " | ".join(f"{h[k]:>7.2f}" for k in [*spec.score_keys, "pixacc"])
    left = math.ceil((cfg["max_iters"] - h["iter"]) / cfg["val_every"])
    return text + f" | {fmt(h['seconds']):>7} | {fmt(h['seconds'] * left):>8} | {'  *' if h['is_best'] else ''}"


def save_atomic(obj, path):
    torch.save(obj, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def train_worker(rank, world, port, job):
    cfg, run_dir, DEV = job["cfg"], job["run_dir"], device()
    spec = job["spec"]
    cols, rule = header(spec)
    amp = DEV == "cuda"
    ddp, main = world > 1, rank == 0
    if amp:
        torch.cuda.set_device(rank)
    if ddp:
        # long timeout: the other GPU waits while rank 0 uploads checkpoints
        dist.init_process_group("nccl" if amp else "gloo", init_method=f"tcp://127.0.0.1:{port}",
                                rank=rank, world_size=world, timeout=timedelta(minutes=90))
    base = job["model"].to(DEV)
    if ddp and amp:
        base = nn.SyncBatchNorm.convert_sync_batchnorm(base).to(DEV)
    optimizer = build_optimizer(base, cfg, job["module"].is_head)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_block, best, hist = 0, 0.0, []
    if (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        base.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_block, best, hist = ck["block"] + 1, ck["best"], ck["history"]
    net = DDP(base, device_ids=[rank] if amp else None) if ddp else base

    train_set = IDD(job["train_df"], True, cfg)
    stream = Stream(len(train_set), cfg["batch_size"], job["seed"], rank, world)
    loader_kw = dict(num_workers=cfg["num_workers"] // world if cfg["num_workers"] else 0,
                     pin_memory=amp, worker_init_fn=seed_worker)
    train_loader = DataLoader(train_set, cfg["batch_size"] // world, sampler=stream, **loader_kw)
    val_loader = DataLoader(IDD(job["val_df"].iloc[rank::world], False, cfg), cfg["val_batch"], shuffle=False,
                            **loader_kw)
    if main:
        if hist:
            log(f"  resuming at iteration {hist[-1]['iter']}", run_dir)
        log(f"  {world} process(es) | batch {cfg['batch_size'] // world} each | validation every {cfg['val_every']} iterations\n", run_dir)
        log(f"{rule}\n{cols}\n{rule}", run_dir)
        for old in hist:
            print(row_text(old, cfg, spec), flush=True)

    last_seconds, done_now = (hist[-1]["seconds"] if hist else 0), 0
    for block in range(start_block, math.ceil(cfg["max_iters"] / cfg["val_every"])):
        out_of_time = time.time() - job["session_start"] + 1.1 * last_seconds > cfg["max_hours"] * 3600
        stop = torch.tensor(int(out_of_time or (job["stop_after"] and done_now >= job["stop_after"])), device=DEV)
        if ddp:
            dist.broadcast(stop, src=0)          # every GPU must stop at the same point
        if stop.item():
            if main:
                log(f"{rule}\n  Stopped cleanly. Run again with the same settings to resume.", run_dir)
            break
        t0 = time.time()
        train_loss, lr, it = train_block(job, block, net, train_loader, optimizer, scaler, rank)
        cm, val_loss = evaluate(base, val_loader, DEV, tq, spec.num_classes, desc=f"Validating {it}", show=main, distributed=ddp)
        last_seconds, done_now = time.time() - t0, done_now + 1
        if not main:
            continue
        s = scores(cm, spec)
        is_best = s[spec.main] >= best
        best = max(best, s[spec.main])
        h = dict(iter=it, train_loss=train_loss, val_loss=val_loss, lr=lr, seconds=last_seconds,
                 is_best=is_best, **s)
        hist.append(h)
        if is_best:
            save_atomic({"model": base.state_dict(), "iter": it, spec.main: best}, run_dir / "best.pt")
        save_atomic({"model": base.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "block": block, "best": best, "history": hist}, run_dir / "last.pt")
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
        log(row_text(h, cfg, spec), run_dir)
        if job["hf_repo"] and (block + 1) % cfg["upload_every"] == 0:
            if not storage.call("upload", job["hf_repo"], job["run"], run_dir, label="checkpoint upload"):
                log("  WARNING: checkpoint upload failed, will try again later", run_dir)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
