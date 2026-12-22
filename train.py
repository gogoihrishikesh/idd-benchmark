"""Train, evaluate and publish ONE run.

    python train.py --model bisenetv2 --seed 42 --version v1 --hf-repo USER/idd-checkpoints
"""
import os
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"   # GPU checks must not start CUDA before we fork

import argparse, json, platform, socket, subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.multiprocessing as mp
import yaml
from torch.utils.data import DataLoader

from idd import models, storage
from idd.data import IDD, index_dataset, build_cache, seed_worker
from idd.engine import train_worker, device, tq, log, set_seed
from idd.labels import NAMES26, NUM_CLASSES, colorize
from idd.metrics import evaluate, scores, iou_from
from idd.models.common import deploy_params

ROOT = Path(__file__).resolve().parent
# A resumed run must have exactly the same values for these.
LOCKED = ["model", "seed", "version", "smoke", "optimizer", "lr", "weight_decay", "head_lr_mult", "momentum",
          "eval_size", "crop_size", "scale_range", "batch_size", "epochs", "warmup_iters", "pretrained",
          "n_train", "n_val"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=models.available())
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--version", default="v1")
    p.add_argument("--note", default="")
    p.add_argument("--smoke", action="store_true", help="few images, 2 epochs")
    p.add_argument("--stop-after", type=int, default=0, help="stop after N epochs (to test resume)")
    p.add_argument("--hf-repo", default=os.environ.get("HF_REPO", ""), help="user/name for checkpoints")
    p.add_argument("--no-hf", action="store_true")
    p.add_argument("--no-push", action="store_true", help="do not commit results to GitHub")
    p.add_argument("--allow-count-mismatch", action="store_true")
    p.add_argument("--common", default=str(ROOT / "configs/common.yaml"))
    p.add_argument("--session-start", type=float, default=time.time())
    for name, kind in (("lr", float), ("weight-decay", float), ("head-lr-mult", float),
                       ("optimizer", str), ("epochs", int), ("batch-size", int)):
        p.add_argument(f"--{name}", type=kind, default=None, help="override the config file")
    a = p.parse_args()
    if not a.hf_repo and not a.no_hf:
        p.error("give --hf-repo (or set HF_REPO), or pass --no-hf")
    return a


def load_config(a):
    cfg = yaml.safe_load(open(a.common))
    cfg.update(yaml.safe_load(open(models.CONFIGS / f"{a.model}.yaml")))
    if a.smoke:
        cfg.update(epochs=2, batch_size=4, val_batch=2, warmup_iters=4)
    for k in ("lr", "weight_decay", "head_lr_mult", "optimizer", "epochs", "batch_size"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    for k in ("lr", "weight_decay", "head_lr_mult", "momentum"):
        cfg[k] = float(cfg[k])
    return cfg


def code_commit():
    """Last commit that changed code or configs (result commits are ignored)."""
    r = storage.git(ROOT, "log", "-1", "--format=%H", "--", "idd", "configs", "train.py", check=False)
    return r.stdout.strip() or "unknown"


def gpu_names():       # nvidia-smi, because torch.cuda.get_device_name would start CUDA in this process
    if device() != "cuda":
        return ["cpu"]
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                   text=True).strip().splitlines()


def measure_efficiency(model, cfg, smoke):
    from torch.utils.flop_counter import FlopCounterMode
    DEV = device()
    amp_ok = DEV == "cuda"
    model.eval()
    H, W = cfg["eval_size"]
    dummy = torch.randn(1, 3, H, W, device=DEV)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            model(dummy)

    @torch.no_grad()
    def fps(amp, warm=50, iters=300):
        if smoke:
            warm, iters = 2, 5
        with torch.autocast(DEV, enabled=amp and amp_ok):
            for _ in range(warm):
                model(dummy)
            if amp_ok:
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(iters):
                model(dummy)
            if amp_ok:
                torch.cuda.synchronize()
        return iters / (time.perf_counter() - t)

    return dict(params_M=round(deploy_params(model) / 1e6, 3), GMACs=round(fc.get_total_flops() / 2 / 1e9, 2),
                input=f"{W}x{H}", fps_fp32=round(fps(False), 1), fps_amp=round(fps(True), 1),
                device=torch.cuda.get_device_name(0) if amp_ok else "cpu", torch=torch.__version__)


def check_resume(run_dir, config):
    old_path = run_dir / "config.json"
    if not old_path.exists():
        if (run_dir / "last.pt").exists():
            raise RuntimeError("last.pt exists without config.json: use a new --version")
        return
    old = json.loads(old_path.read_text())
    norm = json.loads(json.dumps(config))
    diff = {k: (old.get(k), norm.get(k)) for k in LOCKED if old.get(k) != norm.get(k)}
    if diff:
        raise RuntimeError(f"settings differ from the saved run (saved, now): {diff}\nUse a new --version.")
    if old.get("code_commit") != norm["code_commit"]:
        print("WARNING: the code changed since this run started. Both commits are recorded in config.json.")
        config["earlier_commits"] = old.get("earlier_commits", []) + [old.get("code_commit")]


def main():
    a = parse()
    cv2.setNumThreads(0)
    torch.set_num_threads(1)                         # safe forking later
    cfg = load_config(a)
    set_seed(a.seed)
    DEV = device()
    torch.backends.cudnn.benchmark = True
    world = max(torch.cuda.device_count(), 1) if DEV == "cuda" else 1
    if cfg["batch_size"] % world:
        raise ValueError("batch_size must divide evenly by the number of GPUs")

    run = f"{a.model}_seed{a.seed}_{a.version}" + ("_smoke" if a.smoke else "")
    run_dir = Path(cfg["work_dir"]) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    hf_repo = "" if a.no_hf else a.hf_repo
    if hf_repo and not storage.call("download", hf_repo, run, run_dir):
        raise RuntimeError("could not check Hugging Face for an earlier run: fix this first (token, repo, Internet)")
    names = gpu_names()
    log(f"run: {run} | device: {DEV} | GPUs: {world} {names}", run_dir)

    df = index_dataset(cfg, a.smoke, a.allow_count_mismatch)
    df = build_cache(df, cfg, a.smoke, tq)
    train_df = df[df.split == "train"].reset_index(drop=True)
    val_df = df[df.split == "val"].reset_index(drop=True)

    config = dict(cfg, model=a.model, seed=a.seed, version=a.version, smoke=a.smoke, note=a.note,
                  n_train=len(train_df), n_val=len(val_df), code_commit=code_commit(), gpus=names,
                  python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  opencv=cv2.__version__)
    check_resume(run_dir, config)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    module = models.get(a.model)
    model = module.build(NUM_CLASSES, cfg["pretrained"])      # stays on the CPU until training starts
    log(f"{a.model} | parameters: {deploy_params(model)/1e6:.2f} M | {cfg['optimizer']} lr {cfg['lr']}", run_dir)

    job = dict(cfg=cfg, seed=a.seed, run=run, run_dir=run_dir, hf_repo=hf_repo, model=model, module=module,
               train_df=train_df, val_df=val_df, session_start=a.session_start, stop_after=a.stop_after)

    def publish():
        if hf_repo and not storage.call("upload", hf_repo, run, run_dir):
            log("WARNING: upload to Hugging Face FAILED. Keep this session's output.", run_dir)
            return False
        if not a.no_push:
            storage.publish_results(ROOT, run, run_dir)
        return True

    try:
        if world > 1:
            if torch.cuda.is_initialized():
                raise RuntimeError("CUDA is already active before forking")
            with socket.socket() as sock:                  # pick a free port
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            sys.stdout.flush()
            mp.start_processes(train_worker, args=(world, port, job), nprocs=world, start_method="fork")
        else:
            train_worker(0, 1, 0, job)
    except BaseException as e:
        log(f"training failed: {type(e).__name__}: {e}", run_dir)
        publish()
        raise

    if not (run_dir / "last.pt").exists():
        log("no epoch finished; nothing to evaluate", run_dir)
        return
    history = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)["history"]
    if a.stop_after and len(history) < cfg["epochs"]:
        ok = publish()
        sys.exit(0 if ok else 1)

    # curves
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    ax[0].plot(h.epoch, h.train_loss, "r", label="train")
    ax[0].plot(h.epoch, h.val_loss, "k", label="val")
    ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    for c, col in (("miou26", "r"), ("miou16", "b"), ("miou7", "g")):
        ax[1].plot(h.epoch, h[c], col, label=c)
    ax[1].set_title("val mIoU (%)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.savefig(run_dir / "curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # final evaluation with the best checkpoint
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    model.to(DEV)
    part_cm = {}
    for part in cfg["roots"]:
        loader = DataLoader(IDD(val_df[val_df.part == part], False, cfg), cfg["val_batch"],
                            num_workers=cfg["num_workers"], worker_init_fn=seed_worker)
        part_cm[part], _ = evaluate(model, loader, DEV, tq, desc=f"Validating {part}")
    final_cm = sum(part_cm.values())
    final = {"both": scores(final_cm), **{p: scores(c) for p, c in part_cm.items()}}
    log(pd.DataFrame(final).T.round(2).to_string(), run_dir)
    per_class = pd.DataFrame({"class": NAMES26, "IoU": np.round(100 * iou_from(final_cm.astype(float)), 2)})
    per_class.to_csv(run_dir / "per_class_iou.csv", index=False)
    np.save(run_dir / "confusion_26.npy", final_cm)
    log(per_class.to_string(index=False), run_dir)

    efficiency = measure_efficiency(model, cfg, a.smoke)
    log(pd.Series(efficiency).to_string(), run_dir)

    # qualitative: the same images for every model
    picks = val_df.sample(min(4, len(val_df)), random_state=1)
    ds = IDD(picks, False, cfg)
    fig, ax = plt.subplots(len(ds), 3, figsize=(15, 3 * len(ds)), squeeze=False)
    model.eval()
    for i in range(len(ds)):
        x, y = ds[i]
        with torch.no_grad():
            pred = model(x[None].to(DEV)).argmax(1)[0].cpu().numpy()
        img = cv2.cvtColor(cv2.imread(ds.imgs[i]), cv2.COLOR_BGR2RGB)
        for axis, v, t in zip(ax[i], [img, colorize(y.numpy()), colorize(pred)], ["image", "ground truth", "prediction"]):
            axis.imshow(v); axis.set_title(t); axis.axis("off")
    plt.tight_layout()
    plt.savefig(run_dir / "predictions.png", dpi=120, bbox_inches="tight")
    plt.close()

    results = dict(model=a.model, seed=a.seed, version=a.version, smoke_test=a.smoke, note=a.note,
                   complete=len(history) >= cfg["epochs"], epochs_done=len(history), epochs_planned=cfg["epochs"],
                   best_epoch=best["epoch"] + 1, n_train=len(train_df), n_val=len(val_df),
                   optimizer=cfg["optimizer"], lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                   train_gpus=world, code_commit=config["code_commit"], val_scores=final, efficiency=efficiency)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    ok = publish()
    print("saved to", run_dir, ":", sorted(p.name for p in run_dir.iterdir()))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
