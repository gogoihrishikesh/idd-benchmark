"""Tables and charts from results/*/ ; optional side-by-side predictions and same-GPU FPS.

    python compare.py                                    # tables only, no GPU needed
    python compare.py --visual --fps --hf-repo USER/idd-checkpoints
"""
import argparse, json, os
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SCORES = ["miou26", "miou19", "miou16", "miou7", "pixacc"]


def load(results_dir, include_smoke):
    runs = {}
    for f in sorted(Path(results_dir).glob("*/results.json")):
        r = json.loads(f.read_text())
        if r["smoke_test"] and not include_smoke:
            continue
        r.setdefault("dataset", "idd")          # runs made before these fields existed
        r.setdefault("recipe", "own")
        r["_dir"] = f.parent
        runs[f.parent.name] = r
    return runs


def tables(runs):
    main, eff, parts, per_class = [], [], [], {}
    for name, r in runs.items():
        base = dict(run=name, model=r["model"], recipe=r["recipe"], version=r["version"], seed=r["seed"])
        status = dict(best_iter=r.get("best_iter"), iters=f"{r.get('iters_done')}/{r.get('iters_planned')}",
                      complete=r["complete"])
        main.append({**base, **{k: r["val_scores"]["both"][k] for k in SCORES if k in r["val_scores"]["both"]}, **status})
        eff.append({**base, **r["efficiency"]})
        for part, s in r["val_scores"].items():
            if part != "both":
                parts.append({**base, "part": part, **s})
        pc = pd.read_csv(r["_dir"] / "per_class_iou.csv")
        per_class[name] = pc.set_index("class")["IoU"]
    main = pd.DataFrame(main)
    metrics = [k for k in SCORES if k in main]
    main = main.sort_values(["recipe", metrics[0]], ascending=[True, False])
    done = main[main.complete]
    seeds = pd.DataFrame()
    if len(done):
        g = done.groupby(["recipe", "model", "version"])
        seeds = g[metrics].agg(["mean", "std"])
        seeds.columns = [f"{a}_{b}" for a, b in seeds.columns]
        seeds.insert(0, "n_seeds", g.size())
        seeds = seeds.reset_index().sort_values(["recipe", f"{metrics[0]}_mean"], ascending=[True, False])
    return dict(main=main, efficiency=pd.DataFrame(eff), parts=pd.DataFrame(parts), seeds=seeds,
                per_class=pd.DataFrame(per_class).reset_index())


def chart(t, out):
    metric = next(k for k in SCORES if k in t["main"])
    d = t["main"].merge(t["efficiency"][["run", "fps_amp"]], on="run")
    fig, ax = plt.subplots(figsize=(9, 6))
    for recipe, g in d.groupby("recipe"):
        ax.scatter(g.fps_amp, g[metric], label=f"{recipe} recipe")
    for _, r in d.iterrows():
        ax.annotate(f"{r.model} s{r.seed}", (r.fps_amp, r[metric]), fontsize=8)
    ax.set_xlabel("FPS (AMP)"); ax.set_ylabel(f"{metric} (%)"); ax.set_title("Accuracy vs speed"); ax.legend()
    plt.savefig(out / "miou_vs_fps.png", dpi=150, bbox_inches="tight")
    plt.close()


def with_models(runs, a, out):
    """Rebuild each model from its best.pt for predictions and/or FPS on this GPU."""
    import cv2, torch, yaml
    from idd import datasets, models, storage
    from idd.data import IDD, index_dataset, build_cache
    from idd.engine import tq, device
    from train import measure_efficiency

    cfg = yaml.safe_load(open(a.common))
    if a.dataset.startswith("cityscapes"):
        cfg.update(yaml.safe_load(open(Path(a.common).parent / "cityscapes.yaml")))
        cfg["eval_size"] = cfg.pop("sizes")[a.dataset]
    cfg["dataset"] = a.dataset
    spec = datasets.get(a.dataset)
    DEV = device()
    ds = imgs = None
    if a.visual:
        df = index_dataset(cfg, False, a.allow_count_mismatch)
        val = df[df.split == "val"]
        picks = val.sample(min(a.images, len(val)), random_state=1)
        ds = IDD(build_cache(picks, cfg, False, tq), False, cfg)
    preds, fps = {}, []
    for name, r in runs.items():
        run_dir = Path(cfg["work_dir"]) / "compare_ckpts" / name
        if not storage.call("download", a.hf_repo, name, run_dir) or not (run_dir / "best.pt").exists():
            print(f"skipping {name}: no best.pt")
            continue
        model = models.get(r["model"]).build(spec.num_classes, False)
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["model"])
        model.to(DEV).eval()
        if a.fps:
            fps.append({"run": name, **measure_efficiency(model, cfg, a.quick)})
        if ds is not None:
            with torch.no_grad():
                preds[name] = [model(ds[i][0][None].to(DEV)).argmax(1)[0].cpu().numpy() for i in range(len(ds))]
        del model
    if fps:
        pd.DataFrame(fps).to_csv(out / "fps_same_gpu.csv", index=False)
        print(pd.DataFrame(fps).to_string(index=False))
    if preds:
        cols = ["image", "ground truth", *preds]
        fig, ax = plt.subplots(len(ds), len(cols), figsize=(4 * len(cols), 2.4 * len(ds)), squeeze=False)
        for i in range(len(ds)):
            img = cv2.cvtColor(cv2.imread(ds.imgs[i]), cv2.COLOR_BGR2RGB)
            tiles = [img, spec.colorize(ds[i][1].numpy()), *[spec.colorize(preds[n][i]) for n in preds]]
            for axis, tile, title in zip(ax[i], tiles, cols):
                axis.imshow(tile); axis.axis("off")
                if i == 0:
                    axis.set_title(title, fontsize=9)
        plt.tight_layout()
        plt.savefig(out / "side_by_side.png", dpi=110, bbox_inches="tight")
        plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--out", default=str(ROOT / "comparison"))
    p.add_argument("--models", nargs="*", help="only these models")
    p.add_argument("--include-smoke", action="store_true")
    p.add_argument("--visual", action="store_true")
    p.add_argument("--fps", action="store_true")
    p.add_argument("--dataset", default="idd", help="dataset used by --visual and --fps")
    p.add_argument("--images", type=int, default=4)
    p.add_argument("--quick", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--hf-repo", default=os.environ.get("HF_REPO", ""))
    p.add_argument("--common", default=str(ROOT / "configs/common.yaml"))
    p.add_argument("--allow-count-mismatch", action="store_true")
    p.add_argument("--push", action="store_true", help="commit the tables to GitHub")
    a = p.parse_args()

    runs = load(a.results, a.include_smoke)
    if a.models:
        runs = {k: v for k, v in runs.items() if v["model"] in a.models}
    if not runs:
        print("no finished results yet")
        return
    for dataset in sorted({r["dataset"] for r in runs.values()}):
        group = {k: v for k, v in runs.items() if v["dataset"] == dataset}
        out = Path(a.out) / dataset
        out.mkdir(parents=True, exist_ok=True)
        t = tables(group)
        print(f"\n\n{'#' * 78}\n#  DATASET: {dataset}   ({len(group)} runs)\n{'#' * 78}")
        for name, df in t.items():
            if len(df):
                df.to_csv(out / f"{name}.csv", index=False)
                print(f"\n--- {name} {'-' * (72 - len(name))}\n{df.round(2).to_string(index=False)}")
        chart(t, out)
        if dataset == a.dataset and (a.visual or a.fps):
            if not a.hf_repo:
                p.error("--visual and --fps need --hf-repo")
            with_models(group, a, out)
    if a.push:
        from idd import storage
        storage.push_github(ROOT, ["comparison"], "comparison tables")


if __name__ == "__main__":
    main()
