"""Rebuild the status table at the top of README.md from results/. No third-party packages."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- STATUS:START -->", "<!-- STATUS:END -->"
# (name shown, name in code). Models not yet in code show as "not added".
CANDIDATES = [("DeepLabV3+ MobileNetV2", "deeplabv3plus_mnv2"), ("SegFormer-B0", "segformer_b0"),
              ("PIDNet-S", "pidnet_s"), ("BiSeNet V2", "bisenetv2"), ("DDRNet-23-slim", "ddrnet23_slim"),
              ("STDC1", "stdc1"), ("LR-ASPP MobileNetV3-L", "lraspp_mnv3"),
              ("TopFormer-B", "topformer_b"), ("GCNet-S", "gcnet_s"), ("SeaFormer-S", "seaformer_s"), ("SCTNet", "sctnet"),
              ("BiSeNet V1", "bisenetv1"), ("Fast-SCNN", "fastscnn"),
              ("LETNet", "letnet"), ("PP-LiteSeg", "pp_liteseg"), ("ENet", "enet"), ("SegNeXt-T", "segnext_t"),
              ("SegFormer-B2 (reference, not lightweight)", "segformer_b2")]
COLUMNS = [("Shared 42", "idd", "shared", 42), ("Shared 43", "idd", "shared", 43), ("Shared 44", "idd", "shared", 44),
           ("Own 42", "idd", "own", 42),
           ("City 720 42", "cityscapes", "shared", 42), ("City full 42", "cityscapes-full", "shared", 42)]


def finished():
    done = set()
    for f in (ROOT / "results").glob("*/results.json"):
        r = json.loads(f.read_text())
        if r.get("complete") and not r.get("smoke_test") and r.get("iters_planned", 0) >= 40000:
            done.add((r["model"], r.get("dataset", "idd"), r.get("recipe", "own"), r["seed"]))
    return done


def table():
    done = finished()
    lines = ["## Progress", "", "| Model | In code | " + " | ".join(c[0] for c in COLUMNS) + " |",
             "|---|:---:|" + ":---:|" * len(COLUMNS)]
    total = 0
    for label, name in CANDIDATES:
        coded = (ROOT / "idd/models" / f"{name}.py").exists()
        marks = []
        for _, dataset, recipe, seed in COLUMNS:
            ok = (name, dataset, recipe, seed) in done
            total += ok
            marks.append("✅" if ok else "⬜")
        lines.append(f"| {label} | {'✅' if coded else '➕'} | " + " | ".join(marks) + " |")
    lines += ["", f"✅ finished · ⬜ to do · ➕ not added yet. Finished runs in this table: **{total}**. "
              "Updated automatically when results are added or deleted."]
    return "\n".join(lines)


def main():
    path = ROOT / "README.md"
    text = path.read_text()
    block = f"{START}\n{table()}\n{END}"
    if START in text and END in text:
        text = text[:text.index(START)] + block + text[text.index(END) + len(END):]
    else:
        title, _, rest = text.partition("\n")
        text = f"{title}\n\n{block}\n{rest}"
    path.write_text(text)


if __name__ == "__main__":
    main()
