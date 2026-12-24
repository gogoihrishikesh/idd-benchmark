# IDD-20K segmentation benchmark (26 classes)

<!-- STATUS:START -->
## Progress

| Model | In code | Shared 42 | Shared 43 | Shared 44 | Own 42 | City 720 42 | City full 42 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| DeepLabV3+ MobileNetV2 | ✅ | ✅ | ✅ | ✅ | ✅ | ⬜ | ✅ |
| SegFormer-B0 | ✅ | ✅ | ✅ | ✅ | ✅ | ⬜ | ⬜ |
| PIDNet-S | ✅ | ✅ | ✅ | ✅ | ✅ | ⬜ | ⬜ |
| BiSeNet V2 | ✅ | ✅ | ⬜ | ⬜ | ✅ | ⬜ | ⬜ |
| DDRNet-23-slim | ✅ | ✅ | ✅ | ✅ | ✅ | ⬜ | ⬜ |
| STDC1 | ✅ | ✅ | ✅ | ✅ | ⬜ | ⬜ | ⬜ |
| LR-ASPP MobileNetV3-L | ✅ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| TopFormer-B | ✅ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| GCNet-S | ✅ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| SeaFormer-S | ✅ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| SCTNet | ➕ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| BiSeNet V1 | ➕ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| Fast-SCNN | ✅ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| LETNet | ➕ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| PP-LiteSeg | ➕ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| ENet | ➕ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| SegNeXt-T | ✅ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| SegFormer-B2 (reference, not lightweight) | ✅ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |

✅ finished · ⬜ to do · ➕ not added yet. Finished runs in this table: **22**. Updated automatically when results are added or deleted.
<!-- STATUS:END -->

One training pipeline, one file and one recipe per model.

## Experiment plan
| Track | Command | Seeds |
|---|---|---|
| Main: shared recipe on IDD-20K (26 classes) | `--recipe shared --dataset idd` | 42 (43, 44 as needed) |
| Check: each model's own recipe | `--recipe own --dataset idd` | 42 |
| Control: Cityscapes at 720x1440, shared recipe | `--recipe shared --dataset cityscapes` | 42 |
| Same at the original 1024x2048 | `--recipe shared --dataset cityscapes-full` | 42 |
| Optional: direct 16 / 7 class training | `--dataset idd16` or `idd7` | 42 |

Run names are `<model>_<dataset>_<recipe>_seed<seed>_<version>`. The first SegFormer-B0 run
(`segformer_b0_seed42_v1`) predates this and counts as **own** recipe.

## Layout
| Path | What |
|---|---|
| `train.py` | train, evaluate and publish one run |
| `compare.py` | tables, chart, side-by-side predictions, same-GPU FPS |
| `configs/common.yaml` | settings shared by all models (data paths, crop, iterations) |
| `configs/shared.yaml` | the shared recipe (learning rate 0.0003) |
| `configs/<model>.yaml` | each model's own recipe |
| `configs/cityscapes.yaml` | Cityscapes paths and sizes |
| `tools/update_readme.py` | rebuilds the progress table (run by GitHub Actions) |
| `idd/models/<model>.py` | network, loss, head parameters |
| `notebooks/run_idd.ipynb` | the Kaggle notebook |
| `results/<run>/` | small result files (checkpoints go to Hugging Face) |

## Set up once
1. Kaggle Secrets: `GH_TOKEN` (fine-grained, Contents read and write on this repo), `HF_TOKEN` (write).
2. Import `notebooks/run_idd.ipynb` into Kaggle and check `HF_REPO`.
3. Attach the IDD dataset. Check the two paths in `configs/common.yaml`.
4. Optional: attach the DDRNet and PIDNet ImageNet weights as a dataset (otherwise downloaded from Google Drive).

## Each run
Set model, seed, version. GPU T4 x2, Internet on. Smoke test, then `SMOKE_TEST = False` and Save & Run All.
To resume, run again with the same settings.
`SEED = "42,43"` runs the seeds one after another in one session; a finished seed is skipped on the next run.

## Saved mask cache (optional)
Run `notebooks/make_cache.ipynb` once. Attach the private dataset it creates to the run notebook (keep the IDD dataset attached).
Training detects it and skips the cache step. Rebuild it if the label table or `eval_size` changes.

## Rules
- Changed a recipe or code: new version. A run refuses to resume with different settings.
- Never run the same model, seed and version in two places at once.
- Changing `configs/common.yaml` or `idd/data.py` / `metrics.py` affects all models.

## Test resume (before long runs)
Smoke run with `EXTRA = "--stop-after 1"`, then again with `EXTRA = ""`. It should say `resuming at iteration 4`.

## Add a model
Create `idd/models/<name>.py` (`build`, `loss`, `is_head`) and `configs/<name>.yaml`. It then appears in `--model`.
If the model has training-only heads with other names, update `deploy_params` in `idd/models/common.py`.

## Report notes
- SegNeXt-T and Fast-SCNN use MMSegmentation's code (pinned commit); their "own" recipes are MMSegmentation's optimiser settings, not the authors'. SegNeXt-T's comes from its ADE20K config.
- Fast-SCNN is trained from scratch.
- SegFormer-B2 is a heavier reference model. Do not rank it with the lightweight models.
- GCNet-S is trained from scratch (no ImageNet weights). Parameters, GMACs and FPS are for its re-parameterised form.
- TopFormer-B needs `topformer-B-224-75.3.pth` (authors' Google Drive folder). The LR-ASPP "own" recipe uses MMSegmentation's optimiser settings, not the authors'.
- The best epoch is chosen on val and scores are reported on val.
- Crop, augmentation and schedule are shared by both recipes; "own" changes optimiser, learning rate, weight decay,
  head learning rate and loss (CE or OHEM).
- DeepLabV3+ is the standard version. DDRNet's OHEM values should be checked against its paper.
- Every run trains for 40,000 iterations at batch size 12 and validates every 1,000. The earlier 40-epoch runs
  are not comparable and are not counted in the progress table.
- BiSeNet V2 pads inputs to a multiple of 32, so its GMACs are for 736x1280.
