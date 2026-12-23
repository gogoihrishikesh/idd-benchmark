# IDD-20K segmentation benchmark (26 classes)

One training pipeline, one file and one recipe per model.

## Layout
| Path | What |
|---|---|
| `train.py` | train, evaluate and publish one run |
| `compare.py` | tables, chart, side-by-side predictions, same-GPU FPS |
| `configs/common.yaml` | settings shared by all models (data paths, crop, epochs) |
| `configs/<model>.yaml` | each model's recipe |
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

## Saved mask cache (optional)
Run `notebooks/make_cache.ipynb` once. Attach the private dataset it creates to the run notebook (keep the IDD dataset attached).
Training detects it and skips the cache step. Rebuild it if the label table or `eval_size` changes.

## Rules
- Changed a recipe or code: new version. A run refuses to resume with different settings.
- Never run the same model, seed and version in two places at once.
- Changing `configs/common.yaml` or `idd/data.py` / `metrics.py` affects all models.

## Test resume (before long runs)
Smoke run with `EXTRA = "--stop-after 1"`, then again with `EXTRA = ""`. It should say `resuming at epoch 2`.

## Add a model
Create `idd/models/<name>.py` (`build`, `loss`, `is_head`) and `configs/<name>.yaml`. It then appears in `--model`.
If the model has training-only heads with other names, update `deploy_params` in `idd/models/common.py`.

## Report notes
- The best epoch is chosen on val and scores are reported on val.
- DeepLabV3+ is the standard version. PIDNet and BiSeNet V2 use plain cross-entropy, not OHEM.
- BiSeNet V2 pads inputs to a multiple of 32, so its GMACs are for 736x1280.
