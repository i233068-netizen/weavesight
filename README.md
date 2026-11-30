# WeaveSight

Annotation-free fabric defect localisation. Three anomaly-detection families are compared, all trained on defect-free images only: Dinomaly (Transformer reconstruction), a convolutional autoencoder (CAE, course-based baseline) and PatchCore (feature-based benchmark). Course project, Generative AI, FAST-NUCES, Fall 2026.

Data: MVTec AD texture classes (carpet, grid, leather, tile, wood) and AITEX real fabric (7 fabrics). Output: heatmap, mask and PASS/FAIL verdict in a Streamlit demo.

## Repository layout

- `splits/` image-level splits made before any patch extraction (`mvtec_seed42.csv`, `aitex_seed42.csv`)
- `src/` training, evaluation, calibration and analysis scripts
- `app/` Streamlit interface (`app.py`), `predict.py` (Dinomaly, PatchCore), `predict_cae.py` (CAE), thresholds (`thresholds.json`, `thresholds_cae.json`)
- `results/` result files, failure figures and the merged table `manahil_merged_table.csv`
- `checkpoints/cae/` the 12 CAE checkpoints with `SHA256SUMS.txt`

Result file prefixes: `ayesha_*` (Dinomaly, PatchCore) and `manahil_*` (CAE).

## Environment

Python 3.13, torch 2.15.0+cu132, `anomalib==2.7.1` (pinned in `requirements.txt`). Do not use a different anomalib version: the AUPRO metric and some results can change. anomalib's automatic MVTec download is broken (issue #3892), so download MVTec manually. MVTec AD is non-commercial (CC BY-NC-SA 4.0).

Scripts use lab-PC paths: `~/datasets/MVTec_split/<class>/{train_good,val_good,test_good,test_defect,test_mask}` and `~/datasets/AITEX_tiles/fabric_XX/...` (symlinked as `MVTec_split/aitex_XX`). AITEX strips (4096x256) were split first and then tiled to 256x256.

## Evaluation rules (all three models)

- Train on `train_good` only. `val_good` is used only to set thresholds.
- Raw scores only. anomalib's own rescaling and its F1 numbers are not used.
- Image threshold: 99th percentile (P99) of raw `val_good` image scores (main result). Sensitivity rules, labelled as such: validation maximum, and mean + 3 standard deviations.
- Metrics: image AUROC, pixel AUROC, AUPRO (fpr limit 0.3), and the share of normal test images flagged and defective images caught at P99.
- Masks get the same resize as the images (nearest-neighbour).
- Single seed (42), one run per class. Small test sets and tiles from one strip are correlated, so treat the numbers as rough.

## CAE baseline (Manahil)

Fixed before any test result was seen, identical for all 12 categories:

- Input resized to 256x256, random 128x128 training patches
- Encoder with five stride-2 convolutions, dense latent of 100, mirrored decoder
- Loss L1 + (1 - SSIM), Adam, learning rate 2e-4, batch 64, **20,000 steps**, seed 42
- Inference: 128x128 window at stride 32, overlapping reconstructions averaged, per-pixel L1 residual, Gaussian smoothing (sigma 4)
- Image score: **maximum of the map**. Dinomaly uses the mean of the top 1% of its map, so image scores are not directly comparable.

Two things to know:

- A first run used 5,000 steps. The training loss was still falling, so the step count was raised to 20,000 before any test result was seen. The 5,000-step checkpoint was never evaluated.
- The first AITEX batch stopped during fabric 03 for an unknown reason. Fabric 03 was retrained from scratch for the full 20,000 steps.

Run from `src/`:

```
python train_cae.py --category carpet --steps 20000
python eval_cae.py --category carpet
python failure_cases_cae.py --category carpet
```

The default for `--steps` is 20000. For AITEX use `--category aitex_03` and so on. `eval_cae.py` writes `results/manahil_{rawthreshold,pixel,tilescores}_cae_<category>.json`.

### Ablation: L1 only (5 MVTec classes)

To check whether the SSIM term helps, the CAE was retrained with an L1-only loss. Every other setting is unchanged: 20,000 steps, batch 64, learning rate 2e-4, seed 42, the same map, the same score rule and the same thresholds. Scripts: `src/train_cae_l1only.py` and `src/eval_cae_l1only.py`. Results: `results/manahil_*_cae_l1only_<class>.json`. The L1-only checkpoints stay on the lab PC (`~/results/cae_l1only_*`) and are not in this repo.

Image AUROC, main (L1 + SSIM) / L1 only, single seed: carpet 0.663 / 0.577, grid 0.993 / 0.988, leather 0.851 / 0.898, tile 0.739 / 0.658, wood 0.818 / 0.911. Pixel AUROC: carpet 0.870 / 0.830, grid 0.986 / 0.990, leather 0.989 / 0.983, tile 0.627 / 0.375, wood 0.878 / 0.852. The result is mixed: SSIM helps on carpet and tile and does not help on wood and leather image AUROC. The loss does not explain the gap to Dinomaly and PatchCore. The main CAE results are not replaced by this ablation.
## Checkpoints

`checkpoints/cae/cae_<category>.ckpt` are the files `cae_<category>.pt` renamed, and `SHA256SUMS.txt` holds their checksums (`sha256sum -c SHA256SUMS.txt`). `app/predict_cae.py` loads `~/results/cae_<category>/cae_<category>.pt`, so copy a checkpoint there under that name to use it elsewhere.

## Interface

```
streamlit run app/app.py
```

`predict(image, model, category)` returns a dict with `heatmap`, `mask`, `score`, `threshold`, `pixel_threshold` and `verdict`. The image threshold is P99 of raw `val_good` scores and the pixel threshold is the 99.9th percentile of all raw `val_good` pixel values.

## Results and limits

All numbers are in `results/manahil_merged_table.csv` (12 categories x 3 models). Dinomaly was trained for 1,000 steps (the paper uses about 5,000), batch size 8. The CAE is clearly behind on MVTec and close to the other models on only a few AITEX fabrics.

- AITEX fabric 05 has one defect tile, so its numbers are not meaningful.
- Fabrics 00 and 06 have only 9 and 7 defect tiles.
- Failure-case figures show worst cases (highest-scoring false alarms, lowest-scoring misses), not typical behaviour.
- Leather (CAE), post-hoc diagnosis only (`src/diagnose_leather_cae.py`, `results/manahil_leather_diagnosis_cae.txt`): the map maximum fell in the 32 px border band for all 24 validation and all 32 normal test images, and normal test images scored about 50% higher than validation images, which fits the 87.5% false alarms at P99. The cause is unverified, and the score rule and thresholds were not changed. Other classes were not checked.
- AITEX breakdowns (strip type, tile position, defect size) are post-hoc and single seed. Their causes are unproven.
- Latency (carpet, full predict() path, median of 50 timed calls after 5 warm-up calls, idle RTX 4000 Ada, one run each): CAE 5.0 ms, PatchCore 18.7 ms, Dinomaly 34.1 ms. The CAE works on 256x256 inputs while the other two use their own preprocessing, so the work per call is not identical. Earlier runs on a shared GPU gave the same order (CAE, PatchCore, Dinomaly).
- PatchCore's image score (anomalib 2.7.1 defaults, num_neighbors=9) is the highest patch score times a neighbourhood weight; the CAE uses the maximum of its map and Dinomaly the mean of the top 1%, so image-level scores are not directly comparable.
- Unverified: whether defective AITEX strips were captured differently from defect-free ones, which could inflate AITEX image AUROC.
