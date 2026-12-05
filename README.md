# ensemble diversity in skin-lesion classifiers

code for *diversity, calibration and explanations in skin-lesion classifier ensembles* (manuscript under review). archived on zenodo: [10.5281/zenodo.24861796](https://doi.org/10.5281/zenodo.24861796).

when an ensemble averages its members' log-probabilities, its log loss is exactly the members' mean log loss minus a diversity term. we trained fine-tuned networks and classifiers on frozen encoders on isic 2019 (25,331 images, 8 classes) with lesion-grouped folds, tested them on four external datasets, and found:

- about half of the measured diversity is shared overconfidence. one temperature per member removed 42% to 56% of it, so ensembles should be compared after recalibration.
- after recalibration, diversity grows from seeds to architectures to frozen encoders, and it tracks the gain over the average member, not over the best one.
- no learned weighting, selection or stacking significantly improved balanced accuracy over an equal-weight average with one class offset.
- image-level splits inflate balanced accuracy by about 15 points compared with lesion-grouped splits.
- members' explanation maps overlap no less when the members disagree.

## setup

needs python 3.12, [uv](https://docs.astral.sh/uv/) and one cuda gpu. we used an nvidia rtx 3090 (24 gb).

```
uv sync --group dev
```

## data

download each dataset and place it under `data/` as below. only the files the code reads are listed.

```
data/
  isic2019/kaggle_andrewmvd_isic2019.zip          isic 2019 training images (kaggle mirror, checked against the official crc32 list)
  isic2019/ISIC_2019_Training_GroundTruth.csv
  isic2019/ISIC_2019_Training_Metadata.csv
  isic2018/test_images/*.jpg                      isic 2018 task 3 test images
  isic2018/ISIC2018_Task1_Training_GroundTruth.zip     lesion masks
  isic2018/ISIC2018_Task2_Training_GroundTruth_v3.zip  dermoscopic-structure masks
  ham10000/ISIC2018_Task3_Test_GroundTruth.tab    isic 2018 test labels (harvard dataverse)
  ham10000/masks/**/*_segmentation.png            ham10000 lesion masks
  derm7pt/release_v0/{images,meta/meta.csv}
  ph2/PH2Dataset/{PH2_dataset.txt,PH2_Dataset/}
  pad_ufes_20/{metadata.csv,imgs_part_*/}
```

sources: [isic archive](https://challenge.isic-archive.com/data/), [ham10000](https://doi.org/10.7910/DVN/DBW86T), [derm7pt](https://derm.cs.sfu.ca/), [ph2](https://doi.org/10.1109/EMBC.2013.6610779), [pad-ufes-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1). each has its own licence and terms of use.

`reference/` holds two small files:

- `folds.csv`: every isic 2019 image with its diagnosis, near-duplicate group and fold for the lesion-grouped, lesion-id and image-level splits. the groups stage uses this split when it exists, so results match ours.
- `isic2019_crc32.json`: crc32 of every official isic 2019 training image, used to check the downloaded zip.

## run

every setting is in `config.toml`. stages run in order. each unit of work (one model, one fold, one pool) writes a `manifest.json` and is skipped when it already exists with the same settings, so a stopped run resumes where it left off.

```
uv run ensdiv all --smoke        # two folds, a few steps each, into outputs_smoke/; checks the whole pipeline
uv run ensdiv all                # full run into outputs/
uv run ensdiv train --folds 0    # one stage, one fold
uv run ensdiv status             # progress, free memory and the latest log line
```

| stage | what it does |
|---|---|
| verify, cache | check isic 2019 against the crc list, resize every dataset into memory-mapped arrays |
| groups | find near-duplicates (perceptual hash and embedding similarity), assign folds, measure overlap with external sets |
| masks | lesion and dermoscopic-structure masks for explanation checks |
| features, heads | frozen-encoder features and the classifiers trained on them |
| train | fine-tune the networks |
| evaluate, diversity, ensemble | member metrics, the loss decomposition and combiner comparisons for each pool |
| explain, controls, sanity | grad-cam and integrated gradients, faithfulness and localisation, weight randomisation |
| stats, analysis | paired bootstrap tests and the paper's comparisons |
| recalibration, clinical, weak_classes | recalibration and averaging choices, clinical operating points, checks on the rarest classes |
| tta | test-time augmentation |
| figures, tables | write `paper/figures/` and `paper/tables/` (`outputs_smoke/` on a smoke run) |

gpu stages wait until free ram and free gpu memory meet `[guard]` in `config.toml`. seeds are fixed, but cudnn autotuning is on, so retrained networks can differ slightly from ours.

## outputs

each unit writes to `outputs/<stage>/<name>/fold<k>/`:

- `logits.npz` (members): logits for the held-out fold, the inner calibration split and every external set
- `pred.npz` (ensembles): log-probabilities for the held-out fold and every external set
- `log.jsonl`: training or fitting log
- `manifest.json`: settings key, git commit, package versions, gpu, run time and peak memory

summary tables are csv files under `outputs/evaluate`, `outputs/diversity`, `outputs/ensemble`, `outputs/stats` and `outputs/analysis`.

### our outputs

the [v1.0 release](https://github.com/CNRAMAKRISHNA/ensemble-diversity-dermoscopy/releases/tag/v1.0) has `outputs.tar.zst` (831 mb): every per-image prediction, summary table and manifest from our run, with no images or model weights. unpack it in the repo root and rebuild the paper's figures and tables in about a minute, without data or a gpu:

```
zstd -d outputs.tar.zst -c | tar -x
uv run ensdiv figures tables
```

## code

```
src/ensdiv/
  config.py store.py queue.py cli.py status.py                 settings, storage and manifests, stage runner
  sources.py verify.py cache.py groups.py masks.py features.py  data loading, grouped splits, masks, frozen features
  members.py augment.py heads.py train.py                      model definitions, augmentation, heads, fine-tuning
  pool.py calibrate.py diversity.py ensemble.py evaluate.py stats.py   pools, recalibration, decomposition, combiners, metrics, tests
  attribution.py explain.py controls.py sanity.py examples.py  explanation methods and their checks
  tta.py recalibration.py clinical.py weak_classes.py analysis.py   follow-up analyses
  figures.py tables.py style.py                                paper figures and tables
tests/                                                         checks of the decomposition and each stage on synthetic data
```

```
uv run pytest -q
uv run ruff check src tests
```

## citation

until the paper is published, cite the code with the zenodo record ([`CITATION.cff`](CITATION.cff) has the details):

> Ramakrishna C N, Deepa S, Vinay M, Kokilavani T. ensemble-diversity-dermoscopy (version 1.0). Zenodo, 2026. https://doi.org/10.5281/zenodo.24861796

## licence

mit, see `LICENSE`. the datasets are not covered by this licence.
