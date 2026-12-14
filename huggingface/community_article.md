# LUCID: Fast Dataset Filtering for SISR Without Segmentation

> **WORK IN PROGRESS — UNFINISHED DRAFT.**
> This article is still being written; sections will change and grow. Do not cite or share yet — the finished version will be published as a proper community article.

[Community Article](/blog/community)

> **TL;DR — why LUCID exists.** Two problems, one tool. (1) IQA metrics are trained on human preference: they reward oversharpening and miss technical damage, so *"looks good"* ≠ *"trains well"* — and stacking ten of them made filtering correct but uselessly slow. (2) The standard SISR corpora are academic-only, so weights trained on them carry license uncertainty. LUCID fixes both: fast technical-cleanliness gates at dataset scale, and a 512px dataset family built exclusively from CC0/CDLA-Permissive-2.0 sources — the pretraining data behind my permissive [NERVE](https://huggingface.co/Phips/NERVE), [PULSE](https://huggingface.co/Phips/PULSE) and [HEART](https://huggingface.co/Phips/HEART) models.

## Intro

It started with the [Real-ESRGAN training docs](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/Training.md) — crop to sub-images for faster I/O, generate multiscale — and a [YouTube walkthrough](https://www.youtube.com/watch?v=TBiVIzQkptI) of my manual dataset preparation ("Helaman's Process v1": score, filter, multiscale, crop, re-score, visually check, rename, meta_info.txt). In August 2023 I turned that into [FaceUp](https://github.com/Phhofm/models/releases/tag/faceup_dataset) — a [HyperIQA](https://openaccess.thecvf.com/content_CVPR_2020/papers/Su_Blindly_Assess_Image_Quality_in_the_Wild_Guided_by_a_CVPR_2020_paper.pdf)-curated version of FFHQ for my [FaceUp model series](https://github.com/Phhofm/models/releases/tag/4xFaceUpDAT_Series). I first released it on the 2nd of September 2023 on the Enhance Everything Discord server, and later here on HuggingFace. One thing to note for later: FaceUp is built from FFHQ, which carries a non-commercial license — that seed grows into a proper problem further down this post.

On the hardware side, most of the early work ran on a GTX 1660 Super with its 6 GB of VRAM; on the 9th of September 2023 I bought an RTX 3060 (12 GB) for 286 Fr. at Digitec, and I have been training everything on that one since.

Then I read [Rethinking Image Super-Resolution from Training Data Perspectives](https://arxiv.org/pdf/2409.00768v1): the paper shows that heavy JPEG compression in the training data erodes SISR training, and that segmentation-based filtering helps. I rebuilt that idea **without segmentation** — blockiness plus [IC9600](https://github.com/tinglyfeng/IC9600) complexity as a much faster stand-in — and tested it as the [BHI filtering method](https://huggingface.co/blog/Phips/bhi-filtering) across DF2K, ImageNet and LSDIR (published November 2024). With a catch I only noticed afterwards: **oversharpening artifacts had survived BHI filtering**, and even made it into the [BHI100 validation set](https://github.com/Phhofm/bhi100-sisr-iqa-metrics). Opinion metrics *reward* sharpness, so sharpening halos sail through.

I went to the other extreme: [PSISRD_val125](https://huggingface.co/datasets/Phips/PSISRD_val125) — ten IQA metrics per image (BRISQUE, HyperIQA, MANIQA, CLIPIQA+, TOPIQ_NR, MUSIQ, TReS, ARNIQA, blockiness, complexity), very strict, per-image scores published, plus a [13,761-image training set](https://huggingface.co/datasets/Phips/PSISRD) filtered the same way. Correct results — but it meant nights of my home PC scoring images, hopeless at million-image scale. LUCID is the synthesis: **fast technical signal gates first, slow IQA only for the survivors — and built for permissive licensing** (more on that below).

## The Problem with IQA Metrics

IQA (Image Quality Assessment) metrics like NIQE, HyperIQA, and BRISQUE are trained on human perception data. They prioritize:

- Sharp edges
- High contrast regions
- Visually pleasing textures

But SISR networks learn differently:

- They optimize pixel-level losses (L1, MSE)
- Respond to technical degradation artifacts
- Don't "see" images like humans do

**Important finding**: oversharpening artifacts had survived my BHI-filtered datasets — and even the BHI100 validation set. IQA metrics often *reward* slight oversharpening since it makes images appear sharper — exactly what humans prefer. But these halos introduce false high-frequency content that confuses SR training.

This mismatch led to inconsistent results in my early experiments. It matches what I saw when hunting for release checkpoints: in August 2024 I ran **68 IQA metrics** over the same validation images and every metric voted for a different best checkpoint ([IQA-PyTorch #182](https://github.com/chaofengc/IQA-PyTorch/issues/182)) — and in January 2025 I asked for a minimal metric selection for SISR evaluation, which turned into a long discussion with the pyiqa author and @abcnorio: correlation analyses showing several metrics agreeing with each other >0.9 while still not tracking SR quality itself, the [BHI100 benchmark table](https://phhofm.github.io/bhi100-sisr-iqa-metrics/), and my attempt to merge `ahiq + (1−dists) + topiq_fr` into one robust score with a linear penalty for single-metric failures ([IQA-PyTorch #247](https://github.com/chaofengc/IQA-PyTorch/issues/247)). Stacking more opinion metrics never fixed the root problem — they measure human preference, not SR-learnability.

## Building a Fair Validation Set — BHI100

While comparing IQA metrics I also hit two annoyances with the *official* SISR validation sets. First, academic papers almost always only report PSNR and SSIM (sometimes LPIPS or DISTS) — and even there it matters whether that is `psnr` or `psnr-y`, which is usually not stated clearly. Second, the official sets have odd image dimensions: Urban100's img_004 is 1024×681 px, which is not evenly divisible by 2, 3 or 4 — so a bicubic-downscaled LR differs depending on whether it was produced with MATLAB's `imresize` or with Pillow. My attempts at reproducing reported paper numbers kept failing because of exactly this kind of thing.

So I built my own validation set: [BHI100](https://huggingface.co/datasets/Phips/BHI100). I merged the validation HRs of Set5, Set14, BSD100, Urban100, Manga109, DIV2K and LSDIR, chose 480×480 px (evenly divisible by 2, 3 and 4), produced the HRs with Lanczos downsampling plus center-cropping, and then applied my own BHI filtering to the candidates — blockiness < 2 removed 106 images, HyperIQA ≥ 0.7 removed another 156, and IC9600 cut it down to exactly 100 images above 0.6. The bicubic x2/x3/x4 LR sets are included in the repo, so everybody can test on the exact same inputs.

![DISTS metric scores of some released SISR paper pretrains on BHI100](https://raw.githubusercontent.com/Phhofm/bhi100-sisr-iqa-metrics/main/charts/dists.png)
*DISTS scores of official released SISR paper pretrains, all run locally by me on the same BHI100 set.*

Then I downloaded the official released 4× pretrain models of the SISR papers, ran local inference myself, and scored everything with pyiqa — so all models are compared fairly, on the same data, with the same procedure. The result is the interactive comparison table at [phhofm.github.io/bhi100-sisr-iqa-metrics](https://phhofm.github.io/bhi100-sisr-iqa-metrics/) with the underlying data and charts in the [bhi100-sisr-iqa-metrics repo](https://github.com/Phhofm/bhi100-sisr-iqa-metrics):

![Screenshot of the interactive BHI100 metrics table](https://github.com/user-attachments/assets/2efecfd7-0d21-4c4a-9a6f-fd18acc30d78)
*The interactive table — columns are sortable, every model scored with the same procedure.*

And a small practical lesson from that exercise: running validation on the full Urban100 images without tiling is a gamble. SPAN handled it fine, but HAT-L had VRAM spikes that OOM'd my 12 GB card. Tiling validation is the way.

## Speed Matters for Large Datasets

Previous approaches like [PSISRD](https://huggingface.co/datasets/Phips/PSISRD_val125) used 10+ IQA metrics per image. For large datasets like PD12M, this would take **days** to complete — in practice it meant nights of my home PC scoring images. LUCID uses only signal-based metrics (computable in milliseconds each) plus one ICNet pass, making it practical for million-image datasets.

And it is deliberately **two-phase**: the fast technical filters discard the bad tiles first, and only survivors ever reach the slow perceptual cascade (`topiq_nr → clipiqa+ → niqe → qrealign-mini`, GPU, fail-closed). The arXiv paper already showed why the technical part matters most — heavy compression in the training data erodes SISR training — so the cheap filters catch the expensive-to-learn damage, while the expensive IQA audit runs on a much smaller, already-clean set.

## A Parallel Era: Degradation-Focused Datasets

Filtering was not the only thread. The BHI-era scoring scripts — my blockiness implementation, the IC9600-based complexity scorer and a DPID downscaler — live in [Phhofm/sisr](https://github.com/Phhofm/sisr) under `scripts/`; LUCID's blockiness and complexity metrics are the complete rewrite of exactly those. Alongside the filtering work, I released datasets where **degradation was part of the design** rather than the enemy: [4xNomosRealWeb](https://github.com/Phhofm/models/releases/tag/4xnomosrealweb_dataset), [SSDIR](https://github.com/Phhofm/models/releases/tag/ssdir_dataset), [Lexica](https://github.com/Phhofm/models/releases/tag/lexica_dataset), [Nature](https://github.com/Phhofm/models/releases/tag/nature_dataset), [ArtFaces](https://github.com/Phhofm/models/releases/tag/dataset_artfaces) — plus an artificial noise model ([Ludvae200](https://github.com/Phhofm/models/releases/tag/Ludvae200)) that generates realistic noise degradations for training data. LUCID stays compatible with that thread: its clean tiles are exactly the kind of input those degradation pipelines expect.

## LUCID's Technical Approach

LUCID uses six signal-based metrics to detect degradations:

| Metric | Detects | Threshold |
| -------- | --------- | ----------- |
| **Blockiness** | JPEG 8×8 block artifacts | < 45 |
| **Aliasing ratio** | Oversharpening halos | < 0.65 |
| **Noise ratio** | High-frequency noise | < 0.65 |
| **Entropy** | Information content | > 5.2 |
| **Gradient energy** | Edge density | > 0.70 |
| **Laplacian variance** | Focus/sharpness | 80–10000 |

Only tiles passing ALL thresholds proceed to ICNet complexity scoring. Tiles that survive the ICNet junk floor then hit the perceptual cascade — `topiq_nr → clipiqa+ → niqe → qrealign-mini`, GPU, fail-closed. The perceptual tier runs **only on survivors** of the fast stages, which is what keeps dataset-scale runs practical while every kept tile still gets a full perceptual audit.

## ICNet Complexity Scoring

The ICNet model (two ResNet-18 branches: detail + context) predicts per-tile complexity scores (0–1). Higher scores indicate more diverse textures and patterns.

**Default threshold**: 0.45 (based on BHI experiments)

This replaces human-centric metrics with a learned measure of what's useful for SR training. The distribution it produces on a real run looks like this — the 173K surviving tiles of the PD12M run, with the cutoff visible on the left:

![ICNet complexity distribution of the 173K surviving PD12M tiles](https://huggingface.co/datasets/Phips/lucid-pd12m-512/resolve/main/complexity_histogram.png)
*Complexity histogram of the kept PD12M tiles; the score sheet in the dataset repo has every tile's value.*

## DiverSEG Inspiration (Without Segmentation)

LUCID draws inspiration from [DiverSEG](https://github.com/gohtanii/DiverSeg-dataset) but achieves similar results WITHOUT semantic segmentation:

| Aspect | DiverSEG | LUCID |
| --- | --- | --- |
| Segmentation | Required | Not needed |
| Processing time | Slow (~10–20×) | Fast |
| Quality outcome | Baseline | Equivalent (validated) |

**Validation**: Tested on ImageNet+PASS with LUCID filtering → HAT-M training reached **identical PSNR/SSIM curves** as DiverSEG-IP, proving segmentation-free filtering matches segmentation-aware curation.

![PSNR curves: LUCID-filtered vs DiverSEG-IP vs baselines on 4x HAT-M + Urban100](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/training_logs/comparison_psnr.png)
*PSNR validation curves — LUCID filtering (no segmentation) matches DiverSEG-IP.*

![SSIM curves: LUCID-filtered vs DiverSEG-IP vs baselines on 4x HAT-M + Urban100](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/training_logs/comparison_ssim.png)
*Same for SSIM.*

## Installation & Quick Start

```bash
pip install -e .
python -m lucid --input /path/to/raw_images --output /path/to/filtered_dataset
```

That's it! The ICNet model auto-downloads on first run. The pipeline runs all three stages (ingest → dedupe → finalize) automatically in a single command.

### Output Structure

```text
/path/to/filtered_dataset/
├── tiles/              # Final filtered tiles (00001_dataset.png, ...)
└── master_lineage.csv  # Provenance: each tile → source image
```

### Advanced Usage

```bash
# Resume after interruption
python -m lucid --input /images --output /filtered --resume

# Process on fast internal SSD, output to USB
python -m lucid --input /images --output /usb/out --workspace /tmp/lucid

# Dry run: validate inputs and estimate disk space
python -m lucid --input /images --output /filtered --dry-run --verbose

# Launch the GUI (if tkinter is available)
lucid-gui
```

## Key Differences from BHI

| Aspect | BHI | LUCID |
| --- | --- | --- |
| IQA metrics | HyperIQA + IC9600 | Signal metrics only |
| Focus | Aesthetic quality | Technical cleanliness |
| Multi-scale | No | Yes (optional `--multiscale`) |
| Auto-model download | No | Yes |
| Resume / crash recovery | Manual | SQLite state DB |
| Disk space guard | No | Yes |
| USB drive support | No | Auto I/O throttling |

## Why Technical Cleanliness Matters

Most online datasets have hidden issues:

- **JPEG block boundaries** (every 8 pixels) — invisible but confuse SR
- **Oversharpening halos** — false high-frequency content
- **Compression noise** — degrades learning signals

Unlike IQA metrics that reward sharp aesthetics, LUCID detects these technical issues to provide cleaner training signals.

To make the JPEG-block problem concrete, here is the blockiness score distribution I measured back in the BHI post — the tail on the right is compression damage that is easy to miss by eye:

![Blockiness score distribution on DF2K, measured for the BHI post](https://cdn-uploads.huggingface.co/production/uploads/634e9aa407e669188d3912f9/t4hBD4L13wrxl_DE4lsHa.png)
*Blockiness distribution over DF2K — from the BHI filtering article.*

## The Dataset Catalog

All the curation releases across these years, in one table — this is the part that consumed the time:

| Release | Date | What it is | Size |
| -------- | ----- | ----------- | ----- |
| [FaceUp](https://github.com/Phhofm/models/releases/tag/faceup_dataset) | 02.09.2023 | FFHQ + HyperIQA curation, 512px (first released on the Enhance Everything Discord) | 10,000 images |
| [Lexica](https://github.com/Phhofm/models/releases/tag/lexica_dataset) | 02.09.2023 | SD/AI-generated content, 512px | 43,856 images |
| [SSDIR](https://github.com/Phhofm/models/releases/tag/ssdir_dataset) | 04.09.2023 | LSDIR quality curation (84,991 candidates) | tiled, + val split |
| [ArtFaces](https://github.com/Phhofm/models/releases/tag/dataset_artfaces) | — | METFACES curation, 512px | 5,630 images |
| [Nature](https://github.com/Phhofm/models/releases/tag/nature_dataset) | — | iNaturalist 2017 curation (675K candidates, 200 GB source) | small 3,000 / medium 7,000 |
| [4xNomosRealWeb dataset](https://github.com/Phhofm/models/releases/tag/4xnomosrealweb_dataset) | — | Web photos + realistic degradations for 4× training | 6,000 HR |
| [Ludvae200](https://github.com/Phhofm/models/releases/tag/Ludvae200) | 25.03.2024 | 1× realistic-noise degradation **model** (LUD-VAE, CC BY 4.0) | 190k iters |
| [BHI-filtered sets](https://huggingface.co/datasets/Phips/BHI) | 11/2024 | DF2K (−69%), ImageNet, LSDIR filtered | per post |
| [BHI100](https://huggingface.co/datasets/Phips/BHI100) | 11/2024 | Fair validation set, 480px + all LR scales | 100 images |
| [PSISRD](https://huggingface.co/datasets/Phips/PSISRD) | 2025 | 10-metric strict curation | 13,761 images |
| [PSISRD_val125](https://huggingface.co/datasets/Phips/PSISRD_val125) | 2025 | 10-metric validation, per-image scores published | 125 images |
| [lucid_cc0 (v1)](https://huggingface.co/datasets/Phips/lucid_cc0) | 2026 | First LUCID build (PD12M + UHD-IQA) | 231,788 tiles |
| [lucid-cc0-v2 / v2-hc / v2-hc-512](https://huggingface.co/datasets/Phips/lucid-cc0-v2) | 2026 | CC0 three-stage ladder (PxHere) | 1.17M / 193K / 101K |
| [lucid-cc0-v3-512](https://huggingface.co/datasets/Phips/lucid-cc0-v3-512), [pd12m-512](https://huggingface.co/datasets/Phips/lucid-pd12m-512), [-v2](https://huggingface.co/datasets/Phips/lucid-pd12m-512-v2), [val-512](https://huggingface.co/datasets/Phips/lucid-val-512) | 12/2026 | The 512px family (recalibrated, cross-corpus ladder) | 621K+5K / 173K / 173K / 136 |

## The LUCID Feature Set

The catalog above shows the datasets; here is what the pipeline grew along the way, mostly the hard way:

- **Per-size score calibration** (`lucid-calibrate`): ICNet complexity is calibrated per tile size against a reference, so the same threshold means the same thing at 128/256/512/1024 px.
- **Gate calibration** (`lucid-calibrate-gates`): the perceptual thresholds are derived from YOUR reference folder instead of one magic number — exactly the lesson from the 0/125 result.
- **Full per-tile provenance**: `master_lineage.csv` maps every final tile back to its source image, plus `ingest_scores.csv` with every metric of every scored tile — nothing is a black box.
- **Run artifacts**: score histograms, threshold-audit files, per-scale pass-rate stats, and a top-100 calibration-outlier CSV per run — so a dataset can always be audited after the fact.
- **Seeded dedupe**: each new dataset generation is deduplicated against the previous release's embeddings, which is what keeps the ladder stages source-disjoint in practice, not just by platform.
- **Flat-path batching**: tile-sized inputs skip staging entirely and score in cross-image batches — a folder of 100k pre-tiled inputs crawls at roughly 17 tiles/s instead of one GPU roundtrip per image.
- **Gate-mixing protection**: `run_config.json` records the exact gate configuration per run; `--resume` refuses to silently mix two gate configurations into one dataset.

## The v2 → v3 Debugging Story

The v2 build looked fine until the evaluation pass traced **five concrete defects**: the blockiness gate evaluated the wrong statistic and was effectively inert; the noise gate was anti-detail and rejected about half of curated-quality content; dedupe compared tiles batch-pooled so same-batch duplicates slipped through; EXIF orientation was ignored, so rotated photos produced sideways tiles; and the CLIP-IQA gate read scores at the wrong index and silently changed results depending on what was installed. All five were traced, fixed, and covered by tests — and afterwards every gate threshold was recalibrated against the measured curated reference. That debugging pass is the difference between v2 and v3.

## Why Permissive: The Academic License Trap

There is a second reason LUCID exists, beyond filtering quality. The standard SISR training corpora — DIV2K, its combination into DF2K, and stacked further into DFLIP (DF2K + LSDIR + FFHQ) — are **academic, research-only datasets**: a restrictive composite license (CC BY-NC-SA 4.0 plus DIV2K/LSDIR academic terms). A network trained on them is derived work; what you may legally do with the released weights stays uncertain — especially commercially.

My own model families — [NERVE](https://huggingface.co/Phips/NERVE), [PULSE](https://huggingface.co/Phips/PULSE) and [HEART](https://huggingface.co/Phips/HEART) — should carry zero such uncertainty. That requires pretraining data that is permissive end to end: CC0 and CDLA-Permissive-2.0 sources only. Every model trained on it — and every finetune built on those pretrains — is then commercially usable without caveat. The LUCID 512 family was built for exactly that purpose.

## Validation Results

- **DF2K**: 69% reduction, better metrics
- **ImageNet+PASS**: Reached identical PSNR/SSIM curves as DiverSEG-IP
- **LSDIR**: 64.9% reduction, maintained performance

## Robustness Features

LUCID is designed to be used easily on any machine:

- **Resume / Crash Recovery**: SQLite state DB tracks every source image. Re-run with `--resume` to continue from where you left off.
- **Disk-Space Guard**: Estimates peak usage before processing and warns if insufficient space.
- **Large Image Handling**: Images > 8192 px are auto-downscaled using **Bicubic interpolation** (`Image.BICUBIC`) instead of Lanczos to prevent generating false high-frequency ringing halos that confuse SISR network training. This choice reflects a careful consideration of downsampling algorithms: Lanczos introduces sharpening artifacts, Mitchell-Netravali may be cleaner but requires custom implementation, and even bicubic shows metric differences between Pillow and MATLAB implementations. After experimenting with Magic Kernel Sharp and DPID "Rapid, Detail-Preserving Image Downscaling", I chose the standard, well-tested Bicubic implementation for its balance of technical cleanliness and reliability.
- **External Drive Support**: Auto-detects USB drives and throttles writes to prevent saturating the controller.
- **GPU / CPU Fallback**: Runs on GPU with FP16 when available; falls back to CPU automatically.
- **Corrupt Image Detection**: Eager decode catches truncated JPEGs; skipped by default, abort with `--strict`.

## Available Dataset: lucid_cc0

A CC0-licensed subset of LUCID-filtered tiles is available on HuggingFace:

**[`Phips/lucid_cc0`](https://huggingface.co/datasets/Phips/lucid_cc0)**

| Property | Value |
| ---------- | ------- |
| Tiles | 231,788 (512×512 PNG, ~32 GB) |
| Sources | [PD12M](https://huggingface.co/datasets/Spawning/PD12M) (CC0, 88%) + [UHD-IQA](https://database.mmsp-kn.de/uhd-iqa-benchmark-database.html) (CC0, 12%) |
| Complexity threshold | ≥ 0.6 |
| License | CC0-1.0 (public domain) |

Includes `provenance.csv` with per-tile source attribution and complexity scores.

### Why threshold 0.6?

Higher complexity thresholds lead to faster PSNR/SSIM convergence in early training. At 0.6, LUCID produces a dataset that matches DiverSeg-IP's performance on 4× HAT-M + Urban100 with 232K tiles instead of 526K.

## Validation Proof

### PSNR/SSIM Curves — All Experiments Compared

![PSNR Comparison](training_logs/screenshots/1.png)

### elite-complex-050 Matches DiverSeg-IP on 4× HAT-M + Urban100

![Elite matches DiverSeg](training_logs/screenshots/2.png)

### Complexity Threshold Effect on Validation Metrics

![Threshold Effect](training_logs/screenshots/3.png)

## Reproducibility

All training configs and logs are included in the dataset repository.

### Training Configs

All configs are 99% identical (pure bicubic pipeline, Charbonnier loss, AdamW 2e-4, 800K iterations). Only `dataroot_gt` differs:

| Config | Dataset | Tiles |
| -------- | --------- | ------- |
| `HAT_M_Probe_Diverseg.yml` | diverseg-ip | 526K |
| `HAT_M_Probe_El_Co_050.yml` | elite-complex-050 | 342K |
| `HAT_M_Probe_CC0_06.yml` | lucid_cc0 | 232K |

### Training Logs

TensorBoard `.tfevents` converted to human-readable PNG + CSV:

```text
training_logs/
├── diverseg/          # {psnr,ssim,loss}.{png,csv}
├── elite_complex_050/ # {psnr,ssim,loss}.{png,csv}
├── cc0_06/            # {psnr,ssim,loss}.{png,csv}
├── comparison_psnr.png
├── comparison_ssim.png
└── screenshots/       # Validation comparison plots
```

## LUCID-CC0 v2: Large-Scale Training Data

The v1 dataset proved the concept, but at 231K tiles (32 GB) from PD12M + UHD-IQA, it's limited for large-scale training. **LUCID-CC0 v2** is a massive upgrade: ~200 GB of CC0-licensed tiles sourced entirely from PxHere, processed through LUCID's signal-based filtering pipeline.

### Three-Stage Training Pipeline

v2 is designed around a progressive three-stage training strategy, each stage building on the previous:

| Stage | Dataset | Resolution | Tiles | Purpose |
| ------- | --------- | ------------ | ------- | --------- |
| 1. Pretrain | `lucid-cc0-v2` | 256×256 | ~1.17M | Train from scratch on diverse, clean data |
| 2. Finetune | `lucid-cc0-v2-hc` | 256×256 | ~193K | Focus on high-complexity tiles (≥ 0.85) |
| 3. Finetune-finetune | `lucid-cc0-v2-hc-512` | 512×512 | ~101K | High-resolution refinement, complexity ≥ 0.85 |

**Stage 1** (`lucid-cc0-v2`): Pretrain a model from scratch on ~1.17M LUCID-filtered tiles. The large tile count provides broad coverage of natural image statistics.

**Stage 2** (`lucid-cc0-v2-hc`): Finetune on a high-complexity subset (~193K tiles, complexity ≥ 0.85). This sharpens the model's ability to reconstruct fine textures and diverse patterns.

**Stage 3** (`lucid-cc0-v2-hc-512`): Finetune again on 512×512 high-complexity tiles (~101K). The increased resolution lets the model learn finer detail reconstruction at scale.

### MATLAB-Compatible Downscaling

LR images are generated using bicubic downscaling that matches MATLAB's `imresize` — the standard reference in SR research. This ensures metrics computed during evaluation are directly comparable to published results.

### Datasets

All datasets are CC0-1.0 licensed (public domain) and available on HuggingFace:

| Dataset | HuggingFace Link | Description |
| --------- | ------------------ | ------------- |
| `lucid-cc0-v2` | [Phips/lucid-cc0-v2](https://huggingface.co/datasets/Phips/lucid-cc0-v2) | Full v2 dataset (~1.17M tiles, 256×256) |
| `lucid-cc0-v2-hc` | [Phips/lucid-cc0-v2-hc](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc) | High-complexity subset (~193K tiles, 256×256) |
| `lucid-cc0-v2-hc-512` | [Phips/lucid-cc0-v2-hc-512](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc-512) | High-complexity 512×512 tiles (~101K) |

## The LUCID 512 Family: The Current Generation

The [lucid-cc0-article dataset](https://huggingface.co/datasets/Phips/lucid-cc0-article) documents the evaluation that followed: the v2 build had five traced defects (an inert blockiness gate, an anti-detail noise gate, a batch-pooled dedupe leak, ignored EXIF orientation, a CLIP-IQA score-index bug), so **lucid-cc0-v3-512** is the recalibrated rebuild — and the family grew into a cross-corpus training ladder. All seven sets were released publicly in December 2026; sizes are measured per HuggingFace repo:

| Stage | Dataset | Tiles | Size | Corpus |
| ------- | --------- | ----- | ---- | ------ |
| Pretrain from scratch | [lucid-cc0-v3-512](https://huggingface.co/datasets/Phips/lucid-cc0-v3-512) | 621K train + 4.8K held-out val | 327 GB | PxHere · CC0 |
| Finetune | [lucid-pd12m-512](https://huggingface.co/datasets/Phips/lucid-pd12m-512) | 173K | 119 GB | PD12M · CDLA-2.0 |
| Finetune-finetune | [lucid-pd12m-512-v2](https://huggingface.co/datasets/Phips/lucid-pd12m-512-v2) | 173K | 119 GB | PD12M + UHD-IQA |
| Validation | [lucid-val-512](https://huggingface.co/datasets/Phips/lucid-val-512) | 136 whole-scene tiles | 98 MB | UHD-IQA · CC0 |

Stages are source-disjoint (PxHere vs PD12M vs UHD-IQA) and each generation is deduplicated against its predecessor with the previous release's embeddings as seed. Checkpoint selection per stage: the pretrain uses its built-in held-out val split; the finetunes select on [lucid-val-512](https://huggingface.co/datasets/Phips/lucid-val-512); headline numbers stay on Urban100/B100/BHI100. The v1 dataset ([lucid_cc0](https://huggingface.co/datasets/Phips/lucid_cc0), 231,788 tiles) remains available as the historical predecessor.

![The LUCID training ladder: random-init SISR network, pretrained on lucid-cc0-v3-512, finetuned on lucid-pd12m-512, finetune-finetuned on lucid-pd12m-512-v2, validated on lucid-val-512](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/ladder.svg)
*The training ladder — dataset names, sizes and the per-stage checkpoint selection.*

A random sample of 60 training tiles from lucid-cc0-v3-512, for a quick eye check:

![Random sample of 60 tiles from lucid-cc0-v3-512](https://huggingface.co/datasets/Phips/lucid-cc0-v3-512/resolve/main/contact_sheet_train.png)
*Random 60-tile sample from the 621K training tiles.*

## The Models Built on It

Datasets are only half the story — the other half is what they trained. The [FaceUp model series](https://github.com/Phhofm/models/releases/tag/4xFaceUpDAT_Series) was trained on the FaceUp dataset back in 2023. The [2xPublic_realplksr_dysample_layernorm](https://github.com/Phhofm/models) family was trained on PSISRD and validated on PSISRD_val125. And the current generation — the [NERVE](https://huggingface.co/Phips/NERVE), [PULSE](https://huggingface.co/Phips/PULSE) and [HEART](https://huggingface.co/Phips/HEART) families on HuggingFace — trains on the LUCID 512 ladder: pretrains from `lucid-cc0-v3-512`, with finetunes stepping through `lucid-pd12m-512` and `lucid-pd12m-512-v2`. Because the ladder is CC0/CDLA end to end, those weights — and anyone's finetunes built on them — can be used, redistributed and sold without license questions. That is the point of the whole exercise.

## Future Work

- Multi-dataset merging strategies
- Per-dataset threshold profiles
- Integration with neosr training pipeline
- The Wikimedia Commons CC0/PD source list (11,453 URLs) is enumerated and ready — a Commons-based LUCID set is the next candidate

You made it to the end! Thank you for reading :)
