# LUCID: Fast Dataset Filtering for SISR Without Segmentation

> **WORK IN PROGRESS — UNFINISHED DRAFT.**
> This article is still being written; sections will change and grow. Do not cite or share yet — the finished version will be published as a proper community article.

[Community Article](/blog/community)

> **TL;DR — why LUCID exists.** Two problems, one tool. (1) IQA metrics are trained on human preference: they reward oversharpening and miss technical damage, so *"looks good"* ≠ *"trains well"* — and stacking ten of them made filtering correct but uselessly slow. (2) The standard SISR corpora are academic-only, so weights trained on them carry license uncertainty. LUCID fixes both: fast technical-cleanliness gates at dataset scale, and a 512px dataset family built exclusively from CC0/CDLA-Permissive-2.0 sources — the pretraining data behind my permissive [NERVE](https://huggingface.co/Phips/NERVE), [PULSE](https://huggingface.co/Phips/PULSE) and [HEART](https://huggingface.co/Phips/HEART) models.

![The LUCID pipeline: raw images flow through six signal gates, an ICNet complexity junk floor, a fail-closed perceptual cascade, and embedding dedupe, producing clean tiles with a lineage CSV](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/pipeline.png)

## Why LUCID Exists — The Two Traps

### Trap 1: The Academic License Trap

There is a reason LUCID exists beyond filtering quality. The standard SISR training corpora — DIV2K, its combination into DF2K, and stacked further into DFLIP (DF2K + LSDIR + FFHQ) — are **academic, research-only datasets**: a restrictive composite license (CC BY-NC-SA 4.0 plus DIV2K/LSDIR academic terms). A network trained on them is derived work; what you may legally do with the released weights stays uncertain — especially commercially. My own model families — [NERVE](https://huggingface.co/Phips/NERVE), [PULSE](https://huggingface.co/Phips/PULSE) and [HEART](https://huggingface.co/Phips/HEART) — should carry zero such uncertainty. That requires pretraining data that is permissive end to end: CC0 and CDLA-Permissive-2.0 sources only. Every model trained on it — and every finetune built on those pretrains — is then commercially usable without caveat. The LUCID 512 family was built for exactly that purpose.

### Trap 2: The IQA Illusion — "Looks Sharp" ≠ "Trains Well"

IQA (Image Quality Assessment) metrics like NIQE, HyperIQA, and BRISQUE are trained on human perception data. They prioritize:

- Sharp edges
- High contrast regions
- Visually pleasing textures

But SISR networks learn differently:

- They optimize pixel-level losses (L1, MSE)
- Respond to technical degradation artifacts
- Don't "see" images like humans do

**The finding that started LUCID**: oversharpening artifacts had survived my BHI-filtered datasets — and even the BHI100 validation set. IQA metrics often *reward* slight oversharpening since it makes images appear sharper — exactly what humans prefer. But these halos introduce false high-frequency content that confuses SR training. This mismatch led to inconsistent results in my early experiments: models trained on "aesthetically pleasing" subsets often underperformed those trained on technically clean images.

It is not just my own observation. In May 2025 a community member ran into the same wall on Discord — testing "bhi small" and wanting to filter oversharpened images out:

> *"do you guys know if any of these metrics penalize oversharpening? I've been testing bhi small, but I think it contains some oversharpened images like these which I'd want to filter out of the dataset"*

And my honest answer at the time was that I didn't know either — HyperIQA is drawn to sharper content, and *maybe* some IQA would penalize oversharpening, "maybe they would need to be tested". So I eventually ran exactly that test on a real validation tile: clean, vs. the same tile after a standard editor-style unsharp mask at 100% and 200%.

![The IQA trap on a real tile: sharpening pushes the tile through the TOPIQ gate while the LUCID aliasing gate tracks the artifact](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/iqa_trap.png)
*Real tile, real scores. MUSIQ rewards the sharpening on almost every tile I tested; TOPIQ-NR peaked after moderate sharpening on most tiles — on this one it even pushed the tile across the 0.665 gate while the aliasing ratio moved toward its own fail line. The technical gate is the only one that tracks the artifact monotonically.*

And this is not only true for a synthetic sharpening test. Later in this post, I scan all 12,000 tiles of my own released `BHI_small` dataset with LUCID to put real numbers on this — and expose an uncomfortable limitation in my own aliasing gate.

It matches what I saw when hunting for release checkpoints: in August 2024 I ran **68 IQA metrics** over the same validation images and every metric voted for a different best checkpoint ([IQA-PyTorch #182](https://github.com/chaofengc/IQA-PyTorch/issues/182)) — and in January 2025 I asked for a minimal metric selection for SISR evaluation, which turned into a long discussion with the pyiqa author and @abcnorio: correlation analyses showing several metrics agreeing with each other >0.9 while still not tracking SR quality itself, the [BHI100 benchmark table](https://phhofm.github.io/bhi100-sisr-iqa-metrics/), and my attempt to merge `ahiq + (1−dists) + topiq_fr` into one robust score with a linear penalty for single-metric failures ([IQA-PyTorch #247](https://github.com/chaofengc/IQA-PyTorch/issues/247)). Stacking more opinion metrics never fixed the root problem — they measure human preference, not SR-learnability.

And to make the damage concrete: most online datasets carry JPEG block boundaries (every 8 pixels, invisible to the eye), oversharpening halos, and compression noise. Humans ignore these; a loss-optimizing network learns them. Here is the blockiness score distribution I measured back in the BHI post — the tail on the right is compression damage that is easy to miss by eye:

![Blockiness score distribution on DF2K, measured for the BHI post](https://cdn-uploads.huggingface.co/production/uploads/634e9aa407e669188d3912f9/t4hBD4L13wrxl_DE4lsHa.png)
*Blockiness distribution over DF2K — from the BHI filtering article.*

## How LUCID Filters Without Segmentation

### The Two-Phase Architecture

The design constraint came from experience: the correct-but-slow approach (ten IQA metrics per image, nights of scoring on my home PC) does not survive contact with million-image datasets. So LUCID is deliberately **two-phase**: the fast technical filters discard the bad tiles first, and only survivors ever reach the slow perceptual cascade. The arXiv paper already showed why the technical part matters most — heavy compression in the training data erodes SISR training — so the cheap filters catch the expensive-to-learn damage, while the expensive IQA audit runs on a much smaller, already-clean set.

Measured on a 1,000-image web-photo probe, the funnel looks like this:

![The two-phase filtering funnel measured on a 1000-image probe: 26000 candidate tiles, about 60 percent pass the six signal gates, about 55 percent pass the ICNet junk floor, 3.9 percent survive topiq_nr which is the binding gate, the remaining cascade keeps 94 to 99 percent, and dedupe removes 8.4 percent, ending at 0.83 final tiles per image](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/funnel.png)
*The measured funnel — the binding gate is `topiq_nr`; everything after it keeps 94–99% of survivors.*

### Phase 1: Six Signal Gates (CPU)

LUCID uses six signal-based metrics to detect degradations:

| Metric | Detects | Threshold |
| -------- | --------- | ----------- |
| **Blockiness** | JPEG 8×8 block artifacts | < 45 |
| **Aliasing ratio** | Oversharpening halos | < 0.65 |
| **Noise ratio** | High-frequency noise | < 0.65 |
| **Entropy** | Information content | > 5.2 |
| **Gradient energy** | Edge density | > 0.70 |
| **Laplacian variance** | Focus/sharpness | 80–10000 |

Each of these runs in milliseconds per tile. Only tiles passing ALL thresholds proceed to the next phase.

### Phase 2: ICNet Complexity Junk Floor (GPU)

The ICNet model (two ResNet-18 branches: detail + context) predicts per-tile complexity scores (0–1). Higher scores indicate more diverse textures and patterns. **Default threshold**: 0.45 (based on BHI experiments). This replaces human-centric metrics with a learned measure of what's useful for SR training. The distribution it produces on a real run looks like this — the 173K surviving tiles of the PD12M run:

![ICNet complexity distribution of the 173K surviving PD12M tiles](https://huggingface.co/datasets/Phips/lucid-pd12m-512/resolve/main/complexity_histogram.png)
*Complexity histogram of the kept PD12M tiles; the score sheet in the dataset repo has every tile's value.*

### Phase 3: The Perceptual Cascade (GPU, fail-closed)

Tiles that survive the junk floor hit the perceptual cascade — `topiq_nr → clipiqa+ → niqe → qrealign-mini`, GPU, fail-closed: if a gate errors, the tile is rejected rather than admitted unverified. The perceptual tier runs **only on survivors** of the fast stages, which is what keeps dataset-scale runs practical while every kept tile still gets a full perceptual audit.

### Proving It: Matching DiverSEG-IP Without Segmentation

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

There is also a complexity-threshold lesson in those experiments: higher complexity thresholds lead to faster PSNR/SSIM convergence in early training. At a 0.6 complexity cutoff, LUCID produced a dataset that matched DiverSEG-IP's performance on 4× HAT-M + Urban100 with 232K tiles instead of 526K.

## What We Built: The LUCID 512 Family & Training Ladder

### The v2 → v3 Debugging Story

The v2 build looked fine until the evaluation pass traced **five concrete defects**: the blockiness gate evaluated the wrong statistic and was effectively inert; the noise gate was anti-detail and rejected about half of curated-quality content; dedupe compared tiles batch-pooled so same-batch duplicates slipped through; EXIF orientation was ignored, so rotated photos produced sideways tiles; and the CLIP-IQA gate read scores at the wrong index and silently changed results depending on what was installed. All five were traced, fixed, and covered by tests — and afterwards every gate threshold was recalibrated against the measured curated reference. That debugging pass is the difference between v2 and v3.

### The Cross-Corpus Ladder

**lucid-cc0-v3-512** is the recalibrated rebuild, and the family grew into a cross-corpus training ladder. All seven public sets — the four below plus the CC0 three-stage trio (`lucid-cc0-v2` → `v2-hc` → `v2-hc-512`, a self-contained PxHere-only ladder for training purely on CC0 data) — were released in December 2026; sizes are measured per HuggingFace repo:

| Stage | Dataset | Tiles | Size | Corpus |
| ------- | --------- | ----- | ---- | ------ |
| Pretrain from scratch | [lucid-cc0-v3-512](https://huggingface.co/datasets/Phips/lucid-cc0-v3-512) | 621K train + 4.8K held-out val | 327 GB | PxHere · CC0 |
| Finetune | [lucid-pd12m-512](https://huggingface.co/datasets/Phips/lucid-pd12m-512) | 173K | 119 GB | PD12M · CDLA-2.0 |
| Finetune-finetune | [lucid-pd12m-512-v2](https://huggingface.co/datasets/Phips/lucid-pd12m-512-v2) | 173K | 119 GB | PD12M + UHD-IQA |
| Validation | [lucid-val-512](https://huggingface.co/datasets/Phips/lucid-val-512) | 136 whole-scene tiles | 98 MB | UHD-IQA · CC0 |

Stages are source-disjoint (PxHere vs PD12M vs UHD-IQA) and each generation is deduplicated against its predecessor with the previous release's embeddings as seed. Checkpoint selection per stage: the pretrain uses its built-in held-out val split; the finetunes select on [lucid-val-512](https://huggingface.co/datasets/Phips/lucid-val-512); headline numbers stay on Urban100/B100/BHI100.

![The LUCID training ladder: random-init SISR network, pretrained on lucid-cc0-v3-512, finetuned on lucid-pd12m-512, finetune-finetuned on lucid-pd12m-512-v2, validated on lucid-val-512](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/ladder.png)
*The training ladder — dataset names, sizes and the per-stage checkpoint selection.*

A random sample of 60 training tiles from lucid-cc0-v3-512, for a quick eye check:

![Random sample of 60 tiles from lucid-cc0-v3-512](https://huggingface.co/datasets/Phips/lucid-cc0-v3-512/resolve/main/contact_sheet_train.png)
*Random 60-tile sample from the 621K training tiles.*

### The Models Built on It

Datasets are only half the story — the other half is what they trained. The [FaceUp model series](https://github.com/Phhofm/models/releases/tag/4xFaceUpDAT_Series) was trained on the FaceUp dataset back in 2023. The [2xPublic_realplksr_dysample_layernorm](https://github.com/Phhofm/models) family was trained on PSISRD and validated on PSISRD_val125. And the current generation — the [NERVE](https://huggingface.co/Phips/NERVE), [PULSE](https://huggingface.co/Phips/PULSE) and [HEART](https://huggingface.co/Phips/HEART) families on HuggingFace — trains on the LUCID 512 ladder: pretrains from `lucid-cc0-v3-512`, with finetunes stepping through `lucid-pd12m-512` and `lucid-pd12m-512-v2`. Because the ladder is CC0/CDLA end to end, those weights — and anyone's finetunes built on them — can be used, redistributed and sold without license questions. That is the point of the whole exercise.

## How We Got Here: From FaceUp to BHI100

If you want the full chronology, here it is.

It started with the [Real-ESRGAN training docs](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/Training.md) — crop to sub-images for faster I/O, generate multiscale — and a [YouTube walkthrough](https://www.youtube.com/watch?v=TBiVIzQkptI) of my manual dataset preparation ("Helaman's Process v1": score, filter, multiscale, crop, re-score, visually check, rename, meta_info.txt). In August 2023 I turned that into [FaceUp](https://github.com/Phhofm/models/releases/tag/faceup_dataset) — a [HyperIQA](https://openaccess.thecvf.com/content_CVPR_2020/papers/Su_Blindly_Assess_Image_Quality_in_the_Wild_Guided_by_a_CVPR_2020_paper.pdf)-curated version of FFHQ for my [FaceUp model series](https://github.com/Phhofm/models/releases/tag/4xFaceUpDAT_Series). I first released it on the 2nd of September 2023 on the Enhance Everything Discord server, and later here on HuggingFace — and since FaceUp is built from FFHQ, it carries a non-commercial license. That seed grows into the license trap described above.

On the hardware side, most of the early work ran on a GTX 1660 Super with its 6 GB of VRAM; on the 9th of September 2023 I bought an RTX 3060 (12 GB) for 286 Fr. at Digitec, and I have been training everything on that one since.

Filtering was not the only thread during those years. The BHI-era scoring scripts — my blockiness implementation, the IC9600-based complexity scorer and a DPID downscaler — live in [Phhofm/sisr](https://github.com/Phhofm/sisr) under `scripts/`; LUCID's blockiness and complexity metrics are the complete rewrite of exactly those. Alongside the filtering work, I released datasets where **degradation was part of the design** rather than the enemy: [4xNomosRealWeb](https://github.com/Phhofm/models/releases/tag/4xnomosrealweb_dataset) (web photos + realistic degradations for 4× training), [SSDIR](https://github.com/Phhofm/models/releases/tag/ssdir_dataset) (LSDIR quality curation), [Lexica](https://github.com/Phhofm/models/releases/tag/lexica_dataset) (SD/AI-generated content), [Nature](https://github.com/Phhofm/models/releases/tag/nature_dataset) (iNaturalist 2017 curation), [ArtFaces](https://github.com/Phhofm/models/releases/tag/dataset_artfaces) (METFACES curation) — plus an artificial noise model ([Ludvae200](https://github.com/Phhofm/models/releases/tag/Ludvae200)) that generates realistic noise degradations for training data.

Then came the BHI experiments (published November 2024 as the [BHI filtering article](https://huggingface.co/blog/Phips/bhi-filtering)): BHI filtering across DF2K, ImageNet and LSDIR — DF2K dropped 69% of its tiles and *trained better*; ImageNet's blockiness gate alone removed 96.6% of candidates; LSDIR needed a looser IC9600 threshold (0.4 instead of 0.5). Removing only the worst tier beats keeping only the best — but extreme reduction (2.3%) hurt. And [PSISRD_val125](https://huggingface.co/datasets/Phips/PSISRD_val125) was the ten-metric extreme in the other direction, with a [13,761-image training set](https://huggingface.co/datasets/Phips/PSISRD) filtered the same way — correct, but it meant nights of my home PC scoring images.

### Building a Fair Validation Set — BHI100 (November 2024)

While comparing IQA metrics I also hit two annoyances with the *official* SISR validation sets. First, academic papers almost always only report PSNR and SSIM (sometimes LPIPS or DISTS) — and even there it matters whether that is `psnr` or `psnr-y`, which is usually not stated clearly. Second, the official sets have odd image dimensions: Urban100's img_004 is 1024×681 px, which is not evenly divisible by 2, 3 or 4 — so a bicubic-downscaled LR differs depending on whether it was produced with MATLAB's `imresize` or with Pillow. My attempts at reproducing reported paper numbers kept failing because of exactly this kind of thing.

So I built my own validation set: [BHI100](https://huggingface.co/datasets/Phips/BHI100). I merged the validation HRs of Set5, Set14, BSD100, Urban100, Manga109, DIV2K and LSDIR, chose 480×480 px (evenly divisible by 2, 3 and 4), produced the HRs with Lanczos downsampling plus center-cropping, and then applied my own BHI filtering to the candidates — blockiness < 2 removed 106 images, HyperIQA ≥ 0.7 removed another 156, and IC9600 cut it down to exactly 100 images above 0.6. The bicubic x2/x3/x4 LR sets are included in the repo, so everybody can test on the exact same inputs.

![DISTS metric scores of some released SISR paper pretrains on BHI100](https://raw.githubusercontent.com/Phhofm/bhi100-sisr-iqa-metrics/main/charts/dists.png)
*DISTS scores of official released SISR paper pretrains, all run locally by me on the same BHI100 set.*

Then I downloaded the official released 4× pretrain models of the SISR papers, ran local inference myself, and scored everything with pyiqa — so all models are compared fairly, on the same data, with the same procedure. The result is the interactive comparison table at [phhofm.github.io/bhi100-sisr-iqa-metrics](https://phhofm.github.io/bhi100-sisr-iqa-metrics/) with the underlying data and charts in the [bhi100-sisr-iqa-metrics repo](https://github.com/Phhofm/bhi100-sisr-iqa-metrics):

![Screenshot of the interactive BHI100 metrics table](https://github.com/user-attachments/assets/2efecfd7-0d21-4c4a-9a6f-fd18acc30d78)
*The interactive table — columns are sortable, every model scored with the same procedure.*

And a small practical lesson from that exercise: running validation on the full Urban100 images without tiling is a gamble. SPAN handled it fine, but HAT-L had VRAM spikes that OOM'd my 12 GB card. Tiling validation is the way.

The full catalog of curation releases across these years:

| Release | Date | What it is | Size |
| -------- | ----- | ----------- | ----- |
| [FaceUp](https://github.com/Phhofm/models/releases/tag/faceup_dataset) | Sep 2023 | FFHQ + HyperIQA curation, 512px | 10,000 images |
| [Lexica](https://github.com/Phhofm/models/releases/tag/lexica_dataset) | Sep 2023 | SD/AI-generated content, 512px | 43,856 images |
| [SSDIR](https://github.com/Phhofm/models/releases/tag/ssdir_dataset) | Sep 2023 | LSDIR quality curation (84,991 candidates) | tiled, + val split |
| [ArtFaces](https://github.com/Phhofm/models/releases/tag/dataset_artfaces) | — | METFACES curation, 512px | 5,630 images |
| [Nature](https://github.com/Phhofm/models/releases/tag/nature_dataset) | — | iNaturalist 2017 curation (675K candidates, 200 GB source) | small 3,000 / medium 7,000 |
| [4xNomosRealWeb dataset](https://github.com/Phhofm/models/releases/tag/4xnomosrealweb_dataset) | — | Web photos + realistic degradations for 4× training | 6,000 HR |
| [Ludvae200](https://github.com/Phhofm/models/releases/tag/Ludvae200) | Mar 2024 | 1× realistic-noise degradation **model** (LUD-VAE, CC BY 4.0) | 190k iters |
| [BHI-filtered sets](https://huggingface.co/datasets/Phips/BHI) | Nov 2024 | DF2K (−69%), ImageNet, LSDIR filtered | per post |
| [BHI100](https://huggingface.co/datasets/Phips/BHI100) | Nov 2024 | Fair validation set, 480px + all LR scales | 100 images |
| [PSISRD](https://huggingface.co/datasets/Phips/PSISRD) | 2025 | 10-metric strict curation | 13,761 images |
| [PSISRD_val125](https://huggingface.co/datasets/Phips/PSISRD_val125) | 2025 | 10-metric validation, per-image scores published | 125 images |
| [lucid_cc0 (v1)](https://huggingface.co/datasets/Phips/lucid_cc0) | 2026 | First LUCID build (PD12M + UHD-IQA) | 231,788 tiles |
| [lucid-cc0-v2 / v2-hc / v2-hc-512](https://huggingface.co/datasets/Phips/lucid-cc0-v2) | 2026 | CC0 three-stage ladder (PxHere) | 1.17M / 193K / 101K |
| [lucid-cc0-v3-512](https://huggingface.co/datasets/Phips/lucid-cc0-v3-512), [pd12m-512](https://huggingface.co/datasets/Phips/lucid-pd12m-512), [-v2](https://huggingface.co/datasets/Phips/lucid-pd12m-512-v2), [val-512](https://huggingface.co/datasets/Phips/lucid-val-512) | Dec 2026 | The 512px family (recalibrated, cross-corpus ladder) | 621K+5K / 173K / 173K / 136 |

## An Honest Audit: Scanning the Released BHI_small

Everything above is the story I tell myself. So in December 2026 I did something less comfortable: I took the actual released [BHI_small dataset](https://huggingface.co/datasets/Phips/BHI_small) — the tiles that my own BHI filtering **accepted** — and scanned all 12,000 of them with LUCID's current technical gates.

The result: **163 tiles (1.4%) exceed LUCID's aliasing threshold (0.65)**, and zero fail the blockiness gate. So the BHI blockiness filter did its job; the artifact that sailed through was oversharpening — exactly the failure mode the IQA trap predicts. And the crux: the flagged tiles carry *strong* opinion scores. The most oversharpened COCO tile scores hyperIQA 0.784 and MUSIQ 77, near the top of the whole sample. Filter-wise it should have been caught; opinion-wise it looks great.

![12 highest-aliasing tiles in BHI_small — the top of the gate's shortlist, annotated with their IQA scores](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/oversharpening_showcase.png)
*The twelve highest-aliasing tiles in BHI_small, sorted by LUCID's aliasing ratio.*

And here are the worst offenders at full resolution, so you can inspect them yourself instead of taking my word for it — and this is where it gets interesting, because visual inspection tells the three apart:

![The three highest-aliasing tiles of BHI_small at full resolution, with 2x zoom crops of their highest-edge-density regions](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/worst_tiles_inspection.png)
*The three highest-aliasing tiles of BHI_small at full size (top) and 2× zooms into their busiest regions (bottom). Left: [COCO2017_train_853](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/worst_COCO2017_train_853.png) — confirmed oversharpening, halos ringing around every edge. Middle and right — [Nomosv2_4522](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/worst_Nomosv2_4522.png) (pine forest) and [Nomosv2_1972](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/worst_Nomosv2_1972.png) (mosque ceiling) — no visible halos at all; their aliasing scores come from genuinely high-frequency natural texture: needle clusters and intricate pattern work.*

That nuance matters, and I want to be straight about it: **the aliasing gate is a high-frequency-energy detector, not a halo judge.** It catches the 853-type oversharpening (true positive), but it also flags dense needle foliage and intricate architectural patterns (false positives) — I visually inspected all three, and only the street scene shows sharpening halos. The 163-tile number is therefore a *shortlist*, not a verdict: a mix of real oversharpening and texture-dense content that a fixed 0.65 threshold cannot separate.

## Run It Yourself (CLI, Provenance & Reproducibility)

```bash
git clone https://github.com/Phhofm/lucid-sisr.git
cd lucid-sisr
pip install -e ".[iqa]"     # includes the default perceptual gates
python -m lucid --input /path/to/raw_images --output /path/to/filtered_dataset
```

The ICNet model auto-downloads on first run. The pipeline runs all three stages (ingest → dedupe → finalize) automatically in a single command, and the output is fully traceable:

```text
/path/to/filtered_dataset/
├── tiles/              # Final filtered tiles (00001_dataset.png, ...)
├── master_lineage.csv  # Provenance: each tile → source image
└── lucid_workspace_*/  # scores/ with every metric of every scored tile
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

### Provenance and Audit Artifacts

Every run leaves a paper trail. `master_lineage.csv` maps every final tile back to its source image; `ingest_scores.csv` carries every metric of every scored tile; and each run writes score histograms, a threshold-audit file, per-scale pass-rate stats, and a top-100 calibration-outlier CSV — so a dataset can always be audited after the fact.

### Reproducibility of the Comparisons

The HAT-M probe configs and the full TensorBoard logs behind the DiverSEG-IP comparison above are public too: `training_configs/HAT_M_Probe_Diverseg.yml`, `HAT_M_Probe_El_Co_050.yml` and `HAT_M_Probe_CC0_06.yml` plus the per-run `psnr/ssim/loss` CSV+PNG curves live in the [lucid-cc0-article dataset repo](https://huggingface.co/datasets/Phips/lucid-cc0-article/tree/main) — 99% identical configs, only `dataroot_gt` differs.

### What the Pipeline Grew Along the Way

- **Per-size score calibration** (`lucid-calibrate`): ICNet complexity is calibrated per tile size against a reference, so the same threshold means the same thing at 128/256/512/1024 px.
- **Gate calibration** (`lucid-calibrate-gates`): the perceptual thresholds are derived from YOUR reference folder instead of one magic number — exactly the lesson from the 0/125 result (see Shortcomings below).
- **Seeded dedupe**: each new dataset generation is deduplicated against the previous release's embeddings, which is what keeps the ladder stages source-disjoint in practice, not just by platform.
- **Flat-path batching**: tile-sized inputs skip staging entirely and score in cross-image batches — a folder of 100k pre-tiled inputs runs at roughly 17 tiles/s instead of one GPU roundtrip per image.
- **Gate-mixing protection**: `run_config.json` records the exact gate configuration per run; `--resume` refuses to silently mix two gate configurations into one dataset.
- **Resume / Crash Recovery**: a SQLite state DB tracks every source image; re-run with `--resume` to continue from where you left off.
- **Disk-Space Guard**: estimates peak usage before processing and warns if space is insufficient.
- **Large Image Handling**: images > 8192 px are auto-downscaled with Bicubic instead of Lanczos — Lanczos introduces sharpening artifacts, Mitchell-Netravali would need custom code, and after experimenting with Magic Kernel Sharp and DPID I chose standard Bicubic for its balance of technical cleanliness and reliability.
- **External Drive Support**: auto-detects USB drives and throttles writes.
- **GPU / CPU Fallback**: FP16 on GPU when available, CPU otherwise.
- **Corrupt Image Detection**: eager decode catches truncated JPEGs; skipped by default, abort with `--strict`.

### How It Differs from BHI

| Aspect | BHI | LUCID |
| --- | --- | --- |
| IQA metrics | HyperIQA + IC9600 | Signal metrics + perceptual cascade on survivors |
| Focus | Aesthetic quality | Technical cleanliness |
| Multi-scale | No | Yes (optional `--multiscale`) |
| Auto-model download | No | Yes |
| Resume / crash recovery | Manual | SQLite state DB |
| Disk space guard | No | Yes |
| USB drive support | No | Auto I/O throttling |

## Shortcomings

No filtering pipeline is done, and this one has shortcomings I know about:

- **The aliasing gate over-flags high-frequency natural texture.** As the audit above showed, dense needle foliage and intricate patterns trip the fixed 0.65 threshold without any sharpening artifact — some legitimately clean, texture-rich tiles get filtered. The gate is a shortlist for visual confirmation, not a verdict.
- **The threshold does not transfer blindly between domains.** The gates are calibrated on one curated reference (PSISRD val125): on a low-complexity-weighted 125-tile val sample, 0 of 125 passed the default `topiq_nr ≥ 0.665` bar, while the measured funnel on web-photo candidates passes ~3.9%. Same tool, different data, different survival rates — calibrate on your own reference with `lucid-calibrate-gates`.
- **The v3-family training validation is still pending.** The method was validated (DiverSEG-IP equivalence above, v1-era), and the v3 quality improvements are measured at the tile level — but whether the recalibrated v3 build trains *better* than v2 is an A/B I have not run yet. Expected, not proven.

## Future Work

- Multi-dataset merging strategies
- Per-dataset threshold profiles
- Integration with neosr training pipeline
- The Wikimedia Commons CC0/PD source list (11,453 URLs) is enumerated and ready — a Commons-based LUCID set is the next candidate
- A halo-aware aliasing detector: the current gate measures high-frequency energy globally, which cannot tell sharpening halos from dense natural texture (see above) — edge-localized ringing detection would separate the two, and needs a labeled set of halo examples to validate against

Thanks for reading — and if you want to try it: the [lucid-cc0-v3-512 dataset viewer](https://huggingface.co/datasets/Phips/lucid-cc0-v3-512/viewer) is open, the pipeline is at [github.com/Phhofm/lucid-sisr](https://github.com/Phhofm/lucid-sisr), and the permissive weights trained on this ladder are [NERVE](https://huggingface.co/Phips/NERVE), [PULSE](https://huggingface.co/Phips/PULSE) and [HEART](https://huggingface.co/Phips/HEART).
