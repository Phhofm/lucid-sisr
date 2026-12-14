# LUCID — SISR Dataset GT Filtering

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Phhofm/lucid-sisr/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ci](https://github.com/Phhofm/lucid-sisr/actions/workflows/ci.yml/badge.svg)](https://github.com/Phhofm/lucid-sisr/actions/workflows/ci.yml)

**By [Philip Hofmann](https://github.com/Phhofm)** — one command turns raw images into clean, deduplicated SISR ground-truth tiles.

![The LUCID pipeline: raw images flow through six signal gates, an ICNet complexity junk floor, a fail-closed perceptual cascade, and embedding dedupe, producing clean tiles with a lineage CSV](https://huggingface.co/datasets/Phips/lucid-cc0-article/resolve/main/pipeline.svg)

---

## 1. Install

```bash
git clone https://github.com/Phhofm/lucid-sisr.git
cd lucid-sisr
pip install -e ".[iqa]"     # includes the default perceptual gates

# First run downloads model weights once (~3 GB total, cached afterwards):
#   ICNet (bundled in the wheel) · ResNet-18 · topiq/clipiqa+/niqe · qrealign-mini 0.8B
# After that one-time download, every run is fully offline — the pipeline
# never contacts the network (only model caches on disk are read).

# NVIDIA GPU (recommended): the default `pip install torch` from PyPI ships
# with CUDA support on Linux. For a specific CUDA toolkit version instead:
# pip install torch --index-url https://download.pytorch.org/whl/cu130

# Light install (signal gates only, then run with --no-iqa): pip install -e .
# Large datasets (>200k unique tiles, optional): pip install lucid-sisr[ann]
```

No command line? `./run.sh` (Linux/macOS) or `run.bat` (Windows) installs everything and opens the GUI.
AMD/Intel/Apple GPUs: see [Troubleshooting](#9-troubleshooting).

---

## 2. Run

```bash
lucid --input /path/to/raw_images --output /path/to/dataset
```

That's the whole pipeline. It:

1. Tiles images at your `--tile-size` (default 512; multiscale adds 0.75×/0.5×/0.25×).
2. Rejects degraded tiles (JPEG blocks, blur, oversharpening, noise, UI/stripes, blowouts).
3. Scores complexity with ICNet; rejects the junk tier (auto 0.30).
4. Runs the perceptual cascade (default on): topiq_nr → clipiqa+ → niqe → qrealign-mini.
5. Deduplicates by perceptual similarity (0.96, streaming).
6. Writes `tiles/00001.png, 00002.png…` — provenance in `master_lineage.csv`.

Output:

```text
/path/to/dataset/
├── tiles/               # ready-to-train GT tiles (00001.png …)
├── master_lineage.csv   # tile → source image provenance
└── lucid_workspace_<input>/   # scratch (delete or --cleanup)
```

First run logs `Auto-threshold ... (junk floor)` and picks device + batch size automatically.

---

## 3. Recipes

```bash
# Interrupted (power loss / Ctrl+C / disk full)? Continue:
lucid --input /images --output /out --resume

# Small SISR network (limited capacity wants high-complexity exposure):
lucid --input /images --output /out --trim-bottom 50

# Pre-curated input (trust it fully, junk floor only):
lucid --input /images --output /out --threshold 0

# Check disk usage / tile count before a huge run:
lucid --input /images --output /out --dry-run

# GUI:
lucid-gui
```

**Scan fast, write slow:** `--workspace /fast-ssd/scratch --output /usb-drive/dataset` keeps intermediates on the fast drive; `--io-throttle-ms 5` protects USB.

---

## 4. Default quality gates

Calibrated against curated GT ([PSISRD val125](https://huggingface.co/datasets/Phips/PSISRD_val125)): a run keeps **what clean GT never violates** — reject junk, not content.

| Gate | Default | Rejects |
| --- | --- | --- |
| Entropy | ≥ 5.2 bits | flat/sky tiles |
| Laplacian variance | 80–10,000 | blur, oversharpening |
| Gradient energy | ≥ 0.70 | textureless tiles |
| Blockiness (ratio) | ≤ 1.7 | JPEG compression blocks |
| Aliasing (Hann FFT) | ≤ 0.80 | UI screenshots, stripes, ringing |
| Clipped pixels | ≤ 40% | blown/crushed frames |
| ICNet complexity | ≥ 0.30 (junk floor) | tiles below any usable content |
| Dedupe cosine | ≤ 0.96 | near-duplicate content |

**Perceptual tier (default on)** — learned gates, cheap→expensive cascade,
each only seeing survivors: `topiq_nr ≥0.665`, `clipiqa+ ≥0.45`, `niqe ≤6.5`
(lower-better), `qrealign-mini ≥0.78`. Thresholds calibrated on curated GT
(PSISRD val125). Requires `pip install -e ".[iqa]"`; a missing pyiqa is a
**loud error**, never a silent skip (that's how noisy tiles once leaked).
Disable with `--no-iqa`.

Complexity **shaping** (how much of the low-complexity tail to expose) is explicit, not a hidden default:

| Goal | Knob |
| --- | --- |
| Compact nets learn per-step | `--trim-bottom 50` (keep top ~half by complexity) |
| Balanced | `--trim-bottom 20` |
| Maximum coverage / pre-curated GT | `--trim-bottom 0 --threshold 0` |

Different domain (anime, screenshots, 16-bit scans)? Derive the numbers for it instead of guessing:

```bash
lucid-calibrate-gates /path/to/reference_images
lucid-calibrate       --input /path/to/reference_images   # tile-size score calibration
```

**Too few tiles survive?** The gates are calibrated on one curated reference
(PSISRD val125) — they are deliberately strict, and they do not transfer to
every domain untouched. Measured example: with default gates, the binding
perceptual gate (`topiq_nr ≥ 0.665`) passed only ~3.9% of web-photo candidate
tiles on a 1,000-image probe, and a deliberately low-complexity-weighted
125-tile sample of the val split passed 0/125. If your run rejects almost
everything, don't lower thresholds by trial and error — calibrate: run
`lucid-calibrate-gates` on ~100 representative images of YOUR target data,
paste the suggested values into `THRESHOLDS` in `lucid/core/metrics.py` (or
override single gates per run with `--iqa-gate metric:threshold`), or run
`--no-iqa` for signal-gates-only filtering.

---

## 5. Verify a run

```bash
cat <output>/lucid_workspace_<input>/scores/histogram.txt        # score distribution
cat <output>/lucid_workspace_<input>/scores/scale_pass_rates.txt # multiscale yield per scale
ls <output>/tiles | wc -l                                        # final tile count
column -s, -t < <output>/lucid_workspace_<input>/scores/ingest_scores.csv | less -S
```

`run_config.json` next to `master_lineage.csv` records every gate value + counts — the run is provable.

---

## 6. How it works

**Ingest** — every image is validated (truncated/corrupt files are skipped, `--strict` aborts instead), split into tiles, and filtered by two cheap tiers: signal metrics (table above, CPU, parallel workers) and ICNet complexity (GPU, FP16 on CUDA/XPU). Images >8192 px are downscaled with Pillow Bicubic — no Lanczos ringing in your GT.

**Dedupe** — ResNet-18 fingerprints (512-D); each tile streams against everything accepted so far; above-threshold tiles move to `scored/redundant/`. `pip install lucid-sisr[ann]` switches to HNSW for ~10M-tile scale.

**Finalize** — sequential naming + `master_lineage.csv`; excludes nothing silently: per-image pass rates are in the lineage CSV.

Tile sizes 128/256/512/1024 ship with a per-size validation curve (R² ≥ 0.94) that maps raw ICNet scores to the native 512px distribution; other sizes need `lucid-calibrate --input <representative folder>`.

---

## 7. Full CLI reference

| Flag | Default | Description |
| --- | --- | --- |
| `--input PATH` | *(required)* | Source images (scanned recursively) |
| `--output PATH` | `./lucid_output` | Final tiles destination |
| `--workspace PATH` | *(auto inside output)* | Scratch workspace (put on fast drive) |
| `--tile-size INT` | `512` | 128 / 256 / 512 / 1024 |
| `--threshold FLOAT` | `auto` = junk floor `0.30` | Min ICNet complexity; `0` = trust input fully |
| `--trim-bottom INT` | `0` | Drop lowest-complexity N% at dedupe |
| `--dedupe-threshold FLOAT` | `0.96` | Cosine similarity dedupe cutoff |
| `--multiscale` / `--no-multiscale` | **on** | Extra 0.75×/0.5×/0.25× scales |
| `--iqa-gate METRIC:THRESHOLD` | **calibrated stack** | Perceptual cascade, default: `topiq_nr:0.665`, `clipiqa+:0.45`, `niqe:6.5`, `qrealign-mini:0.78`. Repeatable to override; any pyiqa metric; direction-aware. Needs the `iqa` extra |
| `--no-iqa` | *(off)* | Run signal gates only (no perceptual tier) |
| `--simple-names` / `--tagged-names` | **simple on** | Final names `00001.png` (default) vs `00001_<tag>.png` |
| `--seed-pool PATH` | *(off)* | `.npy` (N,512) embeddings of a previous dataset generation; excludes its near-duplicates |
| `--clipiqa-threshold FLOAT` | `0.0` (off) | Legacy single perceptual gate; superseded by `--iqa-gate` |
| `--icnet PATH` | bundled | ICNet weights |
| `--no-calibrate` | off | Compare raw ICNet scores |
| `--workers INT` | `cpu_count - 2` | CPU workers for extraction |
| `--batch INT` | `auto` | GPU batch (0 = auto from VRAM) |
| `--max-vram-gb FLOAT` | `0.0` | VRAM cap |
| `--io-throttle-ms FLOAT` | `auto` | Sleep between writes (USB) |
| `--stage STAGE` | `all` | `all` / `ingest` / `dedupe` / `finalize` |
| `--strict` | off | Abort on first corrupt image |
| `--resume` | off | Continue from state DB |
| `--cleanup` | off | Delete scratch workspace on success |
| `--dry-run` | off | Validate + estimate only |
| `-v` | off | Debug logging |

---

## 8. Why filter this way

**The lineage.** My dataset curation started in Aug 2023 with
[FaceUp](https://github.com/Phhofm/models/releases/tag/faceup_dataset) — a
HyperIQA-curated FFHQ for the [FaceUp model series](https://github.com/Phhofm/models/releases/tag/4xFaceUpDAT_Series).
That became the [BHI methodology](https://huggingface.co/blog/Phips/bhi-filtering)
([dataset](https://huggingface.co/datasets/Phips/BHI), [BHI100 validation](https://github.com/Phhofm/bhi100-sisr-iqa-metrics)).
Then the catch: **oversharpening artifacts survived BHI filtering** — and even
made it into the BHI100 validation set — because opinion metrics *reward*
sharpness. I went to the other extreme with
[PSISRD_val125](https://huggingface.co/datasets/Phips/PSISRD_val125): ten IQA
metrics per image, very strict, published with per-image scores — correct, but
far too slow at million-image scale. The conclusion from the IQA-PyTorch
discussions ([#182 — 68 metrics, divergent "best"](https://github.com/chaofengc/IQA-PyTorch/issues/182),
[#247 — metric selection & correlations](https://github.com/chaofengc/IQA-PyTorch/issues/247)):
IQA is trained on human preference — good for the eye is not automatically
good for a loss-optimizing SR network. **LUCID** is the answer: fast
technical-cleanliness gates first, at dataset scale.

And the reason for CC0/CDLA licensing specifically: the standard SISR corpora
(DIV2K → DF2K → DFLIP) are academic-only — a network trained on them is
derived work with unclear commercial standing. LUCID 512 (CC0 +
CDLA-Permissive-2.0) feeds my permissive model families —
[NERVE](https://huggingface.co/Phips/NERVE), [PULSE](https://huggingface.co/Phips/PULSE),
[HEART](https://huggingface.co/Phips/HEART) — with zero restrictions on the
released weights, for me and for any finetune built on them.

- SISR nets optimize loss functions, not opinion scores — human-pleasing IQA (NIQE, BRISQUE, HyperIQA) doesn't track SR quality.
- Web GT arrives lossy: JPEG blocks, editor oversharpening, compression noise. Humans ignore these; SR learns them.
- **Removing only the worst tier beats keeping only the best**: BHI-filtered DF2K (69% smaller) outperformed the full dataset on PSNR/SSIM/DISTS; extreme reduction (2.3%) hurt.
- Optimal complexity thresholds vary per dataset — hence the data-driven `lucid-calibrate-gates` instead of one magic number.

LUCID = that insight as one fast command: technical cleanliness (artifact gates) + diversity (dedupe) + explicit complexity shaping, fully traceable. The full journey is written up in the article: [LUCID — Fast Dataset Filtering for SISR Without Segmentation](https://huggingface.co/blog/Phips/lucid-filtering).

---

## 9. Troubleshooting

| Problem | Fix |
| --- | --- |
| CUDA out of memory | `--batch 4` or `--tile-size 256`, cap with `--max-vram-gb` |
| Dedupe OOM / slow at scale | `pip install lucid-sisr[ann]` (HNSW) |
| No GPU for my AMD/Intel card | ROCm torch wheel (AMD), `pip install lucid-sisr[xpu]` (Intel ARC) |
| CPU-only | Works; ~10× slower, batch auto-clamped to 1–4 |
| `IQA gate … pyiqa is not installed` | `pip install -e ".[iqa]"` (default tier needs it) or run `--no-iqa` |
| First run downloads models | One-time ~3 GB (ICNet is bundled; topiq/CLIP/NIQE/Q-ReAlign weights cached in `~/.cache`) |
| Resume complains about changed gates | Intentional: never mix two gate configs in one dataset. Fresh run: drop `--resume` / delete workspace |
| Very few tiles survive the gates | Gates are calibrated on one reference (PSISRD val125) and don't transfer blindly — recalibrate on ~100 of YOUR images: `lucid-calibrate-gates <folder>` (see §4) |
| `--tile-size` rejected | 128/256/512/1024 only; add sizes via `lucid-calibrate --input <folder>` |
| `lucid-gui` crashes | Needs tkinter: `sudo apt install python3-tk` |
| No images found | Extensions: png/jpg/jpeg/webp/tif/tiff (case-insensitive) |
| Disk full mid-run | Loud abort with free-space report; free space, re-run with `--resume` — nothing silently dropped |
| ICNet weights missing | Bundled at `lucid/resources/icnet.pth`; fallback download from [IC9600 releases](https://github.com/umzi2/Dataset_Preprocessing/releases), pass `--icnet` |

---

## 10. Built with LUCID

The dataset family is designed as a **training ladder**. Stages are
source-disjoint, and every generation is deduplicated against its
predecessor (seeded with the previous release's embeddings), so a network
trained stage-by-stage sees strictly more unique content than any single
stage could provide — that is how the family keeps even large transformers
from under-saturating. Pretrain broad and clean, then finetune progressively
on curated domains:

```mermaid
flowchart LR
    A["SISR network<br/>random init"] --> B["Stage 0 · Pretrain from scratch<br/><b>lucid-cc0-v3-512</b><br/>621K tiles · PxHere · CC0"]
    B -- checkpoint --> C["Stage 1 · Finetune<br/><b>lucid-pd12m-512</b><br/>173K tiles · PD12M · CDLA-2.0"]
    C -- checkpoint --> D["Stage 2 · Finetune-finetune<br/><b>lucid-pd12m-512-v2</b><br/>173K tiles · PD12M + UHD-IQA"]
    D --> E["final model"]
    D -. checkpoint selection .-> F["Stage 0: held-out val split<br/>Stages 1–2: lucid-val-512<br/>headline: Urban100 / B100 / BHI100"]
```

Each finetune stage loads the previous stage's checkpoint (`pretrain_network_g`
in [traiNNer-redux](https://github.com/the-database/traiNNer-redux)), drops the
learning rate, checkpoints on the val split, and reports final numbers on the
external benchmarks.

The CC0 family also ships a self-contained ladder at increasing selectivity:
[`lucid-cc0-v2`](https://huggingface.co/datasets/Phips/lucid-cc0-v2)
(256px pretrain, 1.17M tiles) →
[`lucid-cc0-v2-hc`](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc)
(high-complexity subset) →
[`lucid-cc0-v2-hc-512`](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc-512)
(512px final polish).

| Dataset | What | Size |
| --- | --- | --- |
| [lucid-cc0-v3-512](https://huggingface.co/datasets/Phips/lucid-cc0-v3-512) | artifact-verified 512px training + held-out val split (LUCID 3.3.0 rebuild) | 621K train / 4.8K val |
| [lucid-cc0-v2](https://huggingface.co/datasets/Phips/lucid-cc0-v2) | 256px pretrain corpus | 1.17M tiles |
| [lucid-cc0-v2-hc](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc) | high-complexity 256px finetune subset | 193K tiles |
| [lucid-cc0-v2-hc-512](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc-512) | 512px high-complexity final-polish stage | 101K tiles |
| [lucid-pd12m-512](https://huggingface.co/datasets/Phips/lucid-pd12m-512) | training GT + x2/x4 LR + score sheet | 172,588 tiles |
| [lucid-pd12m-512-v2](https://huggingface.co/datasets/Phips/lucid-pd12m-512-v2) | second source-disjoint training set (+UHD-IQA domain) | ~173k tiles |
| [lucid-val-512](https://huggingface.co/datasets/Phips/lucid-val-512) | 136 whole-scene validation tiles, source-disjoint | 136 |

## 11. Credits

- IC9600 complexity model: [IC9600](https://github.com/tinglyfeng/IC9600) by Tingly Feng.
- Pipeline, filter design, validation sets: [Philip Hofmann](https://github.com/Phhofm) (BHI, BHI100, PSISRD).

MIT License — see [LICENSE](LICENSE).
