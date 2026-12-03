"""Tile ingestion with disk-spill architecture for large datasets."""
from __future__ import annotations

import csv
import logging
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..io import BufferedTileWriter
from ..resources import recommend_batch_size, recommend_io_throttle
from ..state import PipelineState
from .gates import (  # noqa: F401 — re-exports for back-compat
    _IQA_MAX_BATCH,
    _load_iqa_metric,
    build_gate_list,
    run_gate_cascade,
)
from .tiles import (
    _load_batch_items,
    extract_tiles_to_staging,
    is_single_tile,
)
from .validation import load_image_as_rgb

logger = logging.getLogger(__name__)

__all__ = ["run_ingest", "_score_batch", "_ScoringContext", "build_gate_list"]


class _IngestAccumulators:
    """Streaming accumulators feeding the Tier 3.x post-run artifacts."""

    __slots__ = ("raw", "cal", "names", "paths", "scale_stats",
                 "sources_processed", "tiles_passed")

    def __init__(self) -> None:
        self.raw: list[float] = []
        self.cal: list[float] = []
        self.names: list[str] = []
        self.paths: list[str] = []
        # Per-scale tags seen -> [seen, signal_passed, icnet_passed]
        self.scale_stats: dict[str, list[int]] = {}
        self.sources_processed = 0
        self.tiles_passed = 0

    def extend_records(self, rec: dict[str, list]) -> None:
        self.raw.extend(rec["raw"])
        self.cal.extend(rec["cal"])
        self.names.extend(rec["names"])
        self.paths.extend(rec["paths"])

    def count_scale_result(self, tag: str, ok: bool) -> None:
        self.scale_stats.setdefault(tag, [0, 0, 0])[2] += int(ok)

    def count_tagged_names(self, names: list[str], passed: list[bool]) -> None:
        """Count ICNet passes per multiscale scale tag, parsed from staged
        tile names (``<stem>_s<NNN>_t<y>_<x>.png``)."""
        for name, ok in zip(names, passed):
            m = re.search(r"_s(\d{3})_t", name)
            if m is None:
                logger.warning("Tile name %r lacks scale tag; skipped in per-scale stats", name)
                continue
            self.count_scale_result(f"s{m.group(1)}", ok)


def _warn_on_jpeg_sources(all_images: list[Path]) -> None:
    """Tier 2.4: warn if a large fraction of the source is lossy JPEG. SISR
    models reproduce whatever is in the GT, so JPEG artifacts become
    part of the training distribution. Recommend lossless source."""
    if not all_images:
        return
    jpg_count = sum(
        1 for p in all_images if p.suffix.lower() in {".jpg", ".jpeg"}
    )
    jpg_frac = jpg_count / len(all_images)
    if jpg_frac > 0.5:
        logger.warning(
            "%.0f%% of input (%d/%d) is JPEG. SISR GT works best with "
            "lossless source (PNG/TIFF); JPEG compression artifacts will "
            "be learned by the model. Re-export from RAW/PNG if possible.",
            jpg_frac * 100,
            jpg_count,
            len(all_images),
        )


def _collect_sources(
    state: PipelineState, all_images: list[Path], resume: bool
) -> list[Path]:
    """Register sources with the state DB (or filter for --resume)."""
    if resume:
        return state.get_pending_sources(all_images)
    for img in all_images:
        state.register_source(img)
    return all_images


def _split_flat_sources(
    sources_to_do: list[Path], tile_size: int
) -> tuple[list[Path], list[Path]]:
    """Tile-sized inputs skip staging entirely: their (0,0) tile IS the
    image, so they score in cross-image batches instead of one GPU
    roundtrip per image (a folder of 100k pre-tiled inputs crawled at
    ~17 tiles/s on the per-image path)."""
    flat_sources = [p for p in sources_to_do if is_single_tile(p, tile_size)]
    pool_sources = [p for p in sources_to_do
                    if p not in set(flat_sources)]
    return flat_sources, pool_sources


def _score_flat_sources(
    state: PipelineState,
    flat_sources: list[Path],
    chunk_size: int,
    model_ctx: _ScoringContext,
    scored_dir: Path,
    scores_csv: Path,
    tile_size: int,
    acc: _IngestAccumulators,
) -> None:
    """Batch-score tile-sized inputs directly, no per-image staging."""
    for i in range(0, len(flat_sources), max(1, chunk_size)):
        chunk = flat_sources[i : i + chunk_size]
        items = []
        for src in chunk:
            rgb = load_image_as_rgb(src)
            if rgb is None:
                state.mark_source_status(src, "failed", "unreadable")
                acc.sources_processed += 1
                continue
            items.append((src, rgb[:tile_size, :tile_size]))
        if not items:
            continue
        with BufferedTileWriter(
            scored_dir, throttle_sec=model_ctx.io_throttle, buffer_size=64
        ) as writer:
            model_ctx.writer = writer
            tp, rec = _score_batch(model_ctx, items, scores_csv, source_image=None)
        acc.tiles_passed += tp
        acc.extend_records(rec)
        for name, ok in zip(rec["names"], rec["passed"]):
            acc.count_scale_result("s100", ok)
        passed_now = {Path(x).name for x, ok in zip(rec["paths"], rec["passed"]) if ok}
        for p in chunk:
            state.mark_source_status(
                p, "scored" if p.name in passed_now else "skipped")
            acc.sources_processed += 1


def _fail_worker_error(
    img_path: Path,
    exc: Exception,
    state: PipelineState,
    acc: _IngestAccumulators,
    strict: bool,
) -> None:
    """Abort on disk-full or --strict; otherwise record the failed source."""
    if "disk full" in str(exc).lower():
        raise RuntimeError(
            f"{exc} The run cannot continue; fix the drive "
            f"and re-run with --resume."
        ) from exc
    if strict:
        raise RuntimeError(
            f"--strict: aborting due to worker error on {img_path}: {exc}"
        ) from exc
    logger.warning("Worker failed on %s: %s", img_path, exc)
    state.mark_source_status(img_path, "failed", str(exc))
    acc.sources_processed += 1


def _fail_extraction_error(
    img_path: Path,
    err: str,
    image_stage: Path | None,
    state: PipelineState,
    acc: _IngestAccumulators,
    strict: bool,
) -> None:
    """Record a worker-reported extraction failure and clean its staging."""
    if strict:
        raise RuntimeError(
            f"--strict: aborting due to error on {img_path}: {err}"
        )
    state.mark_source_status(img_path, "failed", err)
    acc.sources_processed += 1
    if image_stage and image_stage.exists():
        shutil.rmtree(image_stage, ignore_errors=True)


def _score_and_drop_staging(
    image_stage: Path | None,
    num_passed: int,
    model_ctx: _ScoringContext,
    scored_dir: Path,
    scores_csv: Path,
    img_path: Path,
    acc: _IngestAccumulators,
) -> int:
    """Score this image's tiles immediately, then drop the staging dir so
    peak disk is bounded to one image's tiles."""
    tiles_scored_this = 0
    if image_stage and num_passed > 0:
        tiles_scored_this, batch_records = _score_staged_tiles(
            model_ctx,
            image_stage,
            scored_dir,
            scores_csv,
            source_image=img_path,
        )
        acc.extend_records(batch_records)
        acc.tiles_passed += tiles_scored_this
        acc.count_tagged_names(batch_records["names"], batch_records["passed"])
    if image_stage and image_stage.exists():
        shutil.rmtree(image_stage, ignore_errors=True)
    return tiles_scored_this


def _handle_extraction_result(
    future,
    img_path: Path,
    state: PipelineState,
    model_ctx: _ScoringContext,
    scored_dir: Path,
    scores_csv: Path,
    acc: _IngestAccumulators,
    strict: bool,
) -> None:
    """Consume one extract worker future: aggregate stats, score staged
    tiles, drop the staging dir, and update source status."""
    try:
        image_stage, num_passed, err, per_scale = future.result()
    except RuntimeError:
        raise
    except Exception as exc:
        _fail_worker_error(img_path, exc, state, acc, strict)
        return

    # Aggregate per-scale tile statistics (both on failures
    # with partial stats and on success).
    for tag, (seen, passed) in per_scale.items():
        _acc = acc.scale_stats.setdefault(tag, [0, 0, 0])
        _acc[0] += seen
        _acc[1] += passed

    if err:
        _fail_extraction_error(img_path, err, image_stage, state, acc, strict)
        return

    # Tier 3.6: per-image pass-rate warning
    if num_passed == 0:
        logger.warning(
            "0 tiles passed signal filter for %s "
            "(image may be too small for --tile-size, all-blur, "
            "or all-sky)",
            img_path.name,
        )

    tiles_scored_this = _score_and_drop_staging(
        image_stage, num_passed, model_ctx, scored_dir, scores_csv, img_path, acc
    )
    state.mark_source_status(
        img_path,
        "scored" if tiles_scored_this > 0 else "skipped",
    )
    acc.sources_processed += 1


def _process_staged_sources(
    state: PipelineState,
    sources_to_do: list[Path],
    stage_dir: Path,
    scored_dir: Path,
    scores_csv: Path,
    tile_size: int,
    multiscale: bool,
    strict: bool,
    workers: int,
    model_ctx: _ScoringContext,
    acc: _IngestAccumulators,
) -> None:
    """Extract + score one image at a time via a worker pool.

    Phase 1+2 fused: extract one image, score it, delete staging, repeat.
    This is Pass 2.1 (per-image streaming) + Pass 2.2 (no global raw_tiles).
    """
    # ProcessPoolExecutor bypasses the GIL so signal-metric work
    # (numpy ops on 512x512x3 arrays) actually parallelizes across cores.
    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        future_to_img = {
            executor.submit(
                extract_tiles_to_staging,
                img_path,
                tile_size,
                stage_dir,
                multiscale,
                strict,
            ): img_path
            for img_path in sources_to_do
        }
        for future in tqdm(
            as_completed(future_to_img),
            total=len(future_to_img),
            desc="Extracting tiles",
        ):
            _handle_extraction_result(
                future, future_to_img[future], state, model_ctx,
                scored_dir, scores_csv, acc, strict,
            )


# ponytail: 16 params mirror the CLI surface 1:1 (explicit > hidden config
# object). Bundle into an IngestConfig dataclass if the count grows further.
def run_ingest(
    state: PipelineState,
    workspace: Path,
    input_dir: Path,
    tile_size: int,
    threshold: float,
    clipiqa_threshold: float,
    model_path: Path,
    workers: int,
    batch_size: int,
    multiscale: bool,
    resume: bool,
    dry_run: bool = False,
    strict: bool = False,
    calibrate: bool = True,
    io_throttle_sec: float = 0.0,
    iqa_gates: list[tuple[str, float]] | None = None,
) -> tuple[int, int, int]:
    """Run the full ingest pipeline: signal filter -> ICNet score.

    Tile extraction runs in a ProcessPool (CPU-bound signal metrics) and
    tiles are scored by ICNet on the GPU as soon as they land in the
    ``scored/`` directory. The intermediate PNG staging uses a per-image
    subfolder that is removed once the image's tiles are scored, so peak
    disk usage is bounded by one image's worth of tiles (Pass 2.1 + 2.2:
    per-image streaming, no global ``raw_tiles/`` pile-up).

    Args:
        state: Pipeline state tracker.
        workspace: Scratch workspace directory.
        input_dir: Source image folder.
        tile_size: Tile dimension in pixels.
        threshold: Minimum ICNet complexity score.
        clipiqa_threshold: Legacy single-gate alias; use ``iqa_gates``.
            0.0 = disabled.
        model_path: Path to ICNet weights.
        workers: CPU worker count for tile extraction.
        batch_size: GPU batch size for ICNet scoring.
        multiscale: Enable multi-scale tiling.
        resume: Skip already-processed sources.
        dry_run: Validate only, no writes.
        strict: Abort pipeline on the first unreadable/corrupt image.
        calibrate: Apply calibration curve to ICNet scores.
        io_throttle_sec: Seconds to sleep between disk writes (auto-detects USB).
        iqa_gates: Extra pyiqa perceptual gates [(metric_name, threshold)],
            e.g. [("topiq_nr", 0.45), ("qrealign-mini", 0.4)]. Stored order
            = cascade order (cheapest first). Threshold semantics follow
            the metric's own direction (lower_better respected).
            Requires the ``iqa`` extra: pip install -e ".[iqa]".

    Returns:
        (sources_processed, tiles_scored, tiles_passed) for summary stats.
    """

    io_throttle = recommend_io_throttle(workspace, io_throttle_sec)
    # Per-image staging dir; replaced the flat `raw_tiles/` layout in v3.0
    # so disk peaks at one image's tiles, not the full dataset.
    stage_dir = workspace / "stage"
    scored_dir = workspace / "scored"
    scores_csv = workspace / "scores" / "ingest_scores.csv"

    if not dry_run:
        stage_dir.mkdir(parents=True, exist_ok=True)
        scored_dir.mkdir(parents=True, exist_ok=True)
        scores_csv.parent.mkdir(parents=True, exist_ok=True)

    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
    all_images = [p for p in input_dir.rglob("*") if p.suffix.lower() in valid_exts]
    _warn_on_jpeg_sources(all_images)

    sources_to_do = _collect_sources(state, all_images, resume)

    logger.info("Ingesting %d source images (signal filter)...", len(sources_to_do))

    # Set up ICNet model once for streaming scoring. Skip for dry-run.
    effective_batch_size = batch_size if batch_size else recommend_batch_size(tile_size)
    model_ctx = _build_scoring_context(
        threshold=threshold,
        model_path=model_path,
        batch_size=effective_batch_size,
        tile_size=tile_size,
        io_throttle=io_throttle,
        calibrate=calibrate,
        clipiqa_threshold=clipiqa_threshold,
        iqa_gates=iqa_gates,
    ) if not dry_run else None

    # Tier 3.x accumulators (histogram, threshold audit, outliers).
    # Populated incrementally across the streaming loop.
    if not dry_run:
        _init_score_csv(scores_csv, [g[0] for g in build_gate_list(iqa_gates, clipiqa_threshold)])
    acc = _IngestAccumulators()

    if not dry_run:
        assert model_ctx is not None
        flat_sources, pool_sources = _split_flat_sources(sources_to_do, tile_size)
        _score_flat_sources(
            state, flat_sources, effective_batch_size, model_ctx,
            scored_dir, scores_csv, tile_size, acc,
        )
        logger.info(
            "Flat single-tile inputs: %d (batch-scored); multi-tile sources: %d",
            len(flat_sources), len(pool_sources),
        )
        _process_staged_sources(
            state, pool_sources, stage_dir, scored_dir, scores_csv,
            tile_size, multiscale, strict, workers, model_ctx, acc,
        )
    else:
        # Dry-run: still walk the source list to count, no real work
        acc.sources_processed = len(sources_to_do)

    # Tier 3.1 / 3.3 / 3.5: post-run artifacts.
    if acc.raw and not dry_run:
        _write_score_artifacts(
            scores_csv=scores_csv,
            scored_dir=scored_dir,
            raw=acc.raw,
            cal=acc.cal,
            names=acc.names,
            paths=acc.paths,
            tile_size=tile_size,
            threshold=threshold,
            calibrate=calibrate,
            scale_stats=acc.scale_stats,
            gate_specs=build_gate_list(iqa_gates, clipiqa_threshold),
        )

    # Remove the empty stage dir if no per-image subfolders left
    if stage_dir.exists() and not any(stage_dir.iterdir()):
        try:
            stage_dir.rmdir()
        except OSError:
            pass

    if clipiqa_threshold > 0:
        logger.info("ICNet + CLIP-IQA scoring complete: %d/%d tiles passed (clipiqa >= %.2f)", acc.tiles_passed, len(acc.raw), clipiqa_threshold)
    else:
        logger.info("ICNet scoring complete: %d/%d tiles passed.", acc.tiles_passed, len(acc.raw))
    return acc.sources_processed, len(acc.raw), acc.tiles_passed


class _ScoringContext:
    """Holds the loaded ICNet model and scoring parameters.

    Created once at the start of ``run_ingest`` (Pass 2.1) and reused
    for every per-image staging batch.
    """

    __slots__ = (
        "model",
        "device",
        "use_half",
        "mean",
        "std",
        "threshold",
        "tile_size",
        "calibrate",
        "writer",
        "clipiqa_model",
        "clipiqa_threshold",
        "batch_size",
        "io_throttle",
        "iqa_gates",
    )

    def __init__(self, model, device, use_half, mean, std, threshold,
                 tile_size, calibrate, clipiqa_model=None, clipiqa_threshold=0.0,
                 batch_size=32, io_throttle=0.0, iqa_gates=None):
        self.model = model
        self.device = device
        self.use_half = use_half
        self.mean = mean
        self.std = std
        self.threshold = threshold
        self.tile_size = tile_size
        self.calibrate = calibrate
        self.writer: BufferedTileWriter | None = None
        self.clipiqa_model = clipiqa_model
        self.clipiqa_threshold = clipiqa_threshold
        # Perceptual tier: list of dicts (name, model, threshold, lower_better).
        # Gates run in cascade order; the legacy clipiqa slot auto-registers
        # as the first gate for backward compatibility.
        gates = list(iqa_gates or [])
        if clipiqa_model is not None and clipiqa_threshold and clipiqa_threshold > 0:
            gates.insert(0, {
                "name": "clipiqa", "model": clipiqa_model,
                "threshold": clipiqa_threshold, "lower_better": False,
            })
        self.iqa_gates = gates
        self.batch_size = batch_size
        self.io_throttle = io_throttle


def _build_scoring_context(
    threshold: float,
    model_path: Path,
    batch_size: int,
    tile_size: int,
    io_throttle: float,
    calibrate: bool,
    clipiqa_threshold: float = 0.0,
    iqa_gates: list[tuple[str, float]] | None = None,
) -> _ScoringContext:
    """Build the ICNet scoring context once for the streaming ingest loop.

    The returned context is reused for every per-image batch. The model
    is moved to the resolved device (CUDA / ROCm / XPU / MPS / DirectML /
    CPU) and cast to FP16 on real accelerators for throughput.
    """
    from ..models.icnet import ICNet
    from ..resources import resolve_device
    from ..resources.icnet_calibration import (
        calibration_status_label,
        suggested_threshold,
    )

    if not calibrate:
        logger.info(
            "Score calibration disabled (--no-calibrate); raw ICNet scores "
            "will be used for the threshold comparison."
        )
    elif tile_size != 512:
        r2_label = calibration_status_label(tile_size)
        logger.info(
            "Tile size %dpx is non-native; using %s calibration. "
            "Suggested --threshold is %.2f (passed %.2f).",
            tile_size,
            r2_label,
            suggested_threshold(tile_size),
            threshold,
        )

    device = resolve_device("auto")
    use_half = device in ("cuda", "xpu")

    model = ICNet(is_pretrain=False, size1=tile_size, size2=tile_size // 2)
    model.load_state_dict(
        torch.load(str(model_path), map_location=device, weights_only=True)
    )
    model.to(device).eval()
    if use_half:
        model.half()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    if use_half:
        mean = mean.half()
        std = std.half()

    # Unified perceptual tier: legacy clipiqa + --iqa-gate list, loaded in
    # cascade order; each gate skipped with a warning when unavailable.
    loaded_gates = []
    for name, thr in build_gate_list(iqa_gates, clipiqa_threshold):
        metric, lower_better = _load_iqa_metric(name, device)
        loaded_gates.append(
            {"name": name, "model": metric, "threshold": thr, "lower_better": lower_better}
        )
        logger.info(
            "IQA gate %s: threshold=%s (%s-better)",
            name, thr, "lower" if lower_better else "higher",
        )

    return _ScoringContext(
        model=model,
        device=device,
        use_half=use_half,
        mean=mean,
        std=std,
        threshold=threshold,
        tile_size=tile_size,
        calibrate=calibrate,
        iqa_gates=loaded_gates,
        batch_size=batch_size,
        io_throttle=io_throttle,
    )


def _init_score_csv(scores_csv: Path, gate_names: list[str]) -> None:
    """Write the header row to the scores CSV. Idempotent — truncates
    the file if it already exists."""
    scores_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(scores_csv, "w", newline="") as csv_f:
        csv.writer(csv_f).writerow(
            ["tile_name", "complexity_score", "score_calibrated",
             "calibration_outlier", "source", "source_image"]
            + [f"iqa_{g}" for g in gate_names]
        )


def _empty_record() -> dict[str, list]:
    return {"raw": [], "cal": [], "names": [], "paths": [], "passed": []}


def _infer_icnet_scores(
    ctx: _ScoringContext, items: list[tuple[Path, "np.ndarray"]]
) -> "tuple[np.ndarray | None, torch.Tensor | None]":
    """Run the ICNet pass over a stacked batch. Returns
    ``(scores, stacked)`` — the unnormalized stacked tensor is reused by
    the perceptual gate cascade; ``(None, None)`` on failure."""
    try:
        batch_imgs = [rgb for _, rgb in items]
        stacked = (
            torch.stack([torch.from_numpy(img) for img in batch_imgs])
            .to(ctx.device)
            .permute(0, 3, 1, 2)
        )
        tensors = stacked.half() if ctx.use_half else stacked.float()
        tensors = (tensors / 255.0 - ctx.mean) / ctx.std

        with torch.no_grad():
            return (
                ctx.model(tensors)[0].flatten().cpu().float().numpy(),
                stacked,
            )
    except Exception as exc:
        logger.warning("Batch scoring failed: %s", exc)
        return None, None


def _write_tile_row(
    writer_csv,
    gate_names: list[str],
    gate_scores: dict[str, list],
    i: int,
    t: Path,
    source_image: Path | None,
    sc_raw: float,
    sc_cal: float,
    outlier: bool,
) -> None:
    """Append one tile's score row to the ingest scores CSV."""
    writer_csv.writerow(
        [
            t.name,
            f"{sc_raw:.6f}",
            f"{sc_cal:.6f}",
            "1" if outlier else "0",
            str(t),
            str(source_image) if source_image else "",
        ]
        + [f"{gate_scores[g][i]:.6f}" for g in gate_names]
    )


def _score_batch(
    ctx: _ScoringContext,
    items: list[tuple[Path, "np.ndarray"]],  # noqa: F821
    scores_csv: Path,
    source_image: Path | None = None,
) -> tuple[int, dict[str, list]]:
    """Score a single batch of (tile_path, rgb_array) and stream results.

    Returns ``(tiles_passed, record_dict)`` where ``record_dict`` has keys
    ``raw``, ``cal``, ``names``, ``paths`` for the post-run artifacts.
    """
    from ..resources.icnet_calibration import apply_calibration

    record = _empty_record()
    if not items:
        return 0, record

    scores, stacked = _infer_icnet_scores(ctx, items)
    if scores is None or stacked is None:
        return 0, record

    # Perceptual tier: gates run in cascade order on granular-tile inputs;
    # a tile that fails a gate is masked out of the later (more expensive)
    # gates' batches.
    all_alive, gate_scores = run_gate_cascade(
        ctx.iqa_gates, stacked, len(items)
    )
    gate_names = list(gate_scores.keys())

    tiles_passed = 0
    with open(scores_csv, "a", newline="") as csv_f:
        writer_csv = csv.writer(csv_f)
        for i, ((t, rgb_arr), sc_raw) in enumerate(zip(items, scores)):
            sc_raw = float(sc_raw)
            sc_cal = (
                apply_calibration(sc_raw, ctx.tile_size)
                if ctx.calibrate
                else sc_raw
            )
            outlier = abs(sc_raw - sc_cal) > 0.10

            # ICNet gate
            icnet_pass = sc_cal >= ctx.threshold
            iqa_ok = i in all_alive

            if icnet_pass and iqa_ok:
                if ctx.writer is not None:
                    ctx.writer.write(t.name, rgb_arr)
                tiles_passed += 1
            _write_tile_row(
                writer_csv, gate_names, gate_scores, i, t,
                source_image, sc_raw, sc_cal, outlier,
            )
            record["raw"].append(sc_raw)
            record["cal"].append(sc_cal)
            record["names"].append(t.name)
            record["paths"].append(str(t))
            record["passed"].append(bool(icnet_pass and iqa_ok))
    return tiles_passed, record


def _score_staged_tiles(
    ctx: _ScoringContext,
    image_stage: Path,
    scored_dir: Path,
    scores_csv: Path,
    source_image: Path | None = None,
) -> tuple[int, dict[str, list]]:
    """Score every PNG in ``image_stage`` (Pass 2.1 streaming).

    The caller is expected to delete ``image_stage`` after this returns.
    """
    from ..io import BufferedTileWriter

    tile_paths = sorted(image_stage.glob("*.png"))
    if not tile_paths:
        return 0, _empty_record()

    tiles_passed_total = 0
    record = _empty_record()
    batch_size = ctx.batch_size

    with BufferedTileWriter(
        scored_dir, throttle_sec=ctx.io_throttle, buffer_size=64
    ) as writer:
        ctx.writer = writer
        for i in range(0, len(tile_paths), batch_size):
            chunk = tile_paths[i : i + batch_size]
            tp, rec = _score_batch(ctx, _load_batch_items(chunk), scores_csv, source_image=source_image)
            tiles_passed_total += tp
            for key in ("raw", "cal", "names", "paths", "passed"):
                record[key].extend(rec[key])
    ctx.writer = None
    return tiles_passed_total, record


def _write_scale_stats(
    scores_csv: Path, scale_stats: dict[str, list[int]] | None
) -> None:
    """Per-scale pass-rate stats: is each multiscale scale earning its
    compute? (e.g. 0.25x tiles often fail the complexity gate.)"""
    if not scale_stats:
        return
    scale_path = scores_csv.parent / "scale_pass_rates.txt"
    with open(scale_path, "w") as f:
        f.write("# per-scale tile statistics\n")
        f.write("# tag    seen  signal_passed  icnet_passed\n\n")
        for tag, (seen, sig, icn) in sorted(scale_stats.items()):
            rate = sig / seen if seen else 0.0
            f.write(
                f"  {tag}  {seen:6d}  {sig:6d}  {icn:6d}"
                f"  ({rate:5.1%} signal)\n"
            )
    logger.info("Wrote per-scale stats to %s", scale_path)


def _write_score_artifacts(
    scores_csv: Path,
    scored_dir: Path,
    raw: list[float],
    cal: list[float],
    names: list[str],
    paths: list[str],
    tile_size: int,
    threshold: float,
    calibrate: bool,
    scale_stats: dict[str, list[int]] | None = None,
    gate_specs: list[tuple[str, float]] | None = None,
) -> None:
    """Tier 3.1 / 3.3 / 3.5: post-run summary artifacts.

    Writes the score histogram (text + optional PNG), the threshold
    audit file, and the top-100 calibration outliers CSV.
    """
    # ---- Tier 3.1: score histogram ----
    bins = [0] * 20
    for s in cal:
        idx = min(19, max(0, int(s * 20)))
        bins[idx] += 1
    n_total = len(cal)
    n_pass = sum(1 for s in cal if s >= threshold)

    _write_score_histogram(scores_csv, threshold, bins, n_total, n_pass)
    _write_threshold_audit(
        scored_dir, tile_size, threshold, calibrate, gate_specs, n_total, n_pass
    )
    _write_scale_stats(scores_csv, scale_stats)
    _write_calibration_outliers(scores_csv, raw, cal, names, paths)


def _write_score_histogram(
    scores_csv: Path,
    threshold: float,
    bins: list[int],
    n_total: int,
    n_pass: int,
) -> None:
    """Tier 3.1: score histogram (text + optional matplotlib PNG)."""
    hist_path = scores_csv.parent / "histogram.txt"
    with open(hist_path, "w") as f:
        f.write("# complexity score histogram (score_calibrated)\n")
        f.write(f"# total tiles: {n_total}\n")
        f.write(
            f"# tiles passing threshold ({threshold:.3f}): {n_pass}\n"
        )
        f.write(f"# tiles rejected: {n_total - n_pass}\n")
        f.write("# bin_width: 0.05\n\n")
        f.write("bin_start  bin_end  count  bar\n")
        for i, count in enumerate(bins):
            lo = i * 0.05
            hi = (i + 1) * 0.05
            bar = "#" * min(60, int(count / max(1, n_total / 60)))
            marker = (
                " <-- threshold" if threshold >= lo and threshold < hi else ""
            )
            f.write(
                f"  {lo:.2f}     {hi:.2f}  {int(count):5d}  {bar}{marker}\n"
            )
    logger.info("Wrote score histogram to %s", hist_path)

    # Optional PNG plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        centers = [i * 0.05 + 0.025 for i in range(20)]
        ax.bar(centers, bins, width=0.045, color="#4F46E5", edgecolor="white")
        ax.axvline(
            threshold, color="#EF4444", linestyle="--",
            label=f"threshold = {threshold:.3f}",
        )
        ax.set_xlabel("Calibrated complexity score")
        ax.set_ylabel("Tile count")
        ax.set_title(f"LUCID score distribution ({n_total} tiles)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        png_path = scores_csv.parent / "histogram.png"
        fig.tight_layout()
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
        logger.info("Wrote score histogram PNG to %s", png_path)
    except ImportError:
        pass  # matplotlib is optional


def _write_threshold_audit(
    scored_dir: Path,
    tile_size: int,
    threshold: float,
    calibrate: bool,
    gate_specs: list[tuple[str, float]] | None,
    n_total: int,
    n_pass: int,
) -> None:
    """Tier 3.3: threshold audit file."""
    from lucid.resources.icnet_calibration import (
        calibration_r_squared,
        suggested_threshold,
    )

    threshold_path = scored_dir / "threshold_used.txt"
    with open(threshold_path, "w") as f:
        f.write(f"tile_size: {tile_size}\n")
        f.write(f"threshold_used: {threshold:.6f}\n")
        f.write(f"suggested_threshold: {suggested_threshold(tile_size):.6f}\n")
        f.write(
            f"calibration_r_squared: {calibration_r_squared(tile_size):.4f}\n"
        )
        f.write(f"calibration_enabled: {calibrate}\n")
        for gname, gthr in (gate_specs or []):
            f.write(f"iqa_gate_{gname}: on (thr={gthr:.4f})\n")
        f.write(f"tiles_scored: {n_total}\n")
        f.write(f"tiles_passing: {n_pass}\n")
        f.write(f"tiles_rejected: {n_total - n_pass}\n")
    logger.info("Wrote threshold audit to %s", threshold_path)


def _write_calibration_outliers(
    scores_csv: Path,
    raw: list[float],
    cal: list[float],
    names: list[str],
    paths: list[str],
) -> None:
    """Tier 3.5: top-100 calibration outliers CSV."""
    outliers = [
        (abs(r - c), n, p, r, c)
        for n, p, r, c in zip(names, paths, raw, cal)
    ]
    outliers.sort(reverse=True)
    outlier_path = scores_csv.parent / "calibration_outliers.csv"
    with open(outlier_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "abs_error",
                "tile_name",
                "raw_score",
                "calibrated_score",
                "source",
            ]
        )
        for err, n, p, r, c in outliers[:100]:
            w.writerow(
                [f"{err:.4f}", n, f"{r:.6f}", f"{c:.6f}", p]
            )
    outlier_count = sum(1 for e, *_ in outliers if e > 0.10)
    if outlier_count:
        logger.info(
            "%d tiles are calibration outliers (|raw-cal| > 0.10); "
            "top 100 written to %s",
            outlier_count,
            outlier_path,
        )
