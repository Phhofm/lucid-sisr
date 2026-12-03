"""Unified pipeline orchestrator - runs all stages in sequence."""
from __future__ import annotations

import dataclasses
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Literal

import torch

from lucid.core import dedupe, filtering, finalize
from lucid.models import ensure_model_downloaded
from lucid.resources import (
    detect_accelerator,
    estimate_disk_need_gb,
    get_disk_free_gb,
    recommend_batch_size,
)
from lucid.state import PipelineState

logger = logging.getLogger(__name__)

PNG_GLOB = "*.png"


def _load_seed_pool(path: Path):
    """Load a precomputed embedding pool (N, 512) used to exclude tiles
    from a previous dataset generation."""
    import numpy as np
    import torch

    return torch.from_numpy(np.load(path)).float()

# Auto --threshold floor: below ~0.30 calibrated complexity a tile is
# junk (flat/sky/defocus) in every domain tested; above it, selection
# semantics are the user's call (complexity, not artifact-free-ness).
JUNK_FLOOR = 0.30


def _announce_device(accelerator: str) -> None:
    """Detect and announce the compute device. The probe covers CUDA, AMD
    ROCm (via torch.version.hip), Intel XPU (via torch.xpu), Apple MPS, and
    DirectML on Windows."""
    if accelerator == "CPU":
        logger.info("Compute device: CPU (no GPU accelerator detected).")
        return
    name = None
    if accelerator.startswith(("ROCm", "CUDA")):
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "AMD GPU" if accelerator.startswith("ROCm") else "NVIDIA GPU"
    if name:
        logger.info("Compute device: %s — %s", accelerator, name)
    else:
        logger.info("Compute device: %s", accelerator)


def _adjust_for_cpu(accelerator: str, batch_size: int) -> int:
    """CPU-only warning and safety adjustments."""
    if accelerator != "CPU":
        return batch_size
    logger.warning(
        "No GPU detected. Processing will be slow. "
        "Consider using a GPU or reducing --batch to 2-4."
    )
    torch.set_num_threads(1)
    if batch_size <= 0:
        return 2
    return min(batch_size, 4)


def _validate_run(
    input_dir: Path, workspace: Path, resume: bool, dry_run: bool
) -> None:
    """Validate the input directory, resume state, and disk headroom."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Resume: auto-detect existing workspace state DB
    if resume:
        state_db = workspace / ".lucid" / "lucid_state.db"
        if not state_db.exists():
            raise RuntimeError(
                f"Resume requested but no state database found at {state_db}. "
                f"Pass --workspace <path> to the previous workspace directory."
            )

    # Disk space check — derive need from the real input bytes
    if not dry_run:
        valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
        input_bytes = sum(
            p.stat().st_size for p in input_dir.rglob("*") if p.suffix.lower() in valid_exts
        )
        estimated_gb = estimate_disk_need_gb(input_bytes)
        check_path = workspace.parent
        free_gb = get_disk_free_gb(check_path)
        if free_gb < estimated_gb:
            raise RuntimeError(
                f"Estimated need ~{estimated_gb:.1f} GB but only {free_gb:.1f} GB free on {check_path}. "
                f"Free space or use --workspace on a larger drive."
            )


def _rmtree_with_log(path: Path, png_glob: str, message: str) -> None:
    """Count PNGs under ``path``, remove it, and log how many tiles went."""
    if not path.exists():
        return
    n_freed = sum(1 for _ in path.rglob(png_glob))
    shutil.rmtree(path, ignore_errors=True)
    if n_freed:
        logger.info(message, n_freed)


def _cleanup_ingest_scratch(workspace: Path) -> None:
    """Tier 1.1: discard the per-image stage/ dir. The streaming
    ingest (v3.0) writes tiles to a per-image subfolder of
    stage/ that is normally removed as soon as that image is
    scored. We clean up any leftover subfolders here (e.g. on
    a crash mid-image, or on a workspace that was started by
    an older non-streaming version)."""
    _rmtree_with_log(
        workspace / "stage", PNG_GLOB,
        "Cleaned up stage/ (%d intermediate tiles removed).",
    )
    # Backward compat: legacy raw_tiles/ from old workspaces
    _rmtree_with_log(
        workspace / "raw_tiles", PNG_GLOB,
        "Cleaned up legacy raw_tiles/ (%d tiles).",
    )


@dataclasses.dataclass
class _StageParams:
    """Shared stage configuration, mirroring the CLI options (run_pipeline
    resolves it once and every stage helper reads from it)."""

    input_dir: Path
    tile_size: int
    threshold: float
    clipiqa_threshold: float
    dedupe_threshold: float
    batch_size: int
    workers: int
    multiscale: bool
    io_throttle_sec: float
    strict: bool
    calibrate: bool
    trim_bottom: int
    iqa_gates: list[tuple[str, float]] | None
    simple_names: bool
    seed_pool: Path | None
    model_path: Path


def _run_ingest_stage(
    stats: dict[str, int],
    workspace: Path,
    dry_run: bool,
    resume: bool,
    p: _StageParams,
) -> None:
    """Ingest stage: signal filter + ICNet/IQA scoring into scored/."""
    # Filtering gates for this run; recorded per run so a later
    # --resume cannot silently mix two gate configurations.
    gate_config = {
        "tile_size": p.tile_size,
        "threshold": p.threshold,
        "clipiqa_threshold": p.clipiqa_threshold,
        "iqa_gates": p.iqa_gates,
        "simple_names": p.simple_names,
        "seed_pool": str(p.seed_pool) if p.seed_pool else None,
        "dedupe_threshold": p.dedupe_threshold,
        "trim_bottom": p.trim_bottom,
        "multiscale": p.multiscale,
        "calibrate": p.calibrate,
    }
    state = PipelineState(workspace)
    state.connect()
    try:
        if resume:
            state.check_run_config(gate_config)
        state.record_run_config(gate_config)
        sources, scored, passed = filtering.run_ingest(
            state=state,
            workspace=workspace,
            input_dir=p.input_dir,
            tile_size=p.tile_size,
            threshold=p.threshold,
            clipiqa_threshold=p.clipiqa_threshold,
            iqa_gates=p.iqa_gates,
            model_path=p.model_path,
            workers=p.workers,
            batch_size=p.batch_size,
            multiscale=p.multiscale,
            resume=resume,
            dry_run=dry_run,
            strict=p.strict,
            calibrate=p.calibrate,
            io_throttle_sec=p.io_throttle_sec,
        )
        stats["sources_processed"] = sources
        stats["tiles_scored"] = scored
        stats["tiles_passed"] = passed
    finally:
        state.close()

    if not dry_run:
        _cleanup_ingest_scratch(workspace)


def _resolve_tile_input(workspace: Path) -> Path:
    """Tile source for dedupe/finalize: scored/, or legacy raw_tiles/ from
    older workspaces."""
    tile_input = workspace / "scored"
    if not tile_input.exists():
        tile_input = workspace / "raw_tiles"
    return tile_input


def _run_dedupe_stage(
    stats: dict[str, int],
    workspace: Path,
    dry_run: bool,
    dedupe_threshold: float,
    batch_size: int,
    io_throttle_sec: float,
    trim_bottom: int,
    seed_pool: Path | None,
) -> None:
    """Dedupe stage: embedding-similarity audit over scored/."""
    tile_input = _resolve_tile_input(workspace)
    if tile_input.exists():
        seed_emb = _load_seed_pool(seed_pool) if seed_pool else None
        kept, removed = dedupe.run_dedupe(
            input_dir=tile_input,
            threshold=dedupe_threshold,
            batch_size=batch_size,
            io_throttle=io_throttle_sec,
            scores_csv=workspace / "scores" / "ingest_scores.csv",
            trim_bottom=trim_bottom,
            seed_embeddings=seed_emb,
        )
        stats["tiles_kept"] = kept
        logger.info("Dedupe: kept %d, removed %d", kept, removed)

    # Tier 1.1: discard scored/redundant/ — these are the dedupe
    # rejects, no longer needed once the unique set has been kept.
    if not dry_run:
        redundant_dir = workspace / "scored" / "redundant"
        if redundant_dir.exists():
            n_freed = sum(1 for _ in redundant_dir.glob(PNG_GLOB))
            shutil.rmtree(redundant_dir)
            if n_freed:
                logger.info(
                    "Cleaned up scored/redundant/ (%d duplicates removed).",
                    n_freed,
                )


def _run_finalize_stage(
    stats: dict[str, int],
    workspace: Path,
    output_dir: Path,
    dry_run: bool,
    input_name: str,
    simple_names: bool,
) -> None:
    """Finalize stage: sequential naming + lineage CSV into output_dir."""
    tile_input = _resolve_tile_input(workspace)
    if tile_input.exists():
        finalized = finalize.run_finalize(
            input_dir=tile_input,
            output_dir=output_dir,
            move=True,
            dry_run=dry_run,
            dataset_tag=input_name,
            simple_names=simple_names,
        )
        stats["tiles_kept"] = finalized


def _write_run_manifest(
    output_dir: Path,
    p: _StageParams,
    stage: str,
    stats: dict[str, int],
) -> None:
    """Provenance manifest: the full gate configuration + counts next to
    master_lineage.csv, so a dataset can always be traced to its run."""
    import lucid

    manifest = {
        "lucid_version": lucid.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_dir": str(p.input_dir),
        "tile_size": p.tile_size,
        "threshold": p.threshold,
        "clipiqa_threshold": p.clipiqa_threshold,
        "iqa_gates": p.iqa_gates,
        "simple_names": p.simple_names,
        "seed_pool": str(p.seed_pool) if p.seed_pool else None,
        "dedupe_threshold": p.dedupe_threshold,
        "trim_bottom": p.trim_bottom,
        "multiscale": p.multiscale,
        "calibrate": p.calibrate,
        "strict": p.strict,
        "stage": stage,
        "stats": stats,
    }
    manifest_path = output_dir / "run_config.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    logger.info("Wrote run manifest to %s", manifest_path)


def run_pipeline(
    input_dir: Path,
    output_dir: Path,
    workspace: Path | None,
    model_path: Path | None,
    tile_size: int,
    threshold: float | None,
    clipiqa_threshold: float,
    dedupe_threshold: float,
    batch_size: int,
    workers: int,
    max_vram_gb: float,
    multiscale: bool,
    io_throttle_sec: float,
    strict: bool,
    resume: bool,
    stage: Literal["all", "ingest", "dedupe", "finalize"],
    dry_run: bool,
    cleanup: bool = False,
    calibrate: bool = True,
    trim_bottom: int = 0,
    iqa_gates: list[tuple[str, float]] | None = None,
    simple_names: bool = False,
    seed_pool: Path | None = None,
) -> dict[str, int]:
    """Run the complete LUCID pipeline or a specific stage.

    Args:
        input_dir: Raw image input folder.
        output_dir: Final output folder for filtered tiles.
        workspace: Scratch workspace dir. Auto-creates inside output_dir if None.
        model_path: ICNet weight path; auto-downloads if None.
        tile_size: Tile dimension in pixels (default 512).
        threshold: Minimum ICNet complexity score. If ``None``, the value is
            auto-resolved from the shipped calibration table for the chosen
            ``tile_size`` (R^2 >= 0.94 across all supported sizes).
        clipiqa_threshold: Minimum CLIP-IQA score for artifact filtering.
            Removes ringing/haloring and low-quality tiles. 0.0 = disabled.
        dedupe_threshold: Cosine similarity threshold for deduping (default 0.96).
        batch_size: GPU batch size (0 = auto-detect from VRAM).
        workers: Number of parallel CPU workers for tile extraction.
        max_vram_gb: Cap VRAM usage in GB (0 = use all available).
        multiscale: Enable multi-scale tiling (1.0, 0.75, 0.5, 0.25).
        io_throttle_sec: Seconds to sleep between disk writes (auto-detects USB).
        strict: Abort on first corrupt image.
        resume: Resume a previous run from workspace state DB.
        stage: Run a specific stage only (all, ingest, dedupe, finalize).
        dry_run: Validate inputs and estimate disk usage without writing tiles.
        cleanup: Remove workspace directory after successful completion.
        calibrate: Apply calibration curve to ICNet scores.
        trim_bottom: Drop the lowest-complexity N% of tiles at the dedupe
            stage (0 = off). BHI finding: removing only the worst tiles
            beats keeping only the best. Applied via the scores CSV.

    Returns:
        dict with summary stats: sources_processed, tiles_scored, tiles_passed, tiles_kept.
    """
    stats: dict[str, int] = {
        "sources_processed": 0,
        "tiles_scored": 0,
        "tiles_passed": 0,
        "tiles_kept": 0,
    }

    # Resolve workspace path early (shared across all stages)
    if workspace is None:
        workspace = output_dir / f"lucid_workspace_{input_dir.name}"

    accelerator = detect_accelerator()
    _announce_device(accelerator)
    batch_size = _adjust_for_cpu(accelerator, batch_size)

    if model_path is None:
        model_path = ensure_model_downloaded()

    _validate_run(input_dir, workspace, resume, dry_run)

    # Resolve batch size (if not already clamped above)
    if batch_size <= 0:
        batch_size = recommend_batch_size(tile_size, max_vram_gb)

    # Validate tile size against the supported set, then auto-resolve
    # threshold if not given.
    from lucid.resources.icnet_calibration import (
        SUPPORTED_SIZES,
        suggested_threshold,
    )

    if tile_size not in SUPPORTED_SIZES:
        raise ValueError(
            f"tile_size={tile_size} is not in the supported set "
            f"{sorted(SUPPORTED_SIZES)}. Run `lucid-calibrate` to extend the range."
        )

    if threshold is None:
        # Junk floor, not a quality bar: 0.30 keeps ~99% of curated GT
        # (PSISRD val125 p1 = 0.303) while still dropping sky/flat/defocus.
        # Dataset shaping belongs to --trim-bottom / explicit --threshold.
        threshold = min(suggested_threshold(tile_size), JUNK_FLOOR)

    # Run stages
    stages = ["ingest", "dedupe", "finalize"] if stage == "all" else [stage]
    params = _StageParams(
        input_dir=input_dir,
        tile_size=tile_size,
        threshold=threshold,
        clipiqa_threshold=clipiqa_threshold,
        dedupe_threshold=dedupe_threshold,
        batch_size=batch_size,
        workers=workers,
        multiscale=multiscale,
        io_throttle_sec=io_throttle_sec,
        strict=strict,
        calibrate=calibrate,
        trim_bottom=trim_bottom,
        iqa_gates=iqa_gates,
        simple_names=simple_names,
        seed_pool=seed_pool,
        model_path=model_path,
    )

    for stg in stages:
        logger.info("=== Starting stage: %s ===", stg.upper())
        if stg == "ingest":
            _run_ingest_stage(stats, workspace, dry_run, resume, params)
        elif stg == "dedupe":
            _run_dedupe_stage(
                stats, workspace, dry_run, dedupe_threshold, batch_size,
                io_throttle_sec, trim_bottom, seed_pool,
            )
        elif stg == "finalize":
            _run_finalize_stage(
                stats, workspace, output_dir, dry_run, input_dir.name,
                simple_names,
            )

    # Cleanup workspace if requested and not dry-run
    if cleanup and not dry_run and workspace and workspace.exists():
        logger.info("Cleaning up workspace...")
        shutil.rmtree(workspace)

    # Summary
    logger.info("=== LUCID Pipeline Summary ===")
    logger.info("Sources processed: %d", stats["sources_processed"])
    logger.info("Tiles passed ICNet scoring: %d", stats["tiles_passed"])
    logger.info("Unique tiles finalized: %d", stats["tiles_kept"])

    if not dry_run:
        _write_run_manifest(output_dir, params, stage, stats)

    return stats
