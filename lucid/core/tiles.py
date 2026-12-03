"""Tile/crop mechanics: scales, resampling, extraction worker."""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..io import write_tile_checked
from ..platform import set_process_priority
from .hashing import tile_digest
from .metrics import measure_all
from .validation import load_image_as_rgb

logger = logging.getLogger(__name__)


def _compute_scales(h_orig: int, w_orig: int, tile_size: int, multiscale: bool) -> list[float]:
    """Compute scale factors for multi-scale tiling."""
    scales = [1.0]
    if multiscale:
        scales.extend([0.75, 0.5, 0.25])
        min_dim = min(h_orig, w_orig)
        if min_dim > tile_size:
            scales.append(tile_size / min_dim)
    return sorted({s for s in scales if s > 0}, reverse=True)


def _resample(arr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Downscale with Pillow BICUBIC — the same kernel as the >8192px
    path in ``validation.py`` (and the MATLAB/benchmark convention).
    A single kernel across the pipeline; no second overshoot profile."""
    im = Image.fromarray(arr)
    return np.array(im.resize((new_w, new_h), Image.Resampling.BICUBIC), dtype=np.uint8)

def _extract_scale_tiles(
    tile_img: "np.ndarray",
    name_base: str,
    tile_size: int,
    image_stage: Path,
    seen_hashes: set[int],
) -> tuple[int, int, int]:
    """Cut one scale's grid of tiles and write signal-passing ones to
    staging. Returns ``(seen, signal_passed, duplicates_dropped)`` where
    ``seen`` counts every tile cut from the grid."""
    th, tw, _ = tile_img.shape
    seen = signal_passed = dup_dropped = 0
    for y in range(th // tile_size):
        for x in range(tw // tile_size):
            tile = tile_img[
                y * tile_size : (y + 1) * tile_size,
                x * tile_size : (x + 1) * tile_size,
            ]
            seen += 1
            gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)

            metrics, passes = measure_all(gray)
            if not passes:
                continue

            # Tier 2.3: drop pixel-identical boundary tiles
            h_digest = tile_digest(tile)
            if h_digest in seen_hashes:
                dup_dropped += 1
                continue
            seen_hashes.add(h_digest)

            tile_name = f"{name_base}_t{y}_{x}.png"
            write_tile_checked(
                image_stage / tile_name,
                tile,  # RGB in, BGR conversion handled inside
            )
            signal_passed += 1
    return seen, signal_passed, dup_dropped


def extract_tiles_to_staging(
    img_path: Path,
    tile_size: int,
    stage_root: Path,
    multiscale: bool = False,
    strict: bool = False,
) -> tuple[Path | None, int, str | None, dict[str, tuple[int, int]]]:
    """Extract tiles from a single image into a per-image staging subfolder.

    Returns:
        (image_stage_dir, num_passed, error). The dir is removed by the
        caller once that image's tiles have been scored.
    """

    set_process_priority()

    img_np = load_image_as_rgb(img_path)
    if img_np is None:
        return None, 0, f"Could not load image: {img_path.name}", {}

    h, w, _ = img_np.shape
    scales = _compute_scales(h, w, tile_size, multiscale)

    image_stage = stage_root / img_path.stem
    image_stage.mkdir(parents=True, exist_ok=True)

    total_passed = 0
    seen_hashes: set[int] = set()
    dup_count = 0
    scale_stats: dict[str, tuple[int, int]] = {}
    for scale in scales:
        tag = f"s{int(scale * 100):03d}"
        # Scales come from the literal set (1.0, 0.75, 0.5, 0.25); >= 1.0
        # identifies the native-resolution pass without float == (S1244).
        tile_img = (
            img_np
            if scale >= 1.0
            else _resample(img_np, int(w * scale), int(h * scale))
        )
        name_base = f"{img_path.stem}_{tag}"

        seen, signal_passed, dup_dropped = _extract_scale_tiles(
            tile_img, name_base, tile_size, image_stage, seen_hashes
        )
        dup_count += dup_dropped
        total_passed += signal_passed
        scale_stats[tag] = (seen, signal_passed)

    if dup_count:
        logger.debug(
            "Dropped %d exact-byte duplicate tiles from %s",
            dup_count,
            img_path.name,
        )

    if strict and total_passed == 0 and h >= tile_size and w >= tile_size:
        # strict mode: surface the failure
        return image_stage, 0, f"0 tiles passed signal filter for {img_path.name}", scale_stats

    return image_stage, total_passed, None, scale_stats


def is_single_tile(path: Path, tile_size: int) -> bool:
    """True when the image yields exactly one tile: the (0,0) crop covers it
    entirely. Such inputs skip staging and score in cross-image batches
    (100k pre-tiled inputs used to crawl at ~17 t/s on per-image roundtrips)."""
    try:
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        return False
    return w >= tile_size and h >= tile_size and w < 2 * tile_size and h < 2 * tile_size


def _load_batch_items(
    batch_tiles: list[Path],
) -> list[tuple[Path, np.ndarray]]:
    """Decode a list of PNG paths to BGR→RGB numpy arrays.

    Skips and logs any tile that fails to decode. Returned list is empty
    if every tile in the batch was unreadable.
    """
    items: list[tuple[Path, np.ndarray]] = []
    for t in batch_tiles:
        arr = cv2.imread(str(t), cv2.IMREAD_COLOR)
        if arr is None:
            logger.warning("Could not read tile %s, skipping", t)
            continue
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        items.append((t, rgb))
    return items

