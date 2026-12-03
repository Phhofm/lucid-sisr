"""Diverse (farthest-point) contact sheets for the published pd12m sets."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

V1 = Path("/media/phhofm/SSD/pd12m_v1")
V1_SRC = V1 / "pd12m_train_full"
V1_POOL = V1 / "v1_pool.npy"
V2 = Path("/media/phhofm/SSD/pd12m_v2")
V2_SRC = Path("/media/phhofm/SSD/lucid_v2_final/_stage")
V2_POOL = V2 / "v2_pool.npy"

TILE_PX, COLS, ROWS = 128, 10, 6
N = COLS * ROWS


def farthest_point(pool: np.ndarray, n: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    first = int(rng.integers(len(pool)))
    sel = [first]
    sims = [1.0]
    M = pool @ pool[first]
    for _ in range(n - 1):
        i = int(np.argmin(M))
        sims.append(float(M[i]))
        sel.append(i)
        M = np.maximum(M, pool @ pool[i])
    return sel, sims


def render(files: list[Path], sel: list[int], out: Path) -> None:
    img = Image.new("RGB", (COLS * TILE_PX, ROWS * TILE_PX), (24, 24, 24))
    for j, i in enumerate(sel):
        with Image.open(files[i]) as im:
            img.paste(im.convert("RGB").resize((TILE_PX, TILE_PX)),
                      ((j % COLS) * TILE_PX, (j // COLS) * TILE_PX))
    img.save(out)
    print("sheet:", out, f"({len(sel)} tiles)", flush=True)


def v1() -> None:
    pool = np.load(V1_POOL, mmap_mode="r")[:]
    files = sorted(V1_SRC.glob("*.png"))
    assert len(files) == len(pool) == 172588, (len(files), len(pool))
    sel, sims = farthest_point(np.asarray(pool), N)
    render(files, sel, V1 / "contact_gt.png")
    report("v1", sims)


def v2_embed() -> None:
    import os

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "8")
    import torch

    sys.path.insert(0, "/home/phhofm/Documents/GitHub/lucid-sisr")
    from lucid.core import dedupe

    files = sorted(V2_SRC.glob("*.png"))
    assert len(files) == 173062, len(files)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dedupe._get_feature_extractor(device)
    prep = dedupe._preload_transform()
    half = device == "cuda"
    chunks = []
    with torch.no_grad():
        for i in range(0, len(files), 128):
            batch = []
            for p in files[i : i + 128]:
                with Image.open(p) as im:
                    batch.append(prep(im.convert("RGB")))
            x = torch.stack(batch).to(device)
            if half:
                x = x.half()
            f = model(x).squeeze().float()
            if f.dim() == 1:
                f = f.unsqueeze(0)
            chunks.append(
                torch.nn.functional.normalize(f, dim=1).cpu().numpy())
            if (i // 128) % 100 == 0:
                print(f"embed {i}/{len(files)}", flush=True)
    pool = np.vstack(chunks).astype(np.float32)
    np.save(V2_POOL, pool)
    print("POOL:", pool.shape, "->", V2_POOL, flush=True)


def v2() -> None:
    pool = np.load(V2_POOL, mmap_mode="r")[:]
    files = sorted(V2_SRC.glob("*.png"))
    assert len(files) == len(pool) == 173062, (len(files), len(pool))
    sel, sims = farthest_point(np.asarray(pool), N)
    render(files, sel, V2 / "contact_v2.png")
    report("v2", sims)


def report(name: str, sims: list[float]) -> None:
    s = sorted(sims)
    print(f"{name}: pick max-sim median={s[len(s)//2]:.3f} "
          f"p90={s[int(len(s)*0.9)]:.3f} max={s[-1]:.3f}", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("v1", "all"):
        v1()
    if stage in ("v2", "all"):
        if not V2_POOL.exists():
            v2_embed()
        v2()
