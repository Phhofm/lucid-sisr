"""Disk-write robustness: failed writes must never count as kept tiles,
and disk-full must abort loudly with a resume hint — not silently lose data."""
from pathlib import Path

import numpy as np
import pytest

import lucid.io as io_mod
from lucid.io import BufferedTileWriter, write_tile_checked


def test_write_tile_checked_raises_on_failed_imwrite(tmp_path, monkeypatch):
    """cv2.imwrite returns False on failure (e.g. ENOSPC) instead of raising;
    ignoring it silently counted unwritten tiles as kept."""
    monkeypatch.setattr(io_mod.cv2, "imwrite", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="Could not write|resume"):
        write_tile_checked(tmp_path / "t.png", np.zeros((8, 8, 3), np.uint8))


def test_writer_flush_propagates_write_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(io_mod.cv2, "imwrite", lambda *a, **k: False)
    w = BufferedTileWriter(tmp_path, buffer_size=2)
    w.write("a.png", np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(RuntimeError):  # the second write triggers the flush
        w.write("b.png", np.zeros((8, 8, 3), np.uint8))
    assert w.written == 0  # nothing counted as written


def test_write_tile_checked_writes_normally(tmp_path):
    arr = np.full((8, 8, 3), 200, np.uint8)
    write_tile_checked(tmp_path / "ok.png", arr)
    assert (tmp_path / "ok.png").exists()
