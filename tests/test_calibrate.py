"""lucid-calibrate wrapper: argv resolution + script-missing fallback."""
from pathlib import Path

import lucid.calibrate as cal


def test_resolve_argv_appends_default_output_when_present(tmp_path, monkeypatch):
    resources = tmp_path / "lucid" / "resources"
    resources.mkdir(parents=True)
    (resources / "icnet_calibration.json").write_text("{}")
    argv = cal._resolve_argv(["--input", "x"], tmp_path)
    assert argv == [
        "--input", "x", "--output",
        str(tmp_path / "lucid" / "resources" / "icnet_calibration.json"),
    ]


def test_resolve_argv_keeps_explicit_output(tmp_path, monkeypatch):
    resources = tmp_path / "lucid" / "resources"
    resources.mkdir(parents=True)
    (resources / "icnet_calibration.json").write_text("{}")
    argv = cal._resolve_argv(["--input", "x", "--output", "custom.json"], tmp_path)
    assert argv == ["--input", "x", "--output", "custom.json"]


def test_resolve_argv_short_flag_counts_as_output(tmp_path):
    argv = cal._resolve_argv(["-o", "custom.json"], tmp_path)
    assert argv == ["-o", "custom.json"]


def test_resolve_argv_no_default_when_calibration_missing(tmp_path):
    argv = cal._resolve_argv(["--input", "x"], tmp_path)
    assert argv == ["--input", "x"]


def test_main_falls_back_when_script_missing(monkeypatch, capsys):
    from lucid.resources.icnet_calibration import reload_calibration

    def no_script(self):
        return False

    monkeypatch.setattr(Path, "exists", no_script)
    try:
        rc = cal.main()
        out = capsys.readouterr()
        assert rc == 0
        assert "Falling back to bundled calibration report" in out.err
        assert "Calibration version" in out.out
    finally:
        # Path.exists was faked; _load_calibration may have cached the
        # not-found fallback for the whole process. Clear it.
        reload_calibration()
