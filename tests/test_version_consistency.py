"""Consistency guards: facts that live in more than one place must agree."""
from pathlib import Path

import tomllib

import lucid

_REPO = Path(__file__).resolve().parent.parent


def test_package_version_matches_pyproject():
    pyproject = tomllib.loads((_REPO / "pyproject.toml").read_text())
    declared = pyproject["project"]["version"]
    assert lucid.__version__ == declared, (
        f"lucid.__version__ ({lucid.__version__}) != pyproject version ({declared})"
    )


def test_sonar_project_version_matches_pyproject():
    pyproject = tomllib.loads((_REPO / "pyproject.toml").read_text())
    declared = pyproject["project"]["version"]
    props = (_REPO / "sonar-project.properties").read_text()
    line = next(
        ln for ln in props.splitlines() if ln.startswith("sonar.projectVersion=")
    )
    assert line.split("=", 1)[1].strip() == declared, (
        f"sonar-project.properties version != pyproject version ({declared})"
    )
