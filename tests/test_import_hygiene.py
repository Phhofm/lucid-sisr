"""Import hygiene: annotations must resolve at runtime (no stale names)."""
import typing

import lucid.core.filtering as filtering


def test_run_ingest_annotations_resolve():
    hints = typing.get_type_hints(filtering.run_ingest)
    assert hints["state"].__name__ == "PipelineState"
