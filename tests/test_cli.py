"""CLI default behavior tests."""
from lucid.__main__ import build_parser, DEFAULT_GATES, parse_gate


def test_simple_names_default_on():
    args = build_parser().parse_args(["--input", "x", "--output", "y"])
    assert args.simple_names is True


def test_tagged_names_escape_hatch():
    args = build_parser().parse_args(
        ["--input", "x", "--output", "y", "--tagged-names"])
    assert args.simple_names is False


def test_perceptual_tier_default_on():
    args = build_parser().parse_args(["--input", "x", "--output", "y"])
    assert args.iqa_gate == DEFAULT_GATES
    assert parse_gate(DEFAULT_GATES[0]) == ("topiq_nr", 0.665)


def test_no_iqa_disables_tier():
    args = build_parser().parse_args(
        ["--input", "x", "--output", "y", "--no-iqa"])
    assert args.iqa_gate == []
