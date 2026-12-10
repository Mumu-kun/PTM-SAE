"""Alignment helper of the site-window relatives search (the mmseqs binary is not needed)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "site_window_relatives.py"


@pytest.fixture(scope="module")
def relatives():
    spec = importlib.util.spec_from_file_location("site_window_relatives", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_aligned_residues_match_walks_the_alignment_in_protein_coordinates(relatives):
    # Query A B - C D E starts at protein position 20, so A=20 B=21 C=22 D=23 E=24 (the gap uses no position).
    qaln, taln = "AB-CDE", "ABXCDF"

    assert relatives.aligned_residues_match(qaln, taln, qstart=20, site=21)  # B pairs with B
    assert relatives.aligned_residues_match(qaln, taln, qstart=20, site=22)  # C pairs with C, past the gap
    assert not relatives.aligned_residues_match(qaln, taln, qstart=20, site=24)  # E pairs with F
    assert not relatives.aligned_residues_match(qaln, taln, qstart=20, site=40)  # outside the alignment
    assert not relatives.aligned_residues_match("ABC", "A-C", qstart=20, site=21)  # B faces a gap in the target
