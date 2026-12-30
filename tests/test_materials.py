"""Integrity checks for the 118-material database and its derived properties."""

import math

import pytest

from backend.materials import (
    ALL_CATEGORIES,
    CORE_NASA_NAMES,
    MATERIALS_118,
    MAT_DICT,
)
from backend.toxicology import _classify_toxic_profile


REQUIRED_POSITIVE = ("rho_s", "c_s", "k_s", "T_pyro", "L_v_kJkg", "L_v", "dH_c", "LOI", "Ea")


def test_material_count_and_unique_names():
    assert len(MATERIALS_118) == 118
    names = [m["name"] for m in MATERIALS_118]
    assert len(set(names)) == 118
    assert len(MAT_DICT) == 118


def test_core_materials_exist_and_are_flagged():
    assert len(CORE_NASA_NAMES) == 3
    for name in CORE_NASA_NAMES:
        assert name in MAT_DICT
        assert MAT_DICT[name]["saffire_validated"] is True


@pytest.mark.parametrize("mat", MATERIALS_118, ids=[m["name"] for m in MATERIALS_118])
def test_material_properties_are_physical(mat):
    for key in REQUIRED_POSITIVE:
        assert key in mat, f"{mat['name']} missing {key}"
        assert isinstance(mat[key], (int, float)) and math.isfinite(mat[key])
        assert mat[key] > 0, f"{mat['name']} has non-positive {key}={mat[key]}"

    assert 250.0 <= mat["T_pyro"] <= 2500.0, f"{mat['name']} T_pyro out of range"
    assert 0.0 < mat["LOI"] <= 100.0, f"{mat['name']} LOI out of range"
    assert 0.0 < mat["emissivity"] <= 1.0, f"{mat['name']} emissivity out of range"
    assert mat["category"] in ALL_CATEGORIES
    assert mat["ul94"] in ("HB", "V-0", "V-1", "V-2")


def test_derived_units_are_consistent():
    for mat in MATERIALS_118:
        # L_v_kJkg is stored in kJ/kg; FireModel and toxicology need L_v in J/kg
        assert mat["L_v"] == pytest.approx(mat["L_v_kJkg"] * 1000.0)
        assert mat["thermal_inertia"] == pytest.approx(mat["k_s"] * mat["rho_s"] * mat["c_s"], rel=1e-2)
        expected_hg = (mat["c_s"] * max(mat["T_pyro"] - 298.15, 0.0)) / 1000.0 + mat["L_v_kJkg"]
        assert mat["heat_of_gasification_kJkg"] == pytest.approx(expected_hg, abs=0.05)
        assert 0.0 < mat["thermal_diffusivity_m2s"] < 1.0


@pytest.mark.parametrize("mat", MATERIALS_118, ids=[m["name"] for m in MATERIALS_118])
def test_every_material_has_a_toxicology_profile(mat):
    profile = _classify_toxic_profile(mat)
    assert profile["chemical_class"]
    yields = profile["yields_gg"]
    for gas in ("CO", "HCN", "HCl", "HF", "NO2", "CO2"):
        assert gas in yields
        assert yields[gas] >= 0.0
    assert profile["soot_yield_gg"] >= 0.0
    assert profile["primary_syndrome"]
