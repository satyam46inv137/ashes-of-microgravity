"""Regression guard for the published 1g points in ai/external_validation.csv.

The 1g buoyant opposed-flow factor was fitted to these 4 points, so a large
regression here means the 1g branch drifted. Leave-one-out is also checked so
the factor is not simply memorising every point.
"""

from ai.external_validation import DEFAULT_CSV, evaluate


def test_external_validation_1g_group_is_within_band():
    res = evaluate(DEFAULT_CSV)
    group = res["groups"]["1g_downward_quiescent"]
    assert group["n"] == 4
    assert group["mape_pct"] is not None
    assert group["mape_pct"] < 25.0, f"1g MAPE regressed to {group['mape_pct']}%"

    loo = res.get("buoyant_1g_loo")
    assert loo is not None
    assert loo["n"] == 4
    assert loo["loo_mape_pct"] < 35.0, f"1g LOO MAPE regressed to {loo['loo_mape_pct']}%"


def test_external_validation_uses_no_0g_refit_for_1g():
    """The 0g calibration points are not in this CSV, so the 0g path stays untouched."""
    res = evaluate(DEFAULT_CSV)
    assert all(p["g_level"] >= 1.0 for p in res["points"])
