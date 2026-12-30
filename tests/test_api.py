import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.main as main

ROOT = Path(__file__).resolve().parent.parent
MAT = "SIBAL Standard Fabric"


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


BASE_PREDICT = {
    "material": MAT,
    "g_level": 0.0,
    "pressure_kPa": 101.3,
    "oxygen_pct": 21.0,
    "flow_vel_cms": 20.0,
    "thickness_mm": 0.33,
    "sample_width_mm": 410.0,
    "configuration": "Opposed",
    "use_ai_surrogate": False,
}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["physics_loaded"] is True
    assert body["materials_loaded"] == 118


def test_root_serves_frontend(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Ashes of Microgravity" in r.text


def test_materials_endpoint(client):
    r = client.get("/materials")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 118
    assert len(body["materials"]) == 118
    assert MAT in body["core"]
    r2 = client.get("/materials", params={"category": "Fabrics & Textiles"})
    assert r2.status_code == 200
    assert all(m["category"] == "Fabrics & Textiles" for m in r2.json()["materials"])


def test_predict_ok_and_has_toxicology(client):
    r = client.post("/predict", json=BASE_PREDICT)
    assert r.status_code == 200
    body = r.json()
    assert body["is_extinct"] is False
    assert body["flame_spread_mms"] > 0
    assert body["prediction_source"] == "physics"
    assert body["disclaimer"]
    tox = body["toxicology"]
    assert tox["triage_severity"] in ("NOMINAL", "CAUTION", "WARNING", "CRITICAL")
    assert tox["yield_basis"] in ("sfpe_handbook_entry", "chemical_class_default")


def test_predict_extinct_below_loi(client):
    r = client.post("/predict", json={**BASE_PREDICT, "oxygen_pct": 5.0})
    assert r.status_code == 200
    body = r.json()
    assert body["is_extinct"] is True
    assert body["flame_spread_mms"] == 0.0
    assert "LOI" in body["extinction_reason"]


def test_predict_unknown_material_is_404(client):
    r = client.post("/predict", json={**BASE_PREDICT, "material": "Unobtainium"})
    assert r.status_code == 404


def test_predict_invalid_input_is_422(client):
    r = client.post("/predict", json={**BASE_PREDICT, "g_level": -1.0})
    assert r.status_code == 422


def test_predict_with_surrogate_cross_check(client, monkeypatch):
    class FakeSurrogate:
        def predict(self, *args, **kwargs):
            return {
                "spread_mms": {"mean": 1.35, "std": 0.05},
                "flame_temp_K": {"mean": 1500.0, "std": 10.0},
            }

    monkeypatch.setattr(main, "_get_surrogate", lambda: FakeSurrogate())
    r = client.post("/predict", json={**BASE_PREDICT, "use_ai_surrogate": True})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction_source"] == "physics"
    assert body["surrogate"] is not None
    assert body["surrogate"]["status"].startswith("RELIABLE")
    assert body["surrogate_agrees_with_physics"] is True


def test_predict_reports_calibrated_uncertainty(client):
    r = client.post("/predict", json=BASE_PREDICT)
    body = r.json()
    sigma = body["flame_spread_uncertainty_mms"]
    band90 = body["flame_spread_uncertainty_90_mms"]
    assert sigma > 0.0
    assert band90 > sigma, "90% band should be wider than the 1-sigma value"
    import math
    weight = json.loads((ROOT / "ai" / "uncertainty_model.json").read_text(encoding="utf-8"))
    spill = body["flame_spread_mms"]
    expected_90 = spill * weight["conformal_90_rel"]
    assert band90 == pytest.approx(expected_90, rel=0.02)
    assert "nested LOO residuals" in body["uncertainty_basis"]


def test_predict_custom_material(client):
    custom = {"rho_s": 1200, "c_s": 1400, "k_s": 0.2, "T_pyro": 600, "L_v_kJkg": 1500, "LOI": 18}
    r = client.post("/predict", json={**BASE_PREDICT, "material": "Custom material", "custom_material": custom})
    assert r.status_code == 200
    body = r.json()
    assert body["custom_material"] is True
    assert body["applicability_score"] < 100
    assert body["flame_spread_mms"] > 0
    txt = " ".join(body["applicability_issues"])
    assert "extrapolated" in txt.lower()


def test_predict_custom_material_needs_required_fields(client):
    r = client.post("/predict", json={**BASE_PREDICT, "material": "Custom material", "custom_material": {"rho_s": 1200}})
    assert r.status_code == 422


def test_custom_material_does_not_pollute_database(client):
    custom = {"rho_s": 900, "c_s": 1500, "k_s": 0.1, "T_pyro": 550, "L_v_kJkg": 1200, "LOI": 16}
    client.post("/predict", json={**BASE_PREDICT, "material": "Custom material", "custom_material": custom})
    mats = client.get("/materials").json()
    assert mats["count"] == 118
    assert all(m["name"] != "Custom material" for m in mats["materials"])


def test_predict_sample_length_caps_burned_mass(client):
    short = client.post("/predict", json={**BASE_PREDICT, "sample_length_mm": 30.0}).json()["toxicology"]
    long_ = client.post("/predict", json={**BASE_PREDICT, "sample_length_mm": 300.0}).json()["toxicology"]
    assert short["fuel_mass_initial_g"] < long_["fuel_mass_initial_g"]
    assert short["fuel_exhausted_minute"] is not None
    assert short["total_mass_burned_g"] <= short["fuel_mass_initial_g"] * 1.01


def test_toxicology_endpoint(client):
    r = client.post("/toxicology", json={
        "material": "Flexible Polyvinyl Chloride (f-PVC)",
        "g_level": 0.0, "pressure_kPa": 101.3, "oxygen_pct": 21.0,
        "flow_vel_cms": 20.0, "thickness_mm": 2.0, "sample_width_mm": 150.0,
        "exposure_minutes": 15.0, "cabin_volume_m3": 106.0,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["toxicology"]["gases_ppm"]["HCl"]["ppm"] > 0
    assert len(body["toxicology"]["timeline"]) == 15
    assert body["toxicology"]["triage_basis"]
    assert body["disclaimer"]


def test_compare_materials(client):
    r = client.post("/compare-materials", json={
        "materials": [MAT, "PMMA (Acrylic / Plexiglas)", "Polytetrafluoroethylene (PTFE / Teflon)"],
        "g_level": 0.0, "oxygen_pct": 21.0, "flow_vel_cms": 20.0, "thickness_mm": 1.0,
    })
    assert r.status_code == 200
    body = r.json()
    assert len(body["ranking"]) == 3
    spreads = [x["flame_spread_mms"] for x in body["ranking"] if not x["is_extinct"]]
    assert spreads == sorted(spreads)
    assert all(x["toxicity"] is not None for x in body["ranking"])


def test_sensitivity_endpoint(client):
    r = client.post("/sensitivity", json={
        "material": MAT,
        "baseline": {"g_level": 0.0, "pressure_kPa": 101.3, "oxygen_pct": 21.0,
                     "flow_vel_cms": 20.0, "thickness_mm": 0.33, "sample_width_mm": 410.0},
    })
    assert r.status_code == 200
    body = r.json()
    impacts = [x["impact"] for x in body]
    assert body and impacts == sorted(impacts, reverse=True)


def test_transient_endpoint(client):
    r = client.post("/transient", json={
        "material": MAT, "duration_s": 5.0, "dt": 1.0,
        "g_level": 0.0, "oxygen_pct": 21.0, "flow_vel_cms": 20.0, "thickness_mm": 0.33,
    })
    assert r.status_code == 200
    body = r.json()
    assert body and body[0]["t"] == 0.0
    xs = [p["x_flame_mm"] for p in body]
    assert xs == sorted(xs)


def test_simulate_2d_smoke(client):
    r = client.post("/simulate-2d", json={
        "material": MAT, "length_mm": 100.0, "width_mm": 60.0, "nx": 20, "ny": 12,
        "duration_s": 8.0, "dt": 0.25, "snapshot_interval_s": 2.0,
        "edge_boundary": "free", "g_level": 0.0, "oxygen_pct": 21.0,
        "flow_vel_cms": 20.0, "thickness_mm": 0.33,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "COMPLETED"
    assert body["grid_shape"] == [20, 12]
    assert body["final_burned_area_pct"] > 0.0
    snap = body["snapshots"][-1]
    assert len(snap["temperature_K"]) == 20
    assert len(snap["temperature_K"][0]) == 12


def test_simulate_2d_invalid_config_is_422(client):
    r = client.post("/simulate-2d", json={
        "material": MAT, "length_mm": 80.0, "width_mm": 40.0, "nx": 16, "ny": 8,
        "duration_s": 4.0, "dt": 0.25, "snapshot_interval_s": 2.0,
        "configuration": "Sideways",
    })
    assert r.status_code == 422


def test_insight_endpoint(client):
    pred = client.post("/predict", json=BASE_PREDICT).json()
    r = client.post("/insight", json={"result": pred, "query_context": "safety risk?"})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"] and body["key_points"]
    assert body["disclaimer"]


def test_rag_rejects_short_query(client):
    r = client.post("/rag", json={"query": "a"})
    assert r.status_code == 422


def test_metadata_is_loaded_from_validation_files(client):
    r = client.get("/metadata")
    assert r.status_code == 200
    body = r.json()
    vs = body["validation_summary"]

    # Nested metrics must equal the numbers saved in ai/nested_s*.json
    for seed in ("0", "100", "200"):
        data = json.loads((ROOT / "ai" / f"nested_s{seed}.json").read_text(encoding="utf-8"))
        assert vs["nested_loo_mape_pct"][f"seed_{seed}"] == round(data["nested_loo"]["nested"]["MAPE"], 2)
        assert vs["nested_lomo_mape_pct"][f"seed_{seed}"] == round(data["nested_lomo"]["nested"]["MAPE"], 2)
        assert vs["nested_in_sample_with_tuned_constants_mape_pct"][f"seed_{seed}"] == round(
            data["in_sample_with_tuned_constants"]["MAPE"], 2)

    # In-sample metrics are recomputed from the calibration CSV at runtime
    assert vs["in_sample_runs"] == {"core": 5, "extended": 8}
    assert 1.0 < vs["core_in_sample_mape_pct"] < 6.0
    assert 3.0 < vs["combined_in_sample_mape_pct"] < 10.0
    assert vs["nested_n_fitted_constants"] == 16
    assert vs["nested_loo_range_pct"][0] <= vs["nested_loo_range_pct"][1]
    assert "validation_note" in vs and "source_files" in vs
    assert body["constants_count"] > 0
    assert "uncertainty_model" in vs
    assert vs["uncertainty_model"]["n_residuals"] == 39
    assert vs["uncertainty_model"]["conformal_90_rel"] > vs["uncertainty_model"]["sigma_log"]
    assert "external_validation" in vs
    assert vs["external_validation"]["n_points"] >= 0


def test_sweep_physics_fallback_without_surrogate(client, monkeypatch):
    monkeypatch.setattr(main, "_get_surrogate", lambda: None)
    r = client.post("/sweep", json={
        "material": MAT,
        "baseline": {"g_level": 0.0, "pressure_kPa": 101.3, "oxygen_pct": 21.0,
                     "flow_vel_cms": 20.0, "thickness_mm": 0.33},
        "parameter": "oxygen_pct", "start": 15.0, "end": 25.0, "steps": 6,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["surrogate_used"] is False
    assert len(body["points"]) == 6
    assert all(p["source"] == "physics" for p in body["points"])
    values = [p["value"] for p in body["points"]]
    assert values == sorted(values)


def test_sweep_matches_physics_anchors_with_real_surrogate(client):
    """Uses the trained surrogate when it is available and agrees with physics."""
    if main._get_surrogate() is None:
        pytest.skip("surrogate not available in this environment")
    r = client.post("/sweep", json={
        "material": MAT,
        "baseline": {"g_level": 0.0, "pressure_kPa": 101.3, "oxygen_pct": 21.0,
                     "flow_vel_cms": 20.0, "thickness_mm": 0.33},
        "parameter": "flow_vel_cms", "start": 10.0, "end": 25.0, "steps": 7,
    })
    assert r.status_code == 200
    body = r.json()
    assert len(body["points"]) == 7
    assert body["note"]
    if body["surrogate_used"]:
        assert body["anchor_max_deviation_pct"] is not None
        assert body["anchor_max_deviation_pct"] <= 30.0
        assert any(p["source"].startswith("surrogate") for p in body["points"])
    else:
        assert body["fallback_reason"]
        assert all(p["source"] == "physics" for p in body["points"])


def test_sweep_crossing_extinction_uses_physics(client, monkeypatch):
    """If an anchor point is extinct, the surrogate must not be used (it only predicts burning cases)."""
    class AlwaysPositiveSurrogate:
        def predict(self, *args, **kwargs):
            return {"spread_mms": {"mean": 5.0, "std": 0.1},
                    "flame_temp_K": {"mean": 1400.0, "std": 1.0}}

    monkeypatch.setattr(main, "_get_surrogate", lambda: AlwaysPositiveSurrogate())
    r = client.post("/sweep", json={
        "material": MAT,
        "baseline": {"g_level": 0.0, "pressure_kPa": 101.3, "oxygen_pct": 21.0,
                     "flow_vel_cms": 20.0, "thickness_mm": 0.33},
        "parameter": "oxygen_pct", "start": 5.0, "end": 25.0, "steps": 5,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["surrogate_used"] is False
    assert "extinction" in body["fallback_reason"].lower()
    assert body["points"][0]["is_extinct"] is True
