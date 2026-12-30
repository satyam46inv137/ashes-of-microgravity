"""Evaluate the fire model against data that is NOT used for calibration.

The main calibration set is 0g flight data only, so 1g, partial gravity and
extinction-boundary outputs are extrapolations. This script reads a separate
CSV with published measurements and reports the error per group. It never
refits the 0g calibration constants. The 1g buoyant opposed-flow factor
(BUOYANT_1G_OPPOSED_FACTOR, fitted to the 1g downward PMMA points in this CSV)
is also checked with a leave-one-out loop, reported as buoyant_1g_loo.

CSV columns:
    group       free label, e.g. "1g_ground", "partial_g", "extinction"
    source      short citation label, e.g. "Author (year)"
    fuel        material name in backend/materials.py (or an alias below)
    config      Opposed or Concurrent
    g_level     gravity [g]
    pressure_kPa
    o2_pct
    flow_cms
    thickness_mm
    sample_width_mm
    geometry    plate / rod / sphere
    spread_mms  measured spread rate [mm/s], 0 for a case that extinguishes
    notes       optional

Add only verified published points to ai/external_validation.csv. Rows with
spread_mms <= 0 are scored as "did the model predict extinction?".

Usage:
    python -m ai.external_validation
    python -m ai.external_validation --csv ai/external_validation.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

import backend.fire_model as fire_model  # noqa: E402
from backend.fire_model import FireModel  # noqa: E402
from backend.materials import MAT_DICT  # noqa: E402

DEFAULT_CSV = Path(__file__).resolve().parent / "external_validation.csv"
OUT_JSON = Path(__file__).resolve().parent / "external_validation_results.json"
REQUIRED = ("group", "source", "fuel", "config", "g_level", "pressure_kPa", "o2_pct",
            "flow_cms", "thickness_mm", "sample_width_mm", "geometry", "spread_mms")


def load_rows(path):
    rows = []
    if not path.exists():
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r or not (r.get("fuel") or "").strip():
                continue
            if any(k not in r or r[k] in (None, "") for k in REQUIRED):
                continue
            rows.append({
                "group": r["group"].strip(),
                "source": r["source"].strip(),
                "fuel": r["fuel"].strip(),
                "config": r["config"].strip(),
                "geometry": r["geometry"].strip(),
                "g_level": float(r["g_level"]),
                "pressure_kPa": float(r["pressure_kPa"]),
                "o2_pct": float(r["o2_pct"]),
                "flow_cms": float(r["flow_cms"]),
                "thickness_mm": float(r["thickness_mm"]),
                "sample_width_mm": float(r["sample_width_mm"]),
                "spread_mms": float(r["spread_mms"]),
                "notes": (r.get("notes") or "").strip(),
            })
    return rows


def buoyant_loo(rows):
    """Leave-one-out check for the single 1g buoyant opposed-flow factor.

    The 0g flight constants are never refitted. For each 1g burning point, the one
    buoyant factor is fitted on the other points (minimising mean absolute relative
    error) and then used to predict the held-out point. This shows how much of the
    1g error the factor removes without fitting every point to itself.
    """
    points = [
        r for r in rows
        if r["fuel"] in MAT_DICT
        and r["spread_mms"] > 0
        and r["g_level"] > fire_model.MICROGRAVITY_THRESHOLD_G
        and r["config"].lower().strip() == "opposed"
        and r["flow_cms"] <= 10.0
    ]
    if len(points) < 2:
        return None

    model = FireModel(MAT_DICT)
    saved = fire_model.BUOYANT_1G_OPPOSED_FACTOR
    try:
        fire_model.BUOYANT_1G_OPPOSED_FACTOR = 1.0
        raw = []
        for r in points:
            res = model.predict(
                r["fuel"], g_level=r["g_level"], pressure_kPa=r["pressure_kPa"],
                oxygen_pct=r["o2_pct"], flow_vel_cms=r["flow_cms"],
                thickness_mm=r["thickness_mm"], configuration=r["config"],
                sample_width_mm=r["sample_width_mm"], geometry=r["geometry"],
            )
            pred = 0.0 if res["is_extinct"] else res["flame_spread_mms"]
            if pred > 0:
                raw.append((r, pred))
    finally:
        fire_model.BUOYANT_1G_OPPOSED_FACTOR = saved

    if len(raw) < 2:
        return None

    def fit_factor(train):
        # Weighted median of actual/pred, weights = pred/actual (minimises MAPE).
        ratios = sorted((r["spread_mms"] / p, p / r["spread_mms"]) for r, p in train)
        total = sum(w for _, w in ratios)
        cum = 0.0
        for value, w in ratios:
            cum += w
            if cum >= total / 2.0:
                return value
        return ratios[-1][0]

    apes = []
    for k, (held_r, held_p) in enumerate(raw):
        train = [rp for j, rp in enumerate(raw) if j != k]
        factor = fit_factor(train)
        pred = held_p * factor
        apes.append(abs(pred - held_r["spread_mms"]) / held_r["spread_mms"] * 100.0)

    return {
        "n": len(raw),
        "fitted_factor": round(saved, 4),
        "loo_mape_pct": round(sum(apes) / len(apes), 2),
    }


def evaluate(path):
    rows = load_rows(path)
    model = FireModel(MAT_DICT)
    per_point = []
    for r in rows:
        if r["fuel"] not in MAT_DICT:
            per_point.append({**r, "pred_mms": None, "ape_pct": None, "error": "unknown material"})
            continue
        res = model.predict(
            r["fuel"],
            g_level=r["g_level"], pressure_kPa=r["pressure_kPa"], oxygen_pct=r["o2_pct"],
            flow_vel_cms=r["flow_cms"], thickness_mm=r["thickness_mm"],
            configuration=r["config"], sample_width_mm=r["sample_width_mm"],
            geometry=r["geometry"],
        )
        pred = 0.0 if res["is_extinct"] else res["flame_spread_mms"]
        actual = r["spread_mms"]
        if actual > 0:
            ape = abs(pred - actual) / actual * 100.0
            error = f"{ape:.1f}%"
        else:
            ape = 0.0 if pred == 0.0 else 100.0
            error = "ok (both extinct)" if pred == 0.0 else "model predicts burning"
        per_point.append({**r, "pred_mms": pred, "ape_pct": round(ape, 2), "error": error})

    groups = {}
    for p in per_point:
        if p["pred_mms"] is None:
            continue
        groups.setdefault(p["group"], []).append(p)
    summary = {}
    for g, pts in groups.items():
        burning = [p for p in pts if p["spread_mms"] > 0]
        summary[g] = {
            "n": len(pts),
            "n_burning": len(burning),
            "mape_pct": round(sum(p["ape_pct"] for p in burning) / len(burning), 2) if burning else None,
            "sources": sorted({p["source"] for p in pts}),
        }
    loo = buoyant_loo(rows)
    out = {"n_points": len(rows), "groups": summary, "points": per_point}
    if loo is not None:
        out["buoyant_1g_loo"] = loo
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--json", action="store_true", help="write results to ai/external_validation_results.json")
    args = ap.parse_args()

    res = evaluate(Path(args.csv))
    if res["n_points"] == 0:
        print("No external validation points yet.")
        print(f"Add rows to {args.csv} using the column list in ai/external_validation.py.")
        return
    print(f"Evaluated {res['n_points']} external points (these are NOT used for calibration):")
    for g, s in res["groups"].items():
        mape = "-" if s["mape_pct"] is None else f"{s['mape_pct']:.2f}%"
        print(f"  {g:<14} n={s['n']}  burning={s['n_burning']}  MAPE={mape}  sources={', '.join(s['sources'])}")
    for p in res["points"]:
        pred = "-" if p["pred_mms"] is None else f"{p['pred_mms']:.4f}"
        print(f"  {p['group']:<14} {p['source']:<22} actual={p['spread_mms']:.4f} pred={pred} {p['error']}")
    if "buoyant_1g_loo" in res:
        loo = res["buoyant_1g_loo"]
        print(
            f"  buoyant 1g factor LOO: n={loo['n']}  factor={loo['fitted_factor']}  "
            f"LOO MAPE={loo['loo_mape_pct']:.2f}%"
        )
    if args.json:
        OUT_JSON.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        print(f"written to {OUT_JSON}")


if __name__ == "__main__":
    main()
