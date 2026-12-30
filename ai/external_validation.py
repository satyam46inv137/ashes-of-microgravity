"""Evaluate the fire model against data that is NOT used for calibration.

The main calibration set is 0g flight data only, so 1g, partial gravity and
extinction-boundary outputs are extrapolations. This script reads a separate
CSV with published measurements and reports the error per group. It does not
refit any constant.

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

The file ai/external_validation.csv is intentionally empty of numbers until
someone adds verified published points. Rows with spread_mms <= 0 are scored as
"did the model predict extinction?".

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
    return {"n_points": len(rows), "groups": summary, "points": per_point}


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
    if args.json:
        OUT_JSON.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        print(f"written to {OUT_JSON}")


if __name__ == "__main__":
    main()
