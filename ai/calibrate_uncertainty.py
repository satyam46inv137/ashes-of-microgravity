"""Fit the model uncertainty from nested leave-one-out residuals.

The fire model used to carry a hand-set epistemic term (18% + 25% penalty).
This script replaces it with numbers measured from the nested LOO runs that
are already saved in ai/nested_s*.json. Each seed refits all constants inside
every fold, so the held-out residuals are an honest out-of-sample sample.

Output: ai/uncertainty_model.json

Usage:
    python -m ai.calibrate_uncertainty
"""

import json
import math
from pathlib import Path

AI_DIR = Path(__file__).resolve().parent
SEEDS = ("0", "100", "200")
CONFORMAL_LEVEL = 0.90


def load_residuals():
    signed_log, abs_rel = [], []
    used_files = []
    for seed in SEEDS:
        path = AI_DIR / f"nested_s{seed}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("nested_loo", {}).get("per_run", [])
        used_files.append(path.name)
        for r in rows:
            actual, pred = float(r["actual"]), float(r["pred"])
            if actual <= 0 or pred <= 0:
                continue
            signed_log.append(math.log(pred / actual))
            abs_rel.append(abs(pred - actual) / actual)
    return signed_log, abs_rel, used_files


def main():
    signed_log, abs_rel, used_files = load_residuals()
    n = len(signed_log)
    if n == 0:
        raise SystemExit("No nested LOO residuals found. Run ai.nested_loo first.")

    # Root mean square of the log ratio. In log space this is roughly a relative sigma.
    sigma_log = math.sqrt(sum(e * e for e in signed_log) / n)

    # Finite-sample conformal quantile of the absolute relative error.
    ordered = sorted(abs_rel)
    rank = min(len(ordered), math.ceil((n + 1) * CONFORMAL_LEVEL))
    conformal_90_rel = ordered[rank - 1]

    # Coverage check on the same sample (in-sample for the quantile, reported for transparency)
    covered = sum(1 for e in abs_rel if e <= conformal_90_rel) / n

    out = {
        "method": "nested leave-one-out residuals across 3 seeds",
        "sigma_log": round(sigma_log, 4),
        "conformal_level": CONFORMAL_LEVEL,
        "conformal_90_rel": round(conformal_90_rel, 4),
        "n_residuals": n,
        "empirical_coverage_at_90": round(covered, 3),
        "source_files": used_files,
        "note": (
            "These numbers come from the 13 calibration runs only. They describe the "
            "out-of-sample error inside the 0g flight envelope. Outside that envelope "
            "(1g, lunar, Mars, other materials) fire_model widens the band with the "
            "applicability penalty. With 13 runs the quantile is coarse."
        ),
    }
    path = AI_DIR / "uncertainty_model.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"n residuals: {n} (from {', '.join(used_files)})")
    print(f"sigma_log: {out['sigma_log']}  (about {out['sigma_log'] * 100:.1f}% relative 1-sigma)")
    print(f"conformal 90% relative band: +-{out['conformal_90_rel'] * 100:.1f}%  (empirical coverage {out['empirical_coverage_at_90'] * 100:.0f}%)")
    print(f"written to {path}")


if __name__ == "__main__":
    main()
