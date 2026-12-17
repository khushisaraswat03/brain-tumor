"""Paired comparison of two runs on the same 55 patients, e.g. a seed replicate.

    python scripts/compare_seeds.py final_spatial_intensity_100ep final_spatial_intensity_100ep_seed43 \
        --budget-partner aug_spatial_intensity

Prints per-region mean Dice for both, the paired difference, Wilcoxon p, patient wins,
and (with --budget-partner) the budget effect recomputed with each seed in turn.
Refuses to run if the two files do not hold the same number of cases.
"""
import argparse, json, os, sys
import numpy as np
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")
REG = ("WT", "TC", "ET")

def load(exp):
    p = os.path.join(R, f"results_{exp}_val.json")
    if not os.path.exists(p): sys.exit(f"missing: {p}")
    return json.load(open(p))

def cases(d, r, m="dice"): return np.array([c[r][m] for c in d["per_case"]])

def paired(a, b, label_a, label_b):
    print(f"\n{label_a}  vs  {label_b}")
    print(f"{'region':6s} {label_a[:14]:>14s} {label_b[:14]:>14s} {'diff':>9s} {'wins':>7s} {'p':>8s}")
    for r in REG:
        x, y = cases(a, r), cases(b, r)
        keep = ~(np.isnan(x) | np.isnan(y)); x, y = x[keep], y[keep]
        d = x - y
        p = wilcoxon(x, y).pvalue if not np.allclose(d, 0) else 1.0
        print(f"{r:6s} {x.mean():14.4f} {y.mean():14.4f} {d.mean():+9.4f} {int((d>0).sum()):3d}/{len(d):<3d} {p:8.3g}")

ap = argparse.ArgumentParser()
ap.add_argument("run_a"); ap.add_argument("run_b")
ap.add_argument("--budget-partner", help="the 25-epoch arm; recomputes the budget effect for each seed")
args = ap.parse_args()

A, B = load(args.run_a), load(args.run_b)
if len(A["per_case"]) != len(B["per_case"]):
    sys.exit(f"case count differs: {len(A['per_case'])} vs {len(B['per_case'])} - not the same split?")
for d in (A, B):
    print(f"{d['experiment']:40s} seed={d.get('seed')} split_seed={d.get('split_seed','(not recorded)')} n={d['num_cases']}")

paired(A, B, args.run_a, args.run_b)

if args.budget_partner:
    P = load(args.budget_partner)
    print(f"\nBudget effect (100ep - 25ep) with each seed, partner = {args.budget_partner}")
    print(f"{'region':6s} {'seed A':>10s} {'seed B':>10s} {'A - B':>9s}")
    for r in REG:
        ea = cases(A, r).mean() - cases(P, r).mean()
        eb = cases(B, r).mean() - cases(P, r).mean()
        print(f"{r:6s} {ea:+10.4f} {eb:+10.4f} {ea-eb:+9.4f}")
