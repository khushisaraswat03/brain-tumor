"""Multi-seed statistics for the paper. Arms with several seeds are averaged per patient
across seeds before paired testing, so each patient contributes one score per arm."""
import json, numpy as np
from scipy.stats import wilcoxon
R = "results"
ARMS = {  # arm -> budget -> list of experiment names (one per seed)
 "none": {25: ["aug_no_aug", "aug_no_aug_25ep_seed43", "aug_no_aug_25ep_seed44"],
          100: ["final_no_aug_100ep", "final_no_aug_100ep_seed43", "final_no_aug_100ep_seed44"]},
 "sp":   {25: ["aug_spatial_intensity", "aug_spatial_intensity_25ep_seed43", "aug_spatial_intensity_25ep_seed44"],
          100: ["final_spatial_intensity_100ep", "final_spatial_intensity_100ep_seed43"]},
 "hard": {25: ["aug_full_with_tumor_cutmix"], 100: ["final_cutmix_100ep"]},
 "soft": {25: ["aug_soft_cutmix_25ep"], 100: ["final_soft_cutmix_100ep"]},
}
SEEDS = {"aug_no_aug":42,"aug_no_aug_25ep_seed43":43,"aug_no_aug_25ep_seed44":44,"final_no_aug_100ep":42,"final_no_aug_100ep_seed43":43,
 "final_no_aug_100ep_seed44":44,"aug_spatial_intensity":42,"aug_spatial_intensity_25ep_seed43":43,
 "aug_spatial_intensity_25ep_seed44":44,"final_spatial_intensity_100ep":42,"final_spatial_intensity_100ep_seed43":43}
def J(e): return json.load(open(f"{R}/results_{e}_val.json"))
def pc(e, reg, met="dice"): return np.array([c[reg][met] for c in J(e)["per_case"]], float)
def avg(arm, b, reg, met="dice"): return np.mean([pc(e, reg, met) for e in ARMS[arm][b]], axis=0)
def agg(e, reg, met): return J(e)["aggregate"][reg][met]["mean"]
def test(x, y):
    ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]; d = x - y
    return dict(diff=float(d.mean()), wins=int((d > 0).sum()), n=int(ok.sum()), p=float(wilcoxon(x, y).pvalue))
out = {"seed_runs": {}, "means": {}, "tests": {}, "budget": {}, "sensspec": {}, "hd95": {}}
for arm in ARMS:
    for b in (25, 100):
        for reg in ("WT", "TC", "ET"):
            runs = [agg(e, reg, "dice") for e in ARMS[arm][b]]
            out["means"][f"{arm}{b}_{reg}"] = dict(mean=float(np.mean(runs)),
                sd=float(np.std(runs, ddof=1)) if len(runs) > 1 else None, k=len(runs))
            out["hd95"][f"{arm}{b}_{reg}"] = float(np.mean([agg(e, reg, "hd95") for e in ARMS[arm][b]]))
        for e in ARMS[arm][b]:
            out["seed_runs"][e] = dict(arm=arm, budget=b, seed=SEEDS.get(e, 42),
                **{reg: agg(e, reg, "dice") for reg in ("WT", "TC", "ET")})
        for met in ("sensitivity", "specificity"):
            out["sensspec"][f"{arm}{b}_{met}"] = float(np.mean([agg(e, "WT", met) for e in ARMS[arm][b]]))
pairs = [(25,"none","sp"),(25,"none","soft"),(25,"none","hard"),(25,"soft","hard"),
         (100,"sp","none"),(100,"none","soft"),(100,"none","hard"),(100,"sp","soft"),(100,"sp","hard"),(100,"soft","hard")]
for reg in ("WT", "TC", "ET"):
    for b, a1, a2 in pairs:
        out["tests"][f"{b}_{a1}_vs_{a2}_{reg}"] = test(avg(a1, b, reg), avg(a2, b, reg))
    for arm in ARMS:
        out["budget"][f"{arm}_{reg}"] = test(avg(arm, 100, reg), avg(arm, 25, reg))
json.dump(out, open("paper/multiseed_stats.json", "w"), indent=1)
f = lambda t: f"{t['diff']:+.4f} {t['wins']}/{t['n']} p={t['p']:.2g}"
for k, v in out["means"].items(): print(f"{k:12s} {v['mean']:.4f}" + (f" ±{v['sd']:.4f}" if v['sd'] else "") + f" (k={v['k']})")
print(); [print(f"{k:24s}", f(v)) for k, v in out["tests"].items()]
print(); [print(f"budget {k:8s}", f(v)) for k, v in out["budget"].items()]
print(); print({k: round(v, 4) for k, v in out["sensspec"].items()})
print({k: round(v, 2) for k, v in out["hd95"].items()})
