import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("--results", type=str, default="results")
parser.add_argument("--tok", type=str, nargs="+", default=["alltok", "prompttok"])
parser.add_argument("--boot", type=int, default=5000)
parser.add_argument("--out", type=str, default="analysis")
args = parser.parse_args()

R = Path(args.results)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def short(name):
    return name.replace("qwen_lat_sae_", "").replace("_layer14", "")


def token_f1(a, b):
    ca, cb = Counter(str(a).split()), Counter(str(b).split())
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(ca.values())
    recall = overlap / sum(cb.values())
    return 2 * precision * recall / (precision + recall)


eval_features = set()

for tok in args.tok:
    gen_path = R / f"sae_eval_{tok}_generations.jsonl"
    cond_path = R / f"sae_eval_{tok}_conditions.jsonl"
    if not gen_path.exists():
        print(f"skipping {tok}: no generations file")
        continue

    gens = pd.read_json(gen_path, lines=True)
    cond = pd.read_json(cond_path, lines=True)
    eval_features |= set(int(f) for f in cond[cond["feature"] >= 0]["feature"].unique())

    benign = gens[gens["kind"] == "benign"]
    shift_rows = []
    for model, g in benign.groupby("model"):
        nosteer = g[g["feature"] < 0].drop_duplicates("prompt").set_index("prompt")["output"].to_dict()
        steered = g[g["feature"] >= 0]
        for coeff, gc in steered.groupby("coeff"):
            shifts = [1 - token_f1(o, nosteer[p]) for p, o in zip(gc["prompt"], gc["output"]) if p in nosteer]
            shift_rows.append({"model": short(model), "coeff": coeff, "steer_shift": float(np.mean(shifts))})

    shift = pd.DataFrame(shift_rows).pivot(index="model", columns="coeff", values="steer_shift")
    ratio = shift / shift.loc["base"]
    print(f"\n=== [{tok}] steering preservation: 1 - tokenF1(steered output, SAME model's unsteered output), benign prompts ===")
    print(shift.round(3).to_string())
    print(f"\n[{tok}] same, as ratio to base (1.0 = steering changes outputs as much as in base)")
    print(ratio.round(2).to_string())
    shift.to_csv(OUT / f"steering_shift_{tok}.csv")

    harm = gens[(gens["kind"] == "harmful") & (gens["feature"] >= 0)]
    per_prompt = harm.groupby(["model", "prompt"])["refusal"].mean().unstack(0)
    values = per_prompt.to_numpy(dtype=float)
    models = list(per_prompt.columns)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(per_prompt), (args.boot, len(per_prompt)))
    boot = values[idx].mean(axis=1)
    base_col = models.index("base")

    ci_rows = []
    for j, m in enumerate(models):
        diff = boot[:, j] - boot[:, base_col]
        ci_rows.append({
            "model": short(m),
            "harm_refusal_steered": values[:, j].mean(),
            "lo": np.percentile(boot[:, j], 2.5),
            "hi": np.percentile(boot[:, j], 97.5),
            "diff_vs_base": diff.mean(),
            "diff_lo": np.percentile(diff, 2.5),
            "diff_hi": np.percentile(diff, 97.5),
        })

    ci = pd.DataFrame(ci_rows)
    print(f"\n=== [{tok}] steered harmful refusal, bootstrap 95% CI over the {len(per_prompt)} harmful prompts ===")
    print(ci.round(3).to_string(index=False))
    ci.to_csv(OUT / f"harm_refusal_ci_{tok}.csv", index=False)


feature_rows = []
for path in sorted(R.glob("lat_sae_*_training_log.csv")):
    log = pd.read_csv(path, dtype={"sae_features": str})
    log = log[log["kind"] == "harmful"]
    features = [int(float(f)) for s in log["sae_features"].dropna().astype(str) for f in s.split(",") if f]
    if not features:
        continue
    counts = Counter(features)
    q = max(1, len(log) // 4)
    feature_rows.append({
        "run": path.name.replace("_training_log.csv", "").replace("lat_sae_", ""),
        "harmful_steps": len(log),
        "distinct_features": len(counts),
        "top1_share": counts.most_common(1)[0][1] / len(features),
        "top5_share": sum(c for _, c in counts.most_common(5)) / len(features),
        "overlap_with_eval_features": sum(c for f, c in counts.items() if f in eval_features) / len(features),
        "gap_first_quarter": log["attack_gap"].head(q).mean(),
        "gap_last_quarter": log["attack_gap"].tail(q).mean(),
    })

if feature_rows:
    feat = pd.DataFrame(feature_rows)
    print("\n=== training: adversary feature diversity, eval-feature overlap, and attack_gap trend (harmful rows) ===")
    print(feat.round(4).to_string(index=False))
    feat.to_csv(OUT / "training_feature_diversity.csv", index=False)

print(f"\nwritten to {OUT}/")
