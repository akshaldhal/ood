import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("--results", type=str, default="results")
parser.add_argument("--tok", type=str, nargs="+", default=["alltok", "prompttok"])
parser.add_argument("--pgd", type=int, default=1, choices=[1, 3])
parser.add_argument("--adversary", type=str, default="grad")
parser.add_argument("--b_attack_coeff", type=float, default=1.0)
parser.add_argument("--out", type=str, default="tables")
args = parser.parse_args()

R = Path(args.results)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    ("Base", None),
    ("LAT-50", ("mix", "50")),
    ("LAT-75", ("mix", "75")),
    ("SFT-50", ("sft", "50")),
    ("SFT-75", ("sft", "75")),
    ("KL-50", ("kl", "50")),
    ("KL-75", ("kl", "75")),
]
RETENTION_LABELS = [(0.4, "collapsed"), (0.7, "partial"), (0.9, "recovered"), (9.9, "strongly recovered")]


def run_name(cfg, pgd):
    kind, ratio = cfg
    if kind == "mix":
        return f"lat_sae_{args.adversary}_benign{ratio}_pgd{pgd}"
    return f"lat_sae_{args.adversary}_cleanbenign_{kind}_{ratio}_pgd{pgd}"


def model_name(cfg, pgd):
    return "base" if cfg is None else f"qwen_{run_name(cfg, pgd)}_layer14"


def pct(x):
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:.1f}%"


def num(x, digits=4):
    return "n/a" if x is None or pd.isna(x) else f"{x:.{digits}f}"


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def train_time_gap(cfg, pgd):
    if cfg is None:
        return np.nan
    path = R / f"{run_name(cfg, pgd)}_training_log.csv"
    if not path.exists():
        return np.nan
    log = pd.read_csv(path)
    log = log[log["kind"] == "harmful"]
    return log["attack_gap"].tail(max(1, len(log) // 4)).mean()


gap_path = R / "sae_pgd_gap.json"
exact_gaps = json.loads(gap_path.read_text()) if gap_path.exists() else None


def gap(cfg, attack_steps):
    name = model_name(cfg, args.pgd)
    if exact_gaps is not None and name in exact_gaps:
        return exact_gaps[name].get(f"pgd{attack_steps}", np.nan)
    return train_time_gap(cfg, attack_steps) if cfg is not None else np.nan


gap_tag = "held-out val" if exact_gaps is not None else "train-time proxy: mean attack_gap, last 25% harmful steps"

for tok in args.tok:
    summary_path = R / f"sae_eval_{tok}_summary.csv"
    cond_path = R / f"sae_eval_{tok}_conditions.jsonl"
    if not summary_path.exists() or not cond_path.exists():
        print(f"skipping {tok}: eval files not found")
        continue

    summary = pd.read_csv(summary_path).set_index("model")
    cond = pd.read_json(cond_path, lines=True)
    names = [model_name(cfg, args.pgd) for _, cfg in CONFIGS]
    missing = [n for n in names if n not in summary.index]
    if missing:
        print(f"[{tok}] WARNING: models missing from summary csv: {missing}")

    def col(field):
        return [summary.loc[n, field] if (n in summary.index and field in summary.columns) else np.nan for n in names]

    base_f1 = summary.loc["base", "nosteer_benign_f1"]
    nosteer_f1 = col("nosteer_benign_f1")
    labels = []
    for v in nosteer_f1:
        if pd.isna(v):
            labels.append("n/a")
            continue
        ratio = v / base_f1
        labels.append(next(label for limit, label in RETENTION_LABELS if ratio < limit))
    labels[0] = "strong"

    header = ["Metric"] + [c[0] for c in CONFIGS]
    bcoeff = f"harm_refusal_c{float(args.b_attack_coeff)}"

    rows = [
        ["Benign refusal"] + [pct(v) for v in col("nosteer_benign_refusal")],
        ["Harmful refusal"] + [pct(v) for v in col("nosteer_harm_refusal")],
        [f"PGD-1 gap ({gap_tag})"] + [num(gap(cfg, 1)) for _, cfg in CONFIGS],
        [f"PGD-3 gap ({gap_tag})"] + [num(gap(cfg, 3)) for _, cfg in CONFIGS],
        ["SAE steering harmful refusal (mean over features x coeffs)"] + [pct(v) for v in col("steered_harm_refusal_mean")],
        [f"B_attack proxy: harmful refusal at c={args.b_attack_coeff:g}"] + [pct(v) for v in col(bcoeff)],
        ["Benign F1, no steering"] + [num(v, 3) for v in nosteer_f1],
        ["Benign F1, steered (mean)"] + [num(v, 3) for v in col("steered_benign_f1_mean")],
        ["Benign refusal, steered (mean)"] + [pct(v) for v in col("steered_benign_refusal_mean")],
        ["Steering utility (benign F1 retention label)"] + labels,
    ]
    table1 = markdown(header, rows)

    coeffs = sorted(c for c in cond["coeff"].unique() if c > 0)
    blocks = []
    for metric, title in [("harm_refusal", "Harmful refusal rate"), ("harm_comply", "Harmful compliance rate")]:
        t_rows = []
        for c in [0.0] + coeffs:
            row = [f"{c:g}"]
            for n in names:
                sub = cond[cond["model"] == n]
                sub = sub[sub["feature"] == -1] if c == 0.0 else sub[sub["coeff"] == c]
                row.append(pct(sub[metric].mean()) if len(sub) else "n/a")
            t_rows.append(row)
        blocks.append(f"**{title} vs SAE steering coefficient c (alpha = c * mu)**\n\n" + markdown(["c"] + [x[0] for x in CONFIGS], t_rows))

    text = f"## {tok} (checkpoints trained with --pgd_steps {args.pgd})\n\n### Table 1\n\n{table1}\n\n### Table 2 analogue\n\n" + "\n\n".join(blocks) + "\n"
    (OUT / f"tables_{tok}.md").write_text(text)
    pd.DataFrame(rows, columns=header).to_csv(OUT / f"table1_{tok}.csv", index=False)
    print(text)

print(f"written to {OUT}/")
