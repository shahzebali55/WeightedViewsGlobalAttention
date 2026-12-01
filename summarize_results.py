"""
Step 3: collect the results of all runs and make the tables (mean +/- std over seeds).

python summarize_results.py --runs runs --out results

Writes:
    results/summary.csv          one row per ablation, mean and std of every property over seeds,
                                 plus parameters, time per epoch, inference time, memory and views per molecule
    results/scaling.csv          views and inference time against molecule size (averaged over seeds)
    results/scaling.png          plot of the same (if matplotlib is installed)
    results/main_table.tex       rows for Table 2 of the paper (model "full")
    results/ablation_table.tex   ablation table (all ablations, mean +/- std)
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

TARGET_NAMES = ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "u0", "u298", "h298", "g298", "cv"]
LATEX_NAME = {"alpha": r"$\alpha$", "gap": r"$\Delta\epsilon$", "homo": r"$\epsilon_{\mathrm{HOMO}}$",
              "lumo": r"$\epsilon_{\mathrm{LUMO}}$", "mu": r"$\mu$", "cv": r"$C_v$", "g298": "$G$", "h298": "$H$",
              "r2": "$R^2$", "u298": "$U$", "u0": "$U_0$", "zpve": "ZPVE"}
TABLE_ORDER = ["alpha", "gap", "homo", "lumo", "mu", "cv", "g298", "h298", "r2", "u298", "u0", "zpve"]  # as Table 2
ABLATION_ORDER = ["full", "no_split", "no_global_token", "no_atom_props", "carbon_origins",
                  "uniform_weights", "max_views", "legacy"]


def fmt(m, s, digits):
    return f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"


def digits_for(value):
    return 3 if value < 1 else (2 if value < 10 else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.runs, "*", "metrics.json"))):
        with open(path) as f:
            m = json.load(f)
        groups[m["ablation"]].append(m)
    if not groups:
        raise SystemExit(f"no metrics.json found under {args.runs}/")

    os.makedirs(args.out, exist_ok=True)
    summary = {}
    lines = ["ablation,n_seeds," + ",".join(f"{t}_mean,{t}_std" for t in TARGET_NAMES + ["gap_from_lumo_minus_homo"])
             + ",n_params,time_per_epoch_s,inference_ms_per_molecule,peak_gpu_memory_mb,peak_cpu_memory_mb,"
               "views_per_molecule_mean,views_per_molecule_max"]
    for ab in [a for a in ABLATION_ORDER if a in groups] + [a for a in groups if a not in ABLATION_ORDER]:
        runs = groups[ab]
        vals = {t: np.array([r["test_mae"][t] for r in runs]) for t in TARGET_NAMES}
        vals["gap_from_lumo_minus_homo"] = np.array([r["gap_from_lumo_minus_homo_mae"] for r in runs])
        std = lambda a: a.std(ddof=1) if len(a) > 1 else 0.0
        summary[ab] = {t: (v.mean(), std(v)) for t, v in vals.items()}
        summary[ab]["_n"] = len(runs)
        lines.append(f"{ab},{len(runs)}," + ",".join(f"{v.mean():.6g},{std(v):.6g}" for v in vals.values())
                     + f",{runs[0]['n_params']},{np.mean([r['time_per_epoch_s'] for r in runs]):.1f},"
                       f"{np.mean([r.get('inference_ms_per_molecule', np.nan) for r in runs]):.4f},"
                       f"{np.mean([r.get('peak_gpu_memory_mb') or np.nan for r in runs]):.0f},"
                       f"{np.mean([r.get('peak_cpu_memory_mb') or np.nan for r in runs]):.0f},"
                       f"{runs[0]['views_per_molecule_mean']:.2f},{runs[0]['views_per_molecule_max']}")
        print(f"{ab:16s} seeds={len(runs)} " + " ".join(f"{t}={vals[t].mean():.4g}" for t in TABLE_ORDER))
    with open(os.path.join(args.out, "summary.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    if "full" in summary:
        rows = []
        for t in TABLE_ORDER:
            m, s = summary["full"][t]
            rows.append(f"{LATEX_NAME[t]} & {fmt(m, s, digits_for(m))} \\\\")
        m, s = summary["full"]["gap_from_lumo_minus_homo"]
        rows.append(f"% gap computed as LUMO - HOMO from the predictions: {fmt(m, s, 2)} meV")
        with open(os.path.join(args.out, "main_table.tex"), "w") as f:
            f.write(f"% proposed model, mean +/- std over {summary['full']['_n']} seeds\n" + "\n".join(rows) + "\n")

    abl = [a for a in ABLATION_ORDER if a in summary]
    head = "Property & " + " & ".join(a.replace("_", r"\_") for a in abl) + r" \\"
    rows = [head, r"\midrule"]
    for t in TABLE_ORDER:
        rows.append(LATEX_NAME[t] + " & " + " & ".join(fmt(*summary[a][t], digits_for(summary[a][t][0])) for a in abl) + r" \\")
    with open(os.path.join(args.out, "ablation_table.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")
    # scaling with molecule size (averaged over seeds, per ablation)
    rows = ["ablation,n_atoms,n_test_molecules,mean_views,inference_ms_per_molecule"]
    curves = {}
    for ab in abl:
        per_size = defaultdict(list)
        for path in glob.glob(os.path.join(args.runs, f"{ab}_seed*", "scaling.csv")):
            data = np.genfromtxt(path, delimiter=",", names=True)
            for r in np.atleast_1d(data):
                per_size[int(r["n_atoms"])].append((r["n_test_molecules"], r["mean_views"], r["inference_ms_per_molecule"]))
        curves[ab] = []
        for na in sorted(per_size):
            n, v, ms = np.mean(per_size[na], axis=0)
            rows.append(f"{ab},{na},{n:.0f},{v:.2f},{ms:.4f}")
            curves[ab].append((na, v, ms))
    with open(os.path.join(args.out, "scaling.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(7, 3))
        for ab, c in curves.items():
            if c:
                c = np.array(c)
                ax[0].plot(c[:, 0], c[:, 1], marker="o", ms=3, label=ab)
                ax[1].plot(c[:, 0], c[:, 2], marker="o", ms=3, label=ab)
        ax[0].set(xlabel="number of atoms", ylabel="views per molecule")
        ax[1].set(xlabel="number of atoms", ylabel="inference time (ms / molecule)")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "scaling.png"), dpi=300)
    except ImportError:
        pass
    print(f"tables written to {args.out}/")


if __name__ == "__main__":
    main()
