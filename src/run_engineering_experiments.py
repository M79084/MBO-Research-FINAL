"""Run the Welded Beam and Pressure Vessel engineering experiments.

Quick technical check:
    py -m src.run_engineering_experiments --mode pilot

Full experiment (2 problems x 6 algorithms x 30 seeds = 360 runs):
    py -m src.run_engineering_experiments --mode full

Optional overrides:
    --runs 30 --fe 10000 --population 50
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

from src.ah_mbo import AH_MBO
from src.continuous_mbo import ContinuousMBO
from src.engineering_problems import ENGINEERING_PROBLEMS
from src.gwo import GWO
from src.mbo import MBO
from src.pso import PSO
from src.woa import WOA


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "results" / "engineering"

ALGORITHMS = {
    "Continuous MBO": ContinuousMBO,
    "Hybrid MBO-PSO": MBO,
    "AH-MBO": AH_MBO,
    "PSO": PSO,
    "GWO": GWO,
    "WOA": WOA,
}


class ObjectiveTracker:
    def __init__(self, objective):
        self.objective = objective
        self.calls = 0
        self.best = float("inf")
        self.history = []

    def __call__(self, x):
        value = float(self.objective(x))
        if not np.isfinite(value):
            value = float("inf")
        self.calls += 1
        self.best = min(self.best, value)
        self.history.append(self.best)
        return value


def build_optimizer(name, objective, problem, population, fe, seed):
    kwargs = dict(
        objective=objective,
        bounds=(problem.lower, problem.upper),
        dimensions=problem.dimensions,
        population_size=population,
        max_evaluations=fe,
        seed=seed,
    )
    if name in ("Continuous MBO", "Hybrid MBO-PSO", "AH-MBO"):
        kwargs.update(neighbors_count=3, shared_neighbors=1, tours=10)
    return ALGORITHMS[name](**kwargs)


def run_one(name, problem, population, fe, seed):
    tracker = ObjectiveTracker(problem.penalized)
    optimizer = build_optimizer(name, tracker, problem, population, fe, seed)

    start = time.perf_counter()
    result = optimizer.solve()
    runtime = time.perf_counter() - start

    if tracker.calls != fe or result["evaluations"] != fe:
        raise RuntimeError(
            f"{problem.name}/{name}/seed={seed}: FE mismatch "
            f"(tracker={tracker.calls}, optimizer={result['evaluations']}, expected={fe})"
        )
    curve = np.asarray(tracker.history, dtype=float)
    if curve.size != fe or np.any(np.diff(curve) > 1e-10):
        raise RuntimeError(f"Invalid convergence history for {problem.name}/{name}")

    metrics = problem.evaluate(result["best_position"])
    row = {
        "problem": problem.name,
        "algorithm": name,
        "seed": int(seed),
        "evaluations": int(result["evaluations"]),
        "runtime_seconds": float(runtime),
        "objective": float(metrics["objective"]),
        "penalized_fitness": float(metrics["penalized_fitness"]),
        "feasible": bool(metrics["feasible"]),
        "max_normalized_violation": float(metrics["max_normalized_violation"]),
        "design_vector": json.dumps(metrics["design"].tolist()),
        "constraint_values": json.dumps(metrics["constraints"].tolist()),
    }
    for variable, value in zip(problem.variable_names, metrics["design"]):
        row[f"x_{variable}"] = float(value)
    return row, curve


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row.keys()))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def summarize_problem(problem_name, rows, curves_by_algorithm, output_dir):
    algorithms = list(ALGORITHMS)
    summary_rows = []
    for algorithm in algorithms:
        selected = [r for r in rows if r["algorithm"] == algorithm]
        feasible = [r for r in selected if r["feasible"]]
        objectives = np.asarray([r["objective"] for r in feasible], dtype=float)
        penalties = np.asarray([r["penalized_fitness"] for r in selected], dtype=float)
        runtimes = np.asarray([r["runtime_seconds"] for r in selected], dtype=float)
        summary_rows.append({
            "problem": problem_name,
            "algorithm": algorithm,
            "runs": len(selected),
            "feasible_runs": len(feasible),
            "feasibility_rate": len(feasible) / len(selected) if selected else 0.0,
            "mean_feasible_objective": float(np.mean(objectives)) if len(objectives) else "",
            "std_feasible_objective": float(np.std(objectives, ddof=1)) if len(objectives) > 1 else (0.0 if len(objectives) == 1 else ""),
            "best_feasible_objective": float(np.min(objectives)) if len(objectives) else "",
            "worst_feasible_objective": float(np.max(objectives)) if len(objectives) else "",
            "median_feasible_objective": float(np.median(objectives)) if len(objectives) else "",
            "mean_penalized_fitness": float(np.mean(penalties)) if len(penalties) else "",
            "mean_runtime_seconds": float(np.mean(runtimes)) if len(runtimes) else "",
        })

    # Friedman and paired Wilcoxon use penalized fitness for every seed, so
    # infeasible runs are not silently discarded. Feasibility/objective stats
    # are reported separately above.
    by_alg_seed = {
        alg: {
            int(r["seed"]): float(r["penalized_fitness"])
            for r in rows if r["algorithm"] == alg
        }
        for alg in algorithms
    }
    common_seeds = sorted(set.intersection(*(set(by_alg_seed[a]) for a in algorithms)))
    statistical = []
    if len(common_seeds) >= 2:
        arrays = [np.array([by_alg_seed[a][s] for s in common_seeds]) for a in algorithms]
        friedman = friedmanchisquare(*arrays)
        pair_rows = []
        for a, b in itertools.combinations(algorithms, 2):
            av = np.array([by_alg_seed[a][s] for s in common_seeds])
            bv = np.array([by_alg_seed[b][s] for s in common_seeds])
            test = wilcoxon(av, bv, alternative="two-sided", method="auto")
            pair_rows.append({
                "problem": problem_name,
                "algorithm_a": a,
                "algorithm_b": b,
                "a_better_seeds": int(np.sum(av < bv)),
                "b_better_seeds": int(np.sum(av > bv)),
                "ties": int(np.sum(av == bv)),
                "wilcoxon_statistic": float(test.statistic),
                "p_value": float(test.pvalue),
            })
        adjusted = holm_adjust([p["p_value"] for p in pair_rows])
        for item, p_adj in zip(pair_rows, adjusted):
            item["holm_adjusted_p"] = p_adj
            item["significant_0_05_after_holm"] = p_adj < 0.05
        statistical = pair_rows
        friedman_data = {
            "statistic": float(friedman.statistic),
            "p_value": float(friedman.pvalue),
            "paired_seeds": len(common_seeds),
        }
    else:
        friedman_data = {"statistic": "", "p_value": "", "paired_seeds": len(common_seeds)}

    # Median best-so-far penalized fitness across independent seeds.
    convergence_rows = []
    for algorithm, curves in curves_by_algorithm.items():
        matrix = np.vstack(curves)
        median_curve = np.median(matrix, axis=0)
        for fe_index, value in enumerate(median_curve, start=1):
            convergence_rows.append({
                "problem": problem_name,
                "algorithm": algorithm,
                "evaluations": fe_index,
                "median_best_penalized_fitness": float(value),
            })

    return summary_rows, statistical, friedman_data, convergence_rows


def make_plots(problem_name, rows, curves_by_algorithm, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c.lower() if c.isalnum() else "_" for c in problem_name)

    plt.figure(figsize=(9, 5.5))
    for algorithm, curves in curves_by_algorithm.items():
        median_curve = np.median(np.vstack(curves), axis=0)
        plt.plot(np.arange(1, len(median_curve) + 1), median_curve, label=algorithm)
    plt.yscale("symlog", linthresh=1e-8)
    plt.xlabel("Function evaluations (FE)")
    plt.ylabel("Best-so-far penalized fitness")
    plt.title(f"Engineering optimization convergence — {problem_name}")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / f"{safe}_convergence.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 5.5))
    values, labels = [], []
    for algorithm in ALGORITHMS:
        vals = [r["objective"] for r in rows if r["algorithm"] == algorithm and r["feasible"]]
        if vals:
            values.append(vals)
            labels.append(algorithm)
    if values:
        try:
            plt.boxplot(values, tick_labels=labels, showfliers=True)
        except TypeError:
            plt.boxplot(values, labels=labels, showfliers=True)
        plt.ylabel("Objective value (feasible runs only)")
        plt.title(f"Feasible design cost distribution — {problem_name}")
        plt.xticks(rotation=20, ha="right")
    else:
        plt.text(0.5, 0.5, "No feasible run was found", ha="center", va="center")
        plt.title(f"Feasible design cost distribution — {problem_name}")
        plt.axis("off")
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(plot_dir / f"{safe}_feasible_boxplot.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 5.5))
    penalties, labels = [], []
    for algorithm in ALGORITHMS:
        vals = [r["penalized_fitness"] for r in rows if r["algorithm"] == algorithm]
        if vals:
            penalties.append(vals)
            labels.append(algorithm)
    try:
        plt.boxplot(penalties, tick_labels=labels, showfliers=True)
    except TypeError:
        plt.boxplot(penalties, labels=labels, showfliers=True)
    plt.yscale("symlog", linthresh=1e-8)
    plt.ylabel("Penalized fitness (all runs)")
    plt.title(f"Penalized fitness distribution — {problem_name}")
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(plot_dir / f"{safe}_penalized_boxplot.png", dpi=180)
    plt.close()


def execute(mode="pilot", runs=None, fe=None, population=None):
    if mode == "pilot":
        default_runs, default_fe, default_population = 2, 1200, 20
    elif mode == "full":
        default_runs, default_fe, default_population = 30, 10000, 50
    else:
        raise ValueError("mode must be 'pilot' or 'full'")

    runs = default_runs if runs is None else int(runs)
    fe = default_fe if fe is None else int(fe)
    population = default_population if population is None else int(population)
    if runs < 1 or fe < population or population < 3:
        raise ValueError("Require runs>=1, population>=3, and FE>=population.")

    output_dir = OUTPUT_ROOT / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(runs))
    all_raw, all_summary, all_pairwise, all_convergence = [], [], [], []
    report = [
        "# Engineering Design Experiment Report",
        "",
        f"- Mode: {mode}",
        f"- Problems: {len(ENGINEERING_PROBLEMS)}",
        f"- Algorithms: {len(ALGORITHMS)}",
        f"- Independent runs per algorithm/problem: {runs}",
        f"- Population size: {population}",
        f"- Function evaluations per run: {fe}",
        f"- Total runs: {len(ENGINEERING_PROBLEMS) * len(ALGORITHMS) * runs}",
        "",
        "## Constraint handling and statistical protocol",
        "- All design problems are minimized with constraints written as g(x) <= 0.",
        "- Search uses a normalized quadratic static penalty (factor 1e8); reported feasibility and engineering objective are evaluated separately.",
        "- Pressure-vessel shell/head thicknesses are projected upward to multiples of 1/16 inch.",
        "- Friedman and paired Wilcoxon tests use penalized fitness across matched seeds; Holm correction covers the 15 pairwise tests per problem.",
        "- Feasible-objective summaries include feasible runs only; feasibility rate is always reported alongside them.",
        "",
    ]

    total = len(ENGINEERING_PROBLEMS) * len(ALGORITHMS) * runs
    completed = 0
    print(
        f"Mode: {mode} | Problems: {len(ENGINEERING_PROBLEMS)} | "
        f"Algorithms: {len(ALGORITHMS)} | Runs: {runs} | Total: {total}"
    )
    print(f"Population={population}, FE={fe}")

    for problem_name, problem in ENGINEERING_PROBLEMS.items():
        problem_rows = []
        curves_by_algorithm = {}
        for algorithm in ALGORITHMS:
            curves_by_algorithm[algorithm] = []
            for seed in seeds:
                row, curve = run_one(algorithm, problem, population, fe, seed)
                problem_rows.append(row)
                curves_by_algorithm[algorithm].append(curve)
                all_raw.append(row)
                completed += 1
                status = "FEASIBLE" if row["feasible"] else "infeasible"
                print(
                    f"[{completed:>3}/{total}] {problem_name:<16} "
                    f"{algorithm:<18} seed={seed:02d} "
                    f"objective={row['objective']:.7g} {status}"
                )

        summary, pairwise, friedman, convergence = summarize_problem(
            problem_name, problem_rows, curves_by_algorithm, output_dir
        )
        all_summary.extend(summary)
        all_pairwise.extend(pairwise)
        all_convergence.extend(convergence)
        make_plots(problem_name, problem_rows, curves_by_algorithm, output_dir)

        report.extend([
            f"## {problem_name}",
            "",
            f"- Friedman statistic: {friedman['statistic']}",
            f"- Friedman p-value: {friedman['p_value']}",
            f"- Matched seeds used in statistical tests: {friedman['paired_seeds']}",
            "",
            "| Algorithm | Feasible runs | Feasibility rate | Mean feasible objective | Std | Best feasible objective | Mean runtime (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for item in summary:
            mean = item["mean_feasible_objective"]
            std = item["std_feasible_objective"]
            best = item["best_feasible_objective"]
            report.append(
                f"| {item['algorithm']} | {item['feasible_runs']}/{item['runs']} | "
                f"{item['feasibility_rate']:.1%} | "
                f"{mean if mean == '' else f'{mean:.8g}'} | "
                f"{std if std == '' else f'{std:.5g}'} | "
                f"{best if best == '' else f'{best:.8g}'} | "
                f"{item['mean_runtime_seconds']:.4f} |"
            )
        report += [
            "",
            "### Pairwise Wilcoxon tests with Holm correction",
            "",
            "| Algorithm A | Algorithm B | A better seeds | B better seeds | Holm-adjusted p | Significant |",
            "|---|---|---:|---:|---:|---|",
        ]
        for item in pairwise:
            report.append(
                f"| {item['algorithm_a']} | {item['algorithm_b']} | "
                f"{item['a_better_seeds']} | {item['b_better_seeds']} | "
                f"{item['holm_adjusted_p']:.6g} | "
                f"{'Yes' if item['significant_0_05_after_holm'] else 'No'} |"
            )
        report.append("")

    write_csv(output_dir / "raw_runs.csv", all_raw)
    write_csv(output_dir / "summary.csv", all_summary)
    write_csv(output_dir / "wilcoxon_holm_pairwise.csv", all_pairwise)
    write_csv(output_dir / "convergence_median.csv", all_convergence)

    config = {
        "mode": mode,
        "problems": list(ENGINEERING_PROBLEMS),
        "algorithms": list(ALGORITHMS),
        "seeds": seeds,
        "runs_per_combination": runs,
        "population_size": population,
        "function_evaluations": fe,
        "total_runs": total,
        "penalty_factor": 1.0e8,
        "note": "Engineering results are a separate experiment from the 23-function unconstrained benchmark suite.",
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (output_dir / "engineering_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )

    print("\nEngineering experiments completed.")
    print(f"Results: {output_dir}")
    print(f"Raw runs: {output_dir / 'raw_runs.csv'}")
    print(f"Summary: {output_dir / 'summary.csv'}")
    print(f"Report: {output_dir / 'engineering_report.md'}")


def main():
    parser = argparse.ArgumentParser(description="Engineering design experiments")
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--fe", type=int)
    parser.add_argument("--population", type=int)
    args = parser.parse_args()
    execute(args.mode, args.runs, args.fe, args.population)


if __name__ == "__main__":
    main()
