"""Run every strategy, surrogate and seed, and save the results to results/*.csv.

Run with: python run_experiments.py  (about half an hour on a laptop)
"""

import os

# Using every core makes the GP's matrix maths several times slower on WSL. Must be set before importing numpy.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import warnings
from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from tqdm import tqdm

import active_learning as al

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RESULTS = Path(__file__).parent / "results"
SEEDS = range(10)
KAPPA_SEEDS = range(5)
TASKS = {
    "A": ["random", "uncertainty"],
    "B": ["random", "greedy", "ucb", "ei"],
}


def run(task, data, strategy, surrogate, seed, kappa=al.KAPPA):
    extra = (dict(X_test=data["X_test"], y_test=data["y_test"]) if task == "A"
             else dict(top_mask=data["top_mask"]))
    records, measured = al.run_loop(data["X_pool"], data["y_pool"], strategy, surrogate, seed,
                                    kappa=kappa, **extra)
    label = dict(task=task, surrogate=surrogate, strategy=strategy, seed=seed, kappa=kappa)
    curve = [{**label, **r} for r in records]
    picks = [{**label, "order": i, "row": int(data["pool_index"][j])} for i, j in enumerate(measured)]
    return curve, picks


def main():
    RESULTS.mkdir(exist_ok=True)
    df, log = al.load_pool()
    for step, n in log.items():
        print(f"{n:6d}  {step}")
    pd.Series(log, name="molecules").to_csv(RESULTS / "cleaning.csv")
    df[["inchikey", "smiles", "logS", "scaffold"]].to_csv(RESULTS / "pool.csv", index_label="row")

    for task, strategies in TASKS.items():
        data = al.prepare(df, task)
        curves, picks = [], []
        settings = list(product(al.SURROGATES, strategies, SEEDS))
        for surrogate, strategy, seed in (bar := tqdm(settings, desc=f"Task {task}", unit="run")):
            bar.set_postfix_str(f"{surrogate} {strategy} seed {seed}")
            c, p = run(task, data, strategy, surrogate, seed)
            curves += c
            picks += p
        pd.DataFrame(curves).to_csv(RESULTS / f"task_{task.lower()}.csv", index=False)
        pd.DataFrame(picks).to_csv(RESULTS / f"picks_{task.lower()}.csv", index=False)

    # Sensitivity of UCB to kappa (kappa = 2 is already in task_b.csv)
    data = al.prepare(df, "B")
    curves = []
    settings = list(product(al.SURROGATES, [0.5, 1.0, 4.0], KAPPA_SEEDS))
    for surrogate, kappa, seed in (bar := tqdm(settings, desc="Kappa check", unit="run")):
        bar.set_postfix_str(f"{surrogate} kappa {kappa} seed {seed}")
        curves += run("B", data, "ucb", surrogate, seed, kappa)[0]
    pd.DataFrame(curves).to_csv(RESULTS / "kappa.csv", index=False)


if __name__ == "__main__":
    main()
