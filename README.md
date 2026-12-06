# Active learning for aqueous solubility

If every solubility measurement were an expensive experiment, how many could be saved by letting a model choose which molecule to measure next? This repo simulates that loop on AqSolDB, the way a self-driving lab uses a model to pick its next experiment.

**Results.** For finding the most soluble molecules, measuring whatever a random forest predicted to be most soluble found 36 of the 88 targets (41%) after 100 measurements. Random choice found 1. But a rule with no model at all, measuring the smallest molecules first, found 25 by then and had caught up by 300 measurements (66 against 66), because the most soluble molecules in mol/L are mostly very small. For learning a model that predicts solubility well, choosing the most uncertain molecule did no better than choosing at random.

![Share of the top-1% most soluble molecules found against number measured](results/fig2_task_b_top.png)

## Method

**Data.** AqSolDB ([Sorkun et al., 2019](https://doi.org/10.1038/s41597-019-0151-1)), downloaded from the authors' GitHub on first run.

| Step | Molecules left |
| --- | --- |
| Raw rows | 9,982 |
| Remove salts and mixtures (SMILES containing `.`) | 8,884 |
| Remove SMILES RDKit cannot parse | 8,882 |
| Remove compounds with no carbon | 8,791 |
| Merge duplicate InChIKeys (mean logS) | 8,791 (none found) |

**Features.** The 25 RDKit descriptors from my [Molecule Property Explorer](https://github.com/Ash679-ux/Molecule-Property-Explorer) (molecular weight, Crippen logP, TPSA, ring and element counts, P=O count and so on), standardised.

**The loop.** Each simulated campaign starts with 20 random molecules. In each round a model is fitted to everything measured so far, it scores every unmeasured molecule, and the top 5 are measured next (robots work in batches). This repeats until 300 molecules have been measured. Every setting was run with 10 random seeds, and the figures show the mean with one standard deviation shaded.

**Models.** A Gaussian process (Matérn ν = 2.5 kernel plus a white-noise term) and a random forest (200 trees, with the spread across trees used as the uncertainty). Running both shows whether a result depends on the choice of model.

**Two tasks.**

- **Task A, learn a model.** 20% of molecules are held out as a test set, split by Murcko scaffold so that no ring system appears on both sides. The loop never sees them. Strategies: random, and uncertainty (measure the molecule the model is least sure about).
- **Task B, find the best molecules.** The targets are the top 1% by logS (88 molecules, logS ≥ 1.08). Strategies: random, greedy (highest predicted logS), upper confidence bound (mean + 2 × standard deviation) and expected improvement. The baseline 'smallest first' measures molecules in order of heavy-atom count, with ties broken at random (mean of 10 orderings). It needs no measurements to decide.

## Results

### Task B: finding the most soluble molecules

Top-1% molecules found, out of 88 (mean of 10 seeds):

| Strategy | Model | After 100 measured | After 300 measured |
| --- | --- | --- | --- |
| Greedy | Random forest | 36.3 | 66.1 (sd 6.4) |
| Greedy | Gaussian process | 27.3 | 59.5 (sd 7.6) |
| Smallest first | none | 25.3 | 65.8 |
| Expected improvement | Random forest | 18.9 | 43.6 (sd 14.1) |
| Expected improvement | Gaussian process | 11.4 | 42.0 (sd 7.8) |
| UCB (κ = 2) | Random forest | 13.8 | 36.9 (sd 13.0) |
| UCB (κ = 2) | Gaussian process | 9.0 | 39.4 (sd 9.5) |
| Random | none | 1.3 | 2.8 (sd 1.5) |

- Greedy with either model found more targets in 30 measurements than random choice did in 300.
- The top-1% molecules have a median of 5 heavy atoms, against 15 for the whole set. logS is in mol/L, so small polar molecules dominate the top. Greedy picked molecules with a median of 6 heavy atoms, so much of what the models learn is this size trend. The random forest learns it quickly enough to stay ahead of the size rule until about 300 measurements. The Gaussian process never clearly beats it. Ranking by lowest Crippen logP instead of size found only 4 targets in 300 measurements.
- Exploring did not pay off on this budget. Greedy beat both strategies that add a bonus for uncertainty, and a smaller κ in UCB always did better (seeds 0–4, targets found at 300):

  | κ | 0.5 | 1 | 2 | 4 |
  | --- | --- | --- | --- | --- |
  | Gaussian process | 57.8 | 49.8 | 43.0 | 32.2 |
  | Random forest | 69.8 | 67.6 | 32.2 | 13.6 |

### Task A: learning a model

![Test RMSE against number measured](results/fig1_task_a_rmse.png)

Test RMSE in log units (mean of 10 seeds):

| Measured | GP, random | GP, uncertainty | RF, random | RF, uncertainty |
| --- | --- | --- | --- | --- |
| 50 | 1.59 | 1.38 | 1.44 | 1.59 |
| 100 | 1.43 | 1.39 | 1.31 | 1.46 |
| 200 | 1.29 | 1.31 | 1.23 | 1.25 |
| 300 | 1.24 (sd 0.06) | 1.26 (sd 0.06) | 1.19 (sd 0.04) | 1.23 (sd 0.05) |

Uncertainty sampling helped the Gaussian process early on (1.38 against 1.59 at 50 measurements), but the two curves had merged by about 160. For the random forest it was worse until about 150. By 300 the two strategies were within about one standard deviation of each other for both models.

The molecules it picked explain part of this. Uncertainty sampling chose larger and less soluble molecules than random choice (median 24–26 heavy atoms against 14, mean logS −4.4 to −4.5 against −2.7). It spent its measurements on the edges of descriptor space, which the scaffold-split test set rarely reaches. The Tanimoto similarity of picked molecules to the 20 starting ones was only a little lower than for random picks (0.17–0.19 against 0.21, Morgan radius 2), so the picks were not wildly unusual molecules, just larger ones.

### Measurement noise

2,236 compounds in AqSolDB were measured by more than one source. The standard deviation between sources has a median of 0.13 log units and a mean of 0.30, and 19% are above 0.5. All test errors here are around 1.2, well above that, so with 300 measurements the models are limited by how little they have seen, not by noise in the data. The dotted line in the Task A figure marks the median.

All of these numbers are generated by `make_figures.py` and written to `results/summary.md`.

## Limitations

- A real lab can't choose from a fixed list of 8,791 molecules that already exist, and different measurements cost different amounts. Here every molecule is available and every measurement costs the same.
- The Task B target rewards small molecules because logS is a molar quantity. On a property not so tied to size the comparison with a simple rule could come out differently, which is why the size rule is in the figure.
- Each batch of 5 is simply the top 5 by score. The selection doesn't account for the batch members being similar to each other, so a batch can spend several measurements on near-duplicates.
- The Gaussian process uses one length scale for all 25 descriptors and is fitted without restarts. A kernel with a length scale per descriptor might give better uncertainties.
- The spread across random forest trees is a rough guide to uncertainty, not a calibrated one.
- κ was tested at four values with 5 seeds. The batch size (5) and starting set size (20) were fixed and not varied.

## How to run it

1. Clone the repo and set up an environment:
   ```
   git clone https://github.com/Ash679-ux/active-learning-solubility.git
   cd active-learning-solubility
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the tests (AqSolDB downloads to `data/` on first use):
   ```
   pytest -q
   ```
3. Run every setting and seed. This took about 17 minutes on a laptop and writes CSVs to `results/`:
   ```
   python run_experiments.py
   ```
4. Make the figures and `results/summary.md`:
   ```
   python make_figures.py
   ```

| File | What it does |
| --- | --- |
| `active_learning.py` | Data cleaning, descriptors, scaffold split, the two models, the selection strategies and the loop |
| `run_experiments.py` | Runs every task, model, strategy and seed, plus the κ check |
| `make_figures.py` | Figures, the size baseline and the summary numbers |
| `tests/test_loop.py` | Checks that the test set is never offered, no molecule is picked twice and a fixed seed gives the same run |
