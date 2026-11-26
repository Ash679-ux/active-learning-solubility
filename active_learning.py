"""Active learning on aqueous solubility: data, surrogates, selection strategies and the loop.

The descriptor code is copied from chem_utils.py in Molecule-Property-Explorer, so the
25 features match that app.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

DATA_DIR = Path(__file__).parent / "data"
AQSOLDB_CSV = DATA_DIR / "aqsoldb.csv"
AQSOLDB_URL = "https://raw.githubusercontent.com/mcsorkun/AqSolDB/master/results/data_curated.csv"

N_START = 20
BATCH = 5
BUDGET = 300
KAPPA = 2.0
TEST_FRACTION = 0.2
TOP_FRACTION = 0.01


# Descriptors (from Molecule-Property-Explorer/chem_utils.py)

ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I"]
PHOSPHORYL = [Chem.MolFromSmarts("[#15]=[#8]"), Chem.MolFromSmarts("[#15+]-[#8-]")]
THIOPHOSPHORYL = [Chem.MolFromSmarts("[#15]=[#16]"), Chem.MolFromSmarts("[#15+]-[#16-]")]


def count_matches(mol, patterns):
    return sum(len(mol.GetSubstructMatches(p)) for p in patterns)


def featurize(mol):
    """The 25 descriptors used by the Explorer's model."""
    heavy = mol.GetNumHeavyAtoms()
    counts = dict.fromkeys(ELEMENTS, 0)
    for atom in mol.GetAtoms():
        if atom.GetSymbol() in counts:
            counts[atom.GetSymbol()] += 1
    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Crippen.MolLogP(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "RotBonds": Lipinski.NumRotatableBonds(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "AromProp": sum(a.GetIsAromatic() for a in mol.GetAtoms()) / heavy if heavy else 0.0,
        "nPO": count_matches(mol, PHOSPHORYL),
        "nPS": count_matches(mol, THIOPHOSPHORYL),
        "FracCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "AromRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "Rings": rdMolDescriptors.CalcNumRings(mol),
        "MolMR": Crippen.MolMR(mol),
        "HeavyAtoms": heavy,
        "LabuteASA": rdMolDescriptors.CalcLabuteASA(mol),
        "BertzCT": Descriptors.BertzCT(mol),
        **{f"n{el}": n for el, n in counts.items()},
    }


FEATURES = list(featurize(Chem.MolFromSmiles("C")))


# Data

def load_pool(path=AQSOLDB_CSV, verbose=False):
    """Cleaned AqSolDB with features and scaffolds. Each filter is logged in the returned dict."""
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        pd.read_csv(AQSOLDB_URL).to_csv(path, index=False)
    raw = pd.read_csv(path)
    log = {"raw rows": len(raw)}

    df = raw[["SMILES", "Solubility"]].rename(columns={"SMILES": "smiles", "Solubility": "logS"})
    df = df[~df["smiles"].str.contains(".", regex=False)]
    log["after removing salts and mixtures (SMILES with '.')"] = len(df)

    df = df.assign(mol=df["smiles"].apply(Chem.MolFromSmiles)).dropna(subset=["mol"])
    log["after removing SMILES RDKit cannot parse"] = len(df)

    has_carbon = df["mol"].apply(lambda m: any(a.GetSymbol() == "C" for a in m.GetAtoms()))
    df = df[has_carbon]
    log["after removing compounds with no carbon"] = len(df)

    df = df.assign(inchikey=df["mol"].apply(Chem.MolToInchiKey))
    df = df[df["inchikey"] != ""]
    df = (df.groupby("inchikey", sort=False)
            .agg(smiles=("smiles", "first"), mol=("mol", "first"), logS=("logS", "mean"))
            .reset_index())
    log["after merging duplicate InChIKeys (mean logS)"] = len(df)

    df["scaffold"] = df["mol"].apply(lambda m: MurckoScaffold.MurckoScaffoldSmiles(mol=m))
    X = pd.DataFrame([featurize(m) for m in df["mol"]], columns=FEATURES)
    df = pd.concat([df.reset_index(drop=True), X], axis=1)
    if verbose:
        for step, n in log.items():
            print(f"{n:6d}  {step}")
    return df, log


def scaffold_split(df, test_fraction=TEST_FRACTION, seed=0):
    """Boolean mask of test molecules: whole Murcko scaffolds go to the test set at random.

    Acyclic molecules share the empty scaffold, a group far larger than any other, so
    they always stay in the pool rather than letting one draw decide the test set.
    """
    rng = np.random.default_rng(seed)
    groups = df.groupby("scaffold").indices
    names = [s for s in groups if s != ""]
    rng.shuffle(names)
    target = test_fraction * len(df)
    test = np.zeros(len(df), dtype=bool)
    for name in names:
        if test.sum() >= target:
            break
        test[groups[name]] = True
    return test


# Surrogates: each returns predicted mean and standard deviation for the candidates

def fit_predict_gp(X_train, y_train, X_cand, seed):
    kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=3.0, length_scale_bounds=(1e-1, 1e2), nu=2.5)
              + WhiteKernel(0.1, (1e-4, 1.0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)
    gp.fit(X_train, y_train)
    return gp.predict(X_cand, return_std=True)


def fit_predict_rf(X_train, y_train, X_cand, seed):
    rf = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    per_tree = np.stack([tree.predict(X_cand) for tree in rf.estimators_])
    return per_tree.mean(axis=0), per_tree.std(axis=0)


SURROGATES = {"GP": fit_predict_gp, "RF": fit_predict_rf}


# Selection strategies: score every unmeasured candidate, the top BATCH are measured next

def expected_improvement(mean, std, best, xi=0.01):
    std = np.maximum(std, 1e-9)
    z = (mean - best - xi) / std
    return (mean - best - xi) * norm.cdf(z) + std * norm.pdf(z)


def score(strategy, mean, std, y_measured, rng, kappa=KAPPA):
    if strategy == "random":
        return rng.random(len(mean))
    if strategy == "uncertainty":
        return std
    if strategy == "greedy":
        return mean
    if strategy == "ucb":
        return mean + kappa * std
    if strategy == "ei":
        return expected_improvement(mean, std, y_measured.max())
    raise ValueError(f"unknown strategy {strategy}")


def run_loop(X_pool, y_pool, strategy, surrogate, seed, X_test=None, y_test=None, top_mask=None,
             n_start=N_START, batch=BATCH, budget=BUDGET, kappa=KAPPA):
    """One simulated campaign. Returns (per-round records, measured pool indices in order).

    Only rows of X_pool can ever be measured. After each round it records the test RMSE
    (if a test set is given) and how many top molecules have been found (if top_mask is given).
    """
    rng = np.random.default_rng(seed)
    measured = list(rng.choice(len(y_pool), size=n_start, replace=False))
    fit_predict = SURROGATES[surrogate]
    records = []
    while True:
        idx = np.array(measured)
        X_m, y_m = X_pool[idx], y_pool[idx]
        candidates = np.setdiff1d(np.arange(len(y_pool)), idx)

        rec = {"n_measured": len(idx), "best_logS": y_m.max()}
        if top_mask is not None:
            rec["top_found"] = int(top_mask[idx].sum())
        need_test = X_test is not None
        done = len(idx) >= budget
        if need_test and (done or strategy == "random"):
            mean_test, _ = fit_predict(X_m, y_m, X_test, seed)
            rec["test_rmse"] = float(np.sqrt(np.mean((mean_test - y_test) ** 2)))
        if done:
            records.append(rec)
            return records, measured

        if strategy == "random":
            mean = std = np.zeros(len(candidates))
        elif need_test:
            # One fit gives predictions for both the test set and the candidates.
            mean_all, std_all = fit_predict(X_m, y_m, np.vstack([X_test, X_pool[candidates]]), seed)
            n_test = len(y_test)
            rec["test_rmse"] = float(np.sqrt(np.mean((mean_all[:n_test] - y_test) ** 2)))
            mean, std = mean_all[n_test:], std_all[n_test:]
        else:
            mean, std = fit_predict(X_m, y_m, X_pool[candidates], seed)
        records.append(rec)

        scores = score(strategy, mean, std, y_m, rng, kappa)
        picks = candidates[np.argsort(-scores, kind="stable")[:min(batch, budget - len(idx))]]
        measured.extend(picks.tolist())


def prepare(df, task):
    """Standardised features and targets for a task. Task A also returns the held-out test set."""
    X = df[FEATURES].to_numpy(float)
    y = df["logS"].to_numpy(float)
    if task == "A":
        test = scaffold_split(df)
        scaler = StandardScaler().fit(X[~test])
        return dict(X_pool=scaler.transform(X[~test]), y_pool=y[~test], pool_index=np.flatnonzero(~test),
                    X_test=scaler.transform(X[test]), y_test=y[test])
    threshold = np.quantile(y, 1 - TOP_FRACTION)
    return dict(X_pool=StandardScaler().fit_transform(X), y_pool=y, pool_index=np.arange(len(y)),
                top_mask=y >= threshold, threshold=threshold)
