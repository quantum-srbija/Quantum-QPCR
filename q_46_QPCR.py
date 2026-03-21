"""
QPCR - Quantum Principal Component Regression
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
LAMBDA_REG = 0.01
NUM_COMPONENTS = 4


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def compute_quantum_kernel():
    n_states = 1 << NUM_QUBITS
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)

    statevectors = []
    for v in range(n_states):
        feat = value_to_features(v)
        circ = fmap.assign_parameters(feat)
        sv = Statevector.from_instruction(circ)
        statevectors.append(sv)

    K = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(i, n_states):
            fid = abs(statevectors[i].inner(statevectors[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid

    return K


def quantum_principal_component_regression(K, Y, n_comp=NUM_COMPONENTS,
                                            lam=LAMBDA_REG):
    n = K.shape[0]
    n_targets = Y.shape[1]

    K_centered = K.copy()
    row_mean = K_centered.mean(axis=0)
    col_mean = K_centered.mean(axis=1, keepdims=True)
    total_mean = K_centered.mean()
    K_centered = K_centered - row_mean - col_mean + total_mean

    eigvals, eigvecs = np.linalg.eigh(K_centered)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    eigvals_pos = eigvals[:n_comp]
    eigvecs_sel = eigvecs[:, :n_comp]

    scores = K_centered @ eigvecs_sel

    variance_explained = eigvals_pos / eigvals[eigvals > 0].sum()

    Preds = np.zeros((n, n_targets))
    for t in range(n_targets):
        y = Y[:, t]
        S = scores
        beta = np.linalg.solve(
            S.T @ S + lam * np.eye(n_comp), S.T @ y)
        Preds[:, t] = S @ beta

    return Preds, variance_explained


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    print(f"\n--- Kvantni kernel (ZZFeatureMap, {NUM_QUBITS}q, reps=1) ---")
    K = compute_quantum_kernel()
    print(f"  Kernel matrica: {K.shape}, rang: {np.linalg.matrix_rank(K)}")

    n_states = 1 << NUM_QUBITS
    Y = np.zeros((n_states, 7))
    for pos in range(7):
        Y[:, pos] = build_empirical(draws, pos)

    print(f"\n--- QPCR: {NUM_COMPONENTS} glavne komponente, "
          f"7 pozicija simultano ---")

    Preds, var_expl = quantum_principal_component_regression(K, Y)

    print(f"  Varijansa objasnjenja: "
          f"{' '.join(f'{v:.3f}' for v in var_expl)}")
    print(f"  Ukupno objasnjeno: {var_expl.sum():.3f}")

    dists = []
    for pos in range(7):
        pred = Preds[:, pos].copy()
        pred = pred - pred.min()
        if pred.sum() > 0:
            pred /= pred.sum()
        dists.append(pred)

        mse = np.mean((pred - Y[:, pos]) ** 2)
        top_idx = np.argsort(pred)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{pred[i]:.3f}" for i in top_idx)
        print(f"  Poz {pos+1}: MSE={mse:.6f}  {info}")

    corr_matrix = np.corrcoef(Preds.T)
    print(f"\n  Korelacija medju pozicijama (prosek): "
          f"{(corr_matrix.sum() - 7) / 42:.3f}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QPCR, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()


"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Kvantni kernel (ZZFeatureMap, 5q, reps=1) ---
  Kernel matrica: (32, 32), rang: 32

--- QPCR: 4 glavne komponente, 7 pozicija simultano ---
  Varijansa objasnjenja: 0.049 0.046 0.045 0.042
  Ukupno objasnjeno: 0.182
  Poz 1: MSE=0.001548  4:0.078 | 3:0.071 | 5:0.061
  Poz 2: MSE=0.000711  6:0.083 | 5:0.077 | 7:0.068
  Poz 3: MSE=0.000422  20:0.048 | 9:0.043 | 16:0.043
  Poz 4: MSE=0.000272  23:0.058 | 17:0.057 | 27:0.048
  Poz 5: MSE=0.000391  18:0.064 | 24:0.061 | 28:0.053
  Poz 6: MSE=0.000817  17:0.046 | 19:0.045 | 25:0.043
  Poz 7: MSE=0.002062  18:0.059 | 38:0.055 | 7:0.050

  Korelacija medju pozicijama (prosek): -0.105

==================================================
Predikcija (QPCR, deterministicki, seed=39):
[4, 6, 20, 23, 24, 25, 38]
==================================================
"""


"""
QPCR - Quantum Principal Component Regression

Isti kvantni kernel (ZZFeatureMap, 5 qubita)
Centrira kernel matricu pa izvlaci 4 glavne komponente (eigenvektori sa najvecim eigenvalues)
Sve 7 pozicija se fituju simultano u reduciranom prostoru - model vidi medjusobne korelacije
Pokazuje koliko varijanse svaka komponenta objasnjava
Racuna i korelaciju izmedju predikcija za razlicite pozicije
Ridge regularizacija u reduciranom prostoru
Deterministicki, brz
"""
