import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import misscvxdyn.dgp as dgp
import misscvxdyn.pgd as pgd
import misscvxdyn.utils as utils

p_vals = [0.3, 0.5, 0.9]
T_vals = [50, 250, 500, 1000]
d_vals = [5, 15, 30]
seed = 1234
n = 100
param_grid = list(itertools.product(T_vals, p_vals, d_vals))
R = 500

rng = np.random.default_rng(seed = 17)
Astar = []
Q_list = []
Jstar = []

for d in d_vals:
    G = rng.normal(size = (n**2, d))
    Q, _ = np.linalg.qr(G)
    B_list = [
        Q[:, j].reshape((n,n), order = "F")
        for j in range(d)
    ]
    rng2 = np.random.default_rng(seed = 18)
    theta_tilde = rng2.normal(size = d)
    theta = theta_tilde / np.linalg.norm(theta_tilde)
    Astar_raw = sum(theta[j] * B_list[j] for j in range(d))
    rho = 0.8
    c = rho / np.linalg.norm(Astar_raw, ord = 2)
    Astar.append(c * Astar_raw)
    Jstar.append(utils.estimate_J(A = c * Astar_raw, K = 50))
    Q_list.append(Q)



def run_one_config(T, p, n, Astar, Q, J, R, max_iter = 500, tol = 1e-8, seed = None):

    assert Astar.shape == (n, n), (
        f"Astar has shape {Astar.shape}, expected {(n, n)}"
    )

    assert Q.shape[0] == n**2, (
        f"Q has shape {Q.shape}, expected first dimension {n**2}"
    )

    assert np.ndim(J) == 0, (
        f"J should be scalar, got shape {np.shape(J)}"
    )

    if seed is not None:
        np.random.seed(seed)

    dict_list = []

    for r in range(R):
        traj_train, S = dgp.traj_partial(p, T, n, Astar)
        traj_zero = np.nan_to_num(traj_train)
        p_hat = np.mean(S)

        Z = traj_zero[:-1, :].T
        Z_tilde = traj_zero[1:, :].T
        ZZ = Z @ Z.T
        diag_ZZ = np.diag(np.diag(ZZ))
        C = Z_tilde @ Z.T

        probabilities = {
            "p" : p,
            "p_hat" : p_hat,
            "biased" : 1.0
        }

        row = {"p_hat" : p_hat}

        for method, q in probabilities.items():

            if q == 0:
                raise ValueError("Observed probability is zero")

            G = ZZ - (1 - q) * diag_ZZ
            gamma = 1 / (2 * q**2 * T * J**2)

            Ahat, iter_norm = pgd.pgd(
                A0 = np.zeros((n,n)),
                G = G,
                C = C,
                proj = pgd.subspace_proj,
                proj_args = (Q,),
                step_size = gamma,
                max_iter = max_iter,
                tol = tol
            )

            steps = iter_norm["step_norm"]

            row[f"err_rel_{method}"] = (
                np.linalg.norm(Ahat - Astar, ord = "fro") /
                np.linalg.norm(Astar, ord = "fro")
            )

            row[f"lambda_min_{method}"] = np.linalg.eigvalsh(G)[0]
            row[f"converged_{method}"] = steps[-1] <= tol
            row[f"n_iter_{method}"] = len(steps)
            row[f"final_step_norm_{method}"] = steps[-1]

        dict_list.append(row)

    return dict_list

d_to_idx = {d: i for i, d in enumerate(d_vals)}
seed_seq = np.random.SeedSequence(1234)
child_seeds = seed_seq.spawn(len(param_grid))


results = Parallel(
    n_jobs = -2,
    backend = "loky",
    verbose = 10,
)(
    delayed(run_one_config)(
        T,
        p,
        n, 
        Astar[d_to_idx[d]],
        Q_list[d_to_idx[d]],
        Jstar[d_to_idx[d]], 
        R, 
        max_iter = 500,
        tol = 1e-8,
        seed = child_seeds[i].generate_state(1)[0]
    )
    for i, (T, p, d) in enumerate(param_grid)
)

rows = []

for (T, p, d), config_results in zip(param_grid, results):
    for r, x in enumerate(config_results):
        rows.append({
            "T": T,
            "p": p,
            "d": d,
            "r": r,
            **x
        })

df = pd.DataFrame(rows)
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(parents=True, exist_ok=True)
df.to_csv(output_dir / "subspace.csv", index=False)
