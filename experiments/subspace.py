import sys
import os
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from joblib import Parallel, delayed
import statsmodels.formula.api as smf

root_dir = os.getcwd()
sys.path.append(os.path.join(root_dir, "src"))
import misscvxdyn.dgp as dgp
import misscvxdyn.utils as utils
import misscvxdyn.pgd as pgd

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
        traj_train, _ = dgp.traj_partial(p, T, n, Astar)

        traj_zero = np.nan_to_num(traj_train)

        Z = traj_zero[:-1, :].T
        Z_tilde = traj_zero[1:, :].T
        ZZ = Z @ Z.T
        G = ZZ - (1-p) * np.diag(np.diag(ZZ))
        C = Z_tilde @ Z.T

        gamma = 1 / (2 * p**2 * T * J**2)

        A0 = np.zeros((n,n))
        Ahat, iter_norm = pgd.pgd(A0 = A0, G = G, C = C, 
                                  proj = pgd.subspace_proj,
                                  proj_args = (Q, ),
                                  step_size = gamma, 
                                  max_iter = max_iter,
                                  tol = tol)

        err_abs = np.linalg.norm(Ahat - Astar, ord = "fro")
        err_rel = err_abs / np.linalg.norm(Astar, ord = "fro")
        lambda_min = np.linalg.eigvalsh(G)[0]

        converged = (
            iter_norm["step_norm"][-1] <= tol 
        )

        dict = {
        "lambda_min" : lambda_min,
        "err_rel" : err_rel,
        "converged" : converged,
        "n_iter" : len(iter_norm["step_norm"]),
        "final_step_norm" : iter_norm["step_norm"][-1]
        }

        dict_list.append(dict)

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

for config_idx, ((T, p, d), config_results) in enumerate(zip(param_grid, results)):
    for r, x in enumerate(config_results):
        rows.append({
            "T": T,
            "p" : p,
            "d" : d,
            "r" : r,
            "lambda_min" : x["lambda_min"],
            "err_rel" : x["err_rel"],
            "converged": x["converged"],
            "n_iter": x["n_iter"],
            "final_step_norm" : x["final_step_norm"]
        })

df = pd.DataFrame(rows)


fig, axes = plt.subplots(
    nrows=len(d_vals),
    ncols=len(p_vals),
    figsize=(12, 10),
    sharey=True,
    constrained_layout=True
)

for i, d in enumerate(d_vals):
    for j, p in enumerate(p_vals):

        ax = axes[i, j]

        for T in T_vals:

            g = df[
                (df["T"] == T)
                & (df["p"] == p)
                & (df["d"] == d)
            ]

            err = np.sort(g["err_rel"].to_numpy())
            cdf = np.arange(1, len(err) + 1) / len(err)

            ax.plot(
                err,
                cdf,
                label=rf"$T={T}$"
            )

        ax.set_title(rf"$p={p},\ d={d}$")
        ax.set_ylim(0, 1.02)

        if j == 0:
            ax.set_ylabel("Empirical CDF")

        if i == len(d_vals) - 1:
            ax.set_xlabel("Relative error")

        if i == 0 and j == len(p_vals) - 1:
            ax.legend()

plt.show()

summary = (
    df.groupby(["T", "p", "d"])["err_rel"].agg(
        median = "median",
        q05 = lambda x: x.quantile(0.05),
        q95 = lambda x: x.quantile(0.95)
    )
    .reset_index()
)

fig, axes = plt.subplots(
    len(d_vals), 
    len(p_vals),
    figsize = (12, 10),
    sharex = True,
    constrained_layout = True
)

for i, d in enumerate(d_vals):
    for j, p in enumerate(p_vals):

        ax = axes[i,j]
        g = summary[
            (summary["d"] == d) & (summary["p"] == p)
        ].sort_values("T")

        x = np.log(g["T"].to_numpy())
        y = np.log(g["median"].to_numpy())

        slope, intercept = np.polyfit(x, y, 1)
        alpha_hat = -slope

        ax.plot(
            g["T"],
            g["median"],
            marker = "o",
            label = "Median"
        )

        ax.fill_between(
            g["T"],
            g["q05"],
            g["q95"],
            alpha = 0.30,
            label = "5%-95%",
            color = "darkorange"
        )

        ax.set_xscale("log")
        ax.set_yscale("log")

        ax.set_title(rf"$p={p},\, d={d},\, \hat{{\alpha}}={alpha_hat:.2f}$")

        if j == 0:
            ax.set_ylabel("Relative error")

        if i == len(d_vals) - 1:
            ax.set_xlabel(r"$T$")

plt.show()








fig, axes = plt.subplots(
    nrows=len(d_vals),
    ncols=2,
    figsize=(12, 10),
    constrained_layout=True
)

for i, d in enumerate(d_vals):

    g_d = summary[summary["d"] == d].copy()

    # Joint regression for this d
    g_d["log_err"] = np.log(g_d["median"])
    g_d["log_T"] = np.log(g_d["T"])
    g_d["log_p"] = np.log(g_d["p"])

    model = smf.ols(
        "log_err ~ log_T + log_p",
        data=g_d
    ).fit()

    alpha_hat = -model.params["log_T"]
    beta_hat = -model.params["log_p"]

    # ---------------------------------------
    # LEFT: Median error versus T
    # ---------------------------------------

    ax = axes[i, 0]

    for p in p_vals:

        g = g_d[g_d["p"] == p].sort_values("T")

        T = g["T"].to_numpy()
        med = g["median"].to_numpy()

        line, = ax.plot(
            T,
            med,
            marker="o",
            linewidth=2,
            label=rf"$p={p}$"
        )

        ax.fill_between(
            T,
            g["q05"].to_numpy(),
            g["q95"].to_numpy(),
            color=line.get_color(),
            alpha=0.12
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xticks(T_vals)
    ax.set_xticklabels([str(T) for T in T_vals])
    ax.xaxis.set_minor_locator(NullLocator())

    ax.set_title(
        rf"$d={d},\ \hat{{\alpha}}={alpha_hat:.2f}$"
    )

    ax.set_ylabel("Median relative error")

    if i == len(d_vals) - 1:
        ax.set_xlabel(r"$T$")

    if i == 0:
        ax.legend(frameon=False)

    # ---------------------------------------
    # RIGHT: Normalized error versus p
    # ---------------------------------------

    ax = axes[i, 1]

    for T in T_vals:

        g = g_d[g_d["T"] == T].sort_values("p")

        p = g["p"].to_numpy()

        scaled_med = np.sqrt(T) * g["median"].to_numpy()

        ax.plot(
            p,
            scaled_med,
            marker="o",
            linewidth=2,
            label=rf"$T={T}$"
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xticks(p_vals)
    ax.set_xticklabels([str(p) for p in p_vals])
    ax.xaxis.set_minor_locator(NullLocator())

    ax.set_title(
        rf"$d={d},\ \hat{{\beta}}={beta_hat:.2f}$"
    )

    ax.set_ylabel(r"$\sqrt{T}\times$ median error")

    if i == len(d_vals) - 1:
        ax.set_xlabel(r"$p$")

    if i == 0:
        ax.legend(frameon=False)

plt.show()
