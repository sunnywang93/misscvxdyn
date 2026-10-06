import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

import misscvxdyn.dgp as dgp
import misscvxdyn.pgd as pgd
import misscvxdyn.utils as utils

n = 100
T_vals = [100, 200, 400]
p_vals = [0.3, 0.5, 0.9]
L_vals = [1.0, 1.5]
lambda_mix = 0.3
rho_max = 0.8
proj_tol = 1e-4
pgd_tol = 1e-3
pgd_max_iter = 350


param_grid = list(itertools.product(T_vals, p_vals, L_vals))

ground_truth = {}
seed_Astar = 17

alpha = 0.3
rng = np.random.default_rng(seed_Astar)
a0 = rng.normal(size=n)
a0 -= a0.mean()
a0 /= np.linalg.norm(a0)
a = alpha * a0

Astar_dict, rho_dict, n_attempts = dgp.piecewise_linear_matrix(
    n = n,
    a = a, 
    lambda_= lambda_mix,
    L_vals = L_vals,
    T_vals = T_vals,
    rho_max = rho_max,
    seed = seed_Astar
)

for T in T_vals:
    for L in L_vals:
        Astar = Astar_dict[(T, L)]
        rho_star = rho_dict[(T, L)]
        Jstar = utils.estimate_J(Astar, K = 50)

        ground_truth[(T, L)] = {
            "Astar" : Astar,
            "Jstar" : Jstar,
            "rho_star" : rho_star,
            "n_attempts" : n_attempts
        }



def run_one_replication(
    rep, 
    T, 
    p, 
    L, 
    ground_truth,
    seed, 
    proj_tol,
    pgd_tol,
    pgd_max_iter
):

    Astar = ground_truth[(T, L)]["Astar"]
    Jstar = ground_truth[(T, L)]["Jstar"]

    n = Astar.shape[0]

    np.random.seed(seed)

    traj_train, _ = dgp.traj_partial(
        p, 
        T, 
        n, 
        Astar
    )

    traj_zero = np.nan_to_num(traj_train)

    Z = traj_zero[:-1, :].T
    Z_tilde = traj_zero[1:, :].T

    ZZ = Z @ Z.T

    G = ZZ - (1-p) * np.diag(np.diag(ZZ))

    C = Z_tilde @ Z.T

    gamma = 1 / (2 * p**2 * T * Jstar**2)

    A0 = np.zeros((n, n))

    Ahat, hist = pgd.pgd(
        A0 = A0,
        G = G,
        C = C,
        proj = pgd.lipschitz_brute,
        proj_args = (L, T, proj_tol),
        step_size = gamma,
        max_iter = pgd_max_iter, 
        tol = pgd_tol
    )

    err_abs = np.linalg.norm(
        Ahat - Astar,
        ord = "fro"
    )

    err_rel = err_abs / np.linalg.norm(Astar, ord = "fro")

    lambda_min = np.linalg.eigvalsh(G)[0]

    final_step_norm = hist["step_norm"][-1]
    n_iter = len(hist["step_norm"])

    converged = (
        final_step_norm <= pgd_tol
    )

    max_lip_diff = np.max(
        np.abs(np.diff(Ahat, axis = 1))
    )

    return {
        "rep" : rep,
        "T" : T,
        "p" : p,
        "L" : L,
        "err_abs" : err_abs,
        "err_rel" : err_rel,
        "lambda_min" : lambda_min,
        "gamma" : gamma,
        "Jstar" : Jstar,
        "rho_star" : ground_truth[(T, L)]["rho_star"],
        "n_attempts_Astar" : ground_truth[(T, L)]["n_attempts"],
        "n_iter" : n_iter,
        "final_step_norm" : final_step_norm,
        "converged" : converged,
        "max_lip_diff" : max_lip_diff
    }

R = 200
jobs = []

for rep in range(R):
    for T, p, L in param_grid:
        jobs.append((rep, T, p , L))


base_seed = 1997
seed_seq_rep = np.random.SeedSequence(base_seed)
child_seeds = seed_seq_rep.spawn(len(jobs))

job_seeds = [
    int(ss.generate_state(1)[0])
    for ss in child_seeds
]

with parallel_config(
    backend = "loky",
    inner_max_num_threads=1
):
    results = Parallel(
        n_jobs = -1,
        verbose = 10
    )(
        delayed(run_one_replication)(
            rep = rep,
            T = T,
            p = p,
            L = L,
            ground_truth = ground_truth, 
            seed = seed,
            proj_tol = proj_tol,
            pgd_tol = pgd_tol,
            pgd_max_iter = pgd_max_iter
        )
        for (rep, T, p, L), seed in zip(jobs, job_seeds)
    )

df = pd.DataFrame(results)

err_summary = (
    df.groupby(["T", "p", "L"])["err_abs"]
      .agg(
          median="median",
          q25=lambda x: x.quantile(0.25),
          q75=lambda x: x.quantile(0.75),
      )
      .reset_index()
)

L_values = sorted(df["L"].unique())
p_values = sorted(df["p"].unique())
T_values = sorted(df["T"].unique())

fig, axes = plt.subplots(
    nrows=1,
    ncols=len(L_values),
    figsize=(6.5, 4.0),
    sharey=False
)


if len(L_values) == 1:
    axes = [axes]

titles = {
    L: rf"$L = {L}$"
    for L in L_values
}

for ax, L in zip(axes, L_values):

    sub = err_summary[err_summary["L"] == L]

    for p in p_values:
        tmp = sub[sub["p"] == p].sort_values("T")

        Tvals = tmp["T"].to_numpy()
        med = tmp["median"].to_numpy()
        q25 = tmp["q25"].to_numpy()
        q75 = tmp["q75"].to_numpy()

        ax.plot(
            Tvals,
            med,
            marker="o",
            label=f"p = {p}"
        )

        ax.fill_between(
            Tvals,
            q25,
            q75,
            alpha=0.2
        )

    ax.set_xlabel(r"$T$", fontsize = 12)
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.set_xticks(T_values)
    ax.set_title(titles[L], fontsize = 14)

axes[0].set_ylabel(
    r"$\|\widehat A - A^\star\|_F$",
    fontsize = 12
)

for ax in axes:
    ax.legend()

axes[0].set_yticks([0.5, 1, 2, 3])
axes[0].set_yticklabels(["0.5", "1", "2", "3"])

fig.tight_layout()
plt.show()




# ===================================================================================
print(
    df.groupby(["T", "p", "L"])
      [["err_abs", "err_rel", "n_iter", "gamma"]]
      .median()
)

for (T, L), gt in ground_truth.items():
    Astar = gt["Astar"]

    print(
        T, L,
        "rho =", gt["rho_star"],
        "spec_norm =", np.linalg.norm(Astar, 2),
        "J =", gt["Jstar"]
    )

g_diag = (
    df.groupby(["T", "p", "L"])
      .agg(
          median_lambda_min=("lambda_min", "median"),
          frac_negative=("lambda_min", lambda x: np.mean(x < 0)),
      )
)

print(g_diag)

fig.savefig(
   "experiments/lipschitz.pgf",
   bbox_inches = "tight"
)

#df.to_csv('experiments/df_lipschitz.csv')