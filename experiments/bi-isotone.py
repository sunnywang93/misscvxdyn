import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

import misscvxdyn.dgp as dgp
import misscvxdyn.pgd as pgdmod
import misscvxdyn.utils as utils

p_vals = [0.3, 0.5, 0.9]
T_vals = [50, 100, 200]
block_shapes = [
    (2, 2),
    (5, 5)
]
param_grid = list(itertools.product(T_vals, p_vals, block_shapes))

n = 100
rho_star = 0.8

seed = 17
seed_seq = np.random.SeedSequence(seed)
child_seeds_Astar = seed_seq.spawn(len(block_shapes))

ground_truth = {}

for (kr, kc), ss in zip(block_shapes, child_seeds_Astar):

    seed = int(ss.generate_state(1)[0])

    Astar, Theta, _ = dgp.block_isotonic_matrix(
        n = n,
        kr = kr,
        kc = kc,
        rho_target = rho_star,
        seed = seed,
        positive = True
    )
    
    Jstar = utils.estimate_J(Astar, K = 50)

    ground_truth[(kr, kc)] = {
        "Astar": Astar,
        "Theta": Theta,
        "Jstar": Jstar
    }
    
def run_one_replication(rep, T, p, kr, kc, ground_truth, seed, 
                        proj_tol, proj_max_iter, pgd_tol, pgd_max_iter):


    Astar = ground_truth[(kr, kc)]["Astar"]
    Jstar = ground_truth[(kr, kc)]["Jstar"]

    n = Astar.shape[0]

    np.random.seed(seed)
    traj_train, _ = dgp.traj_partial(p, T, n, Astar)

    traj_zero = np.nan_to_num(traj_train)

    Z = traj_zero[:-1, :].T
    Z_tilde = traj_zero[1:, :].T
    ZZ = Z @ Z.T
    G = ZZ - (1-p) * np.diag(np.diag(ZZ))
    C = Z_tilde @ Z.T

    gamma = 1 / (2 * p**2 * T * Jstar**2)


    A0 = np.zeros((n, n))

    Ahat, hist = pgdmod.pgd(
        A0 = A0,
        G = G,
        C = C,
        proj = pgdmod.bi_isotonic_proj,
        proj_args = (proj_tol, proj_max_iter),
        step_size = gamma,
        max_iter = pgd_max_iter,
        tol = pgd_tol
    )

    err_abs = np.linalg.norm(Ahat - Astar, ord = "fro")
    err_rel = err_abs / np.linalg.norm(Astar, ord = "fro")
    lambda_min = np.linalg.eigvalsh(G)[0]
    final_step_norm = hist["step_norm"][-1]
    n_iter = len(hist["step_norm"])
    converged = final_step_norm <= pgd_tol


    return {
        "rep":rep,
        "T": T,
        "p": p,
        "kr": kr,
        "kc": kc,
        "n_blocks": kr * kc,
        "err_abs": err_abs,
        "err_rel": err_rel,
        "lambda_min": lambda_min,
        "gamma": gamma,
        "n_iter": n_iter,
        "final_step_norm": final_step_norm,
        "converged": converged,
        "hist": hist
    }


R = 200
jobs = []

for rep in range(R):
    for T, p, (kr, kc) in param_grid:
        jobs.append(
            (rep, T, p, kr, kc)
        )

base_seed = 1997
seed_seq_rep = np.random.SeedSequence(base_seed)
child_seeds = seed_seq_rep.spawn(len(jobs))
job_seeds = [
    int(ss.generate_state(1)[0])
    for ss in child_seeds
]

with parallel_config(
    backend = "loky",
    inner_max_num_threads = 1,
):
    results = Parallel(
        n_jobs = -2,
        verbose = 10
    )(
        delayed(run_one_replication)(
            rep=rep,
            T=T,
            p=p,
            kr=kr,
            kc=kc,
            ground_truth=ground_truth,
            seed=seed,
            proj_tol=1e-3,
            proj_max_iter=100,
            pgd_tol=5e-3,
            pgd_max_iter=300
        )
        for (rep, T, p, kr, kc), seed in zip(jobs, job_seeds)
    )

df = pd.DataFrame(results)


err_summary = (
    df.groupby(["T", "p", "kr", "kc"])["err_rel"]
      .agg(
          median="median",
          q25=lambda x: x.quantile(0.25),
          q75=lambda x: x.quantile(0.75),
      )
      .reset_index()
)

title_size = 17
label_size = 18
tick_size = 14
legend_size = 14


fig, axes = plt.subplots(
    nrows = 1,
    ncols = 2,
    figsize = (6.5, 4.0),
    sharey = False
)

block_shapes = [(2, 2), (5, 5)]
p_values = sorted(df["p"].unique())
T_values = sorted(df["T"].unique())
titles = {
    (2, 2): r"$2\times2$ partition ($4$ cells)",
    (5, 5): r"$5\times5$ partition ($25$ cells)"
}


for ax, (kr, kc) in zip(axes, block_shapes):

    sub = err_summary[
        (err_summary["kr"] == kr) & (err_summary["kc"] == kc)
    ]

    for p in p_values:
        tmp = sub[sub["p"] == p].sort_values("T")
        Tvals = tmp["T"].to_numpy()
        med = tmp["median"].to_numpy()
        q25 = tmp["q25"].to_numpy()
        q75 = tmp["q75"].to_numpy()

        ax.plot(Tvals, med, marker = "o", label = f"p = {p}")

        ax.fill_between(
            Tvals,
            q25,
            q75,
            alpha = 0.2
        )

    ax.set_xlabel(r"$T$", fontsize = label_size, labelpad = 8)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=tick_size
    )
    ax.set_yscale("log")
    ax.grid(alpha = 0.25)
    ax.set_xticks(T_values)
    axes[0].set_ylabel(r"$\|\widehat A-A^\star\|_F/\|A^\star\|_F$", fontsize = label_size)
    axes[1].legend(fontsize = legend_size)
    axes[0].legend(fontsize = legend_size)
    ax.axhline(
    y=1,
    color="red",
    linestyle="--",
    linewidth=1.2,
    alpha=0.8
    )
    ax.set_title(titles[(kr, kc)], fontsize = title_size, pad = 10)

    axes[0].set_yticks([
        0.5,
        1,
        2,
        3
    ])
    axes[0].set_yticklabels([
        "0.5",
        "1",
        "2",
        "3"
    ])

    fig.tight_layout()
    plt.show()

# fig.savefig(
#    "experiments/bi-isotonic.pgf",
#    bbox_inches = "tight"
# )

# df.to_csv('experiments/df_isotone.csv')
