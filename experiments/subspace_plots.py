from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.ticker import NullLocator

base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "results" / "subspace.csv")

d_vals = sorted(df["d"].unique())
p_vals = sorted(df["p"].unique())
T_vals = sorted(df["T"].unique())

METHOD_LABELS = {
    "p": r"Known $p$",
    "p_hat": r"Estimated $\hat{p}$",
    "biased": "Biased",
}

figure_dir = base_dir / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

def save_figure(fig, name):
    fig.savefig(
        figure_dir / f"{name}.pgf",
        bbox_inches="tight"
    )
    plt.close(fig)

def plot_cdf(df, method):
    error_col = f"err_rel_{method}"


    fig, axes = plt.subplots(
        nrows=len(d_vals),
        ncols=len(p_vals),
        figsize=(9.0, 7.5),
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
                err = np.sort(g[error_col].to_numpy())
                cdf = np.arange(1, len(err) + 1) / len(err)

                ax.plot(
                    err,
                    cdf,
                    label=rf"$T={T}$"
                )

            ax.set_title(rf"$p={p},\ d={d}$", fontsize = 14)
            ax.set_ylim(0, 1.02)
            ax.set_yticks(np.arange(0.1, 1.01, 0.1))
            ax.set_yticks(np.arange(0.0, 1.01, 0.1), minor=True)
            ax.set_yticks(np.arange(0.0, 1.01, 0.2))
            ax.grid(
                axis="y",
                which="minor",
                alpha=0.25,
                linewidth=0.4
            )
            ax.grid(
                axis="y",
                which="major",
                alpha=0.3,
                linewidth=0.7
                )

    fig.supylabel("Quantiles", fontsize=12)
    fig.supxlabel(
    r"$\|\hat{A}-A^*\|_F/\|A^*\|_F$"
    + f" ({METHOD_LABELS[method]})",
    fontsize=12
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=len(T_vals),
        frameon=False,
        fontsize = 14)

    save_figure(fig, f"subspace_cdf_{method}")


# Rate plots =================================================

def plot_rates(df, method):
    df = df.copy()
    error_col = f"err_rel_{method}"

    summary = (
    df.groupby(["T", "p", "d"])[error_col]
      .agg(
          median="median",
          q05=lambda x: x.quantile(0.05),
          q10=lambda x: x.quantile(0.10),
          q90=lambda x: x.quantile(0.90),
          q95=lambda x: x.quantile(0.95),
      )
      .reset_index()
)

    df["scaled_err"] = np.sqrt(df["T"]) * df[error_col]

    right_summary = (
        df.groupby(["d", "p"])["scaled_err"]
        .agg(
            median="median",
            q05=lambda x: x.quantile(0.05),
            q95=lambda x: x.quantile(0.95),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(
        nrows=len(d_vals),
        ncols=2,
        figsize=(9.0, 7.5),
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


        mid = len(d_vals) // 2
        axes[mid, 0].set_ylabel(
            r"$\|\hat{A}-A^*\|_F/\|A^*\|_F$",
            fontsize=12,
            labelpad=10
        )
        axes[mid, 1].set_ylabel(
            r"$\sqrt{T}\,\|\hat{A}-A^*\|_F/\|A^*\|_F$",
            fontsize=12,
            labelpad=10
        )


        ax.set_xscale("log")
        ax.set_yscale("log")

        ax.set_xticks(T_vals)
        ax.set_xticklabels([str(T) for T in T_vals])
        ax.xaxis.set_minor_locator(NullLocator())

        ax.set_title(
            rf"$d={d},\ \hat{{\alpha}}={alpha_hat:.2f}$",
            fontsize = 14
        )

        if i == len(d_vals) - 1:
            ax.set_xlabel(r"$T$", fontsize = 12)

        if i == 0:
            ax.legend(frameon=False)

        # ---------------------------------------
        # RIGHT: Normalized error versus p
        # ---------------------------------------

        ax = axes[i, 1]

        g_right = (
            right_summary[right_summary["d"] == d]
            .sort_values("p")
        )

        ax.plot(
            g_right["p"],
            g_right["median"],
            marker="o",
            linewidth=2,
            label="Median"
        )

        ax.fill_between(
            g_right["p"],
            g_right["q05"],
            g_right["q95"],
            alpha=0.20
        )

        p_arr = g_right["p"].to_numpy()
        med_arr = g_right["median"].to_numpy()

        idx = np.argmin(np.abs(p_arr - 0.5))
        p0, y0 = p_arr[idx], med_arr[idx]

        p_grid = np.linspace(p_arr.min(), p_arr.max(), 200)

        ax.plot(
            p_grid,
            y0 * (p_grid / p0)**(-2),
            linestyle="--",
            color="darkorange",
            linewidth=2,
            label=r"$p^{-2}$"
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(p_vals)
        ax.set_xticklabels([str(p) for p in p_vals])
        ax.xaxis.set_minor_locator(NullLocator())

        ax.set_title(
            rf"$d={d},\ \hat{{\beta}}={beta_hat:.2f}$",
            fontsize = 14
        )

        if i == len(d_vals) - 1:
            ax.set_xlabel(r"$p$")

        if i == 0:
            ax.legend(frameon=False)

    fig.suptitle(
    f"Rate plots for subspace ({METHOD_LABELS[method]})",
    fontsize=16
    )
    save_figure(fig, f"subspace_rates_{method}")




# Boxplots for log ratios =================================================
def plot_p_error(df):
    df = df.copy()

    df["p_error"] = np.abs(df["p_hat"] - df["p"])

    fig, axes = plt.subplots(
    nrows=len(d_vals),
    ncols=len(p_vals),
    figsize=(9.0, 7.5),
    constrained_layout=True,
    sharex=True,
    sharey=True,
    squeeze=False
    )

    positions = np.arange(1, len(T_vals) + 1)

    for i, d in enumerate(d_vals):
        for j, p in enumerate(p_vals):

            ax = axes[i, j]

            data = [
                df.loc[
                    (df["d"] == d)
                    & (df["p"] == p)
                    & (df["T"] == T),
                    "p_error"
                ].dropna().to_numpy()
                for T in T_vals
            ]

            ax.boxplot(
                data,
                positions=positions,
                widths=0.55,
                patch_artist=True,
                boxprops=dict(
                    facecolor="steelblue",
                    alpha=0.3
                ),
                medianprops=dict(
                    color="steelblue",
                    linewidth=2
                ),
                flierprops=dict(
                    marker=".",
                    markersize=2,
                    alpha=0.2
                )
            )

            ax.set_xticks(positions)
            ax.set_xticklabels([str(T) for T in T_vals])

            ax.set_title(
                rf"$p={p},\ d={d}$",
                fontsize=14
            )

            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.25)

    fig.supxlabel(r"$T$", fontsize=12)

    fig.supylabel(
        r"$\sqrt{(\hat{p}-p)^2}$",
        fontsize=12
    )

    fig.suptitle(
        r"Boxplots for estimation of $p$",
        fontsize=16
    )

    save_figure(fig, "phat_estim_subspace")





# Ratios with estimated vs true p =======================================

def plot_ratio(df, numerator, denominator, log_ratio=False):

    df = df.copy()

    ratio = (
        df[f"err_rel_{numerator}"]
        / df[f"err_rel_{denominator}"]
    ).replace([np.inf, -np.inf], np.nan)

    if log_ratio:
        df["ratio_err"] = np.log10(ratio.where(ratio > 0))
    else:
        df["ratio_err"] = ratio

    # ... your existing plotting code


    fig, axes = plt.subplots(
        nrows=len(d_vals),
        ncols=len(p_vals),
        figsize=(9.0, 7.5),
        constrained_layout=True,
        sharex=True,
        sharey=True,
        squeeze=False
        )

    positions = np.arange(1, len(T_vals) + 1)

    for i, d in enumerate(d_vals):
        for j, p in enumerate(p_vals):

            ax = axes[i, j]

            data = [
                df.loc[
                    (df["d"] == d)
                    & (df["p"] == p)
                    & (df["T"] == T),
                    "ratio_err"
                ].replace([np.inf, -np.inf], np.nan)
                .dropna().to_numpy()
                for T in T_vals
            ]

            ax.boxplot(
                data,
                positions=positions,
                widths=0.55,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(
                    facecolor="steelblue",
                    alpha=0.3
                ),
                medianprops=dict(
                    color="steelblue",
                    linewidth=2
                )
            )

            ax.axhline(
                0 if log_ratio else 1,
                color="darkorange",
                linestyle="--",
                linewidth=1.5
                )

            ax.set_xticks(positions)
            ax.set_xticklabels([str(T) for T in T_vals])

            ax.set_title(
                rf"$p={p},\ d={d}$",
                fontsize=14
            )

            ax.grid(axis="y", alpha=0.25)

    fig.supxlabel(r"$T$", fontsize=12)

    fig.supylabel(
    r"$\log_{10}(\mathrm{Error\ ratio})$"
    if log_ratio else "Error ratio",
    fontsize=12
    )

    fig.suptitle(
    f"{METHOD_LABELS[numerator]} vs. "
    f"{METHOD_LABELS[denominator]}",
    fontsize=16
    )

    suffix = "log_ratio" if log_ratio else "ratio"

    save_figure(
    fig,
    f"subspace_{suffix}_{numerator}_{denominator}"
    )



if __name__ == "__main__":

    # CDF and rate plots for each estimator
    for method in ["p", "p_hat", "biased"]:
        plot_cdf(df, method)
        plot_rates(df, method)

    # Estimated p versus true p
    plot_ratio(df, "p_hat", "p")

    # Corrected versus biased estimator
    plot_ratio(df, "p", "biased", log_ratio=True)

    # Estimation of p
    plot_p_error(df)
