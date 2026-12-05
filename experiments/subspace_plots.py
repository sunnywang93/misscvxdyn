


#df["ratio_err"] = np.log10(df["err_rel"] / df["err_rel_biased"])
df["ratio_err"] = df["err_rel_check"] / df["err_rel"]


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

            err = np.sort(g["err_rel"].to_numpy())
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
    r"$\|\hat{A}-A^*\|_F/\|A^*\|_F$", fontsize=12
    )

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="outside upper center",
    ncol=len(T_vals),
    frameon=False,
    fontsize = 14)

plt.show()

# fig.savefig(
#    "experiments/subspace_cdf.pgf",
#    bbox_inches = "tight"
# )

# Rate plots =================================================
summary = (
    df.groupby(["T", "p", "d"])["err_rel"]
      .agg(
          median="median",
          q05=lambda x: x.quantile(0.05),
          q10=lambda x: x.quantile(0.10),
          q90=lambda x: x.quantile(0.90),
          q95=lambda x: x.quantile(0.95),
      )
      .reset_index()
)

df["scaled_err"] = np.sqrt(df["T"]) * df["err_rel"]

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

    # fig.text(
    #     -0.02, 0.5,
    #     r"$\|\widehat A-A^\star\|_F/\|A^\star\|_F$",
    #     va="center",
    #     rotation="vertical",
    #     fontsize=10
    # )

    # fig.text(
    #     0.49, 0.5,
    #     r"$\sqrt{T}\times \|\widehat A-A^\star\|_F/\|A^\star\|_F$",
    #     va="center",
    #     rotation="vertical",
    #     fontsize=10
    # )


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
    r"Rate plots for subspace (estimated $p$)",
    fontsize=16
)
plt.show()

# fig.savefig(
#    "experiments/subspace_phat.pgf",
#    bbox_inches = "tight"
# )


# df.to_csv('experiments/df_subspace.csv')









# Boxplots for log ratios =================================================
group_cols = ["T", "p", "d"]
value_col = "ratio_err"

param_to_id = {t: i for i, t in enumerate(param_grid)}

df_plot = df.copy()
df_plot["group_id"] = [
    param_to_id[t]
    for t in df_plot[group_cols].itertuples(index = False, name = None)
]

fig, axes = plt.subplots(2, 3, figsize = (18, 10), sharey = True)

for i, ax in enumerate(axes.flat):
    ids = list(range(i * 6, min((i + 1) * 6, len(param_grid))))
    subset = df_plot[df_plot["group_id"].isin((ids))]

    sns.boxplot(
        data = subset,
        x = "group_id",
        y = value_col, 
        order = ids,
        ax = ax
    )

    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(
        [str(param_grid[j]) for j in ids],
        rotation = 45, 
        ha = "right"
    )

    ax.set_title(f"Groups {i * 6 + 1} - {min((i + 1) * 6, len(param_grid))}")
    ax.set_xlabel("")
    ax.axhline(y=0, color="red", linestyle="--", linewidth=2)




plt.tight_layout()
plt.show()



d_vals = sorted(df["d"].unique())
p_vals = sorted(df["p"].unique())
T_vals = sorted(df["T"].unique())

# Root squared error for each replication
df["p_error"] = np.sqrt((df["p_hat"] - df["p"])**2)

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

plt.show()

# fig.savefig(
#    "experiments/phat_estim_subspace.pgf",
#    bbox_inches = "tight"
# )




#=======================================================================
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
            1,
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
    r"$\|\hat{A}(\hat{p})-A^*\|_F"
    r"/\|\hat{A}(p)-A^*\|_F$",
    fontsize=12
)

fig.suptitle(
    r"Relative estimation erros: True vs. Estimated $p$",
    fontsize=16
)

plt.show()


# fig.savefig(
#    "experiments/ratio_p_hat_p.pgf",
#    bbox_inches = "tight"
# )
