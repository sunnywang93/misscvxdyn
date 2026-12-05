import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import misscvxdyn.pgd as pgd
import misscvxdyn.utils as utils
from misscvxdyn.pgd import subspace_proj

raw = pd.read_csv(
    "application/data/data_intel.txt.gz",
    sep=r"\s+",
    header=None,
    names=[
        "date", "time", "epoch", "id",
        "temp", "hum", "light", "volt"
    ]
)


# extract the first week of observations (dropping first day with incomplete index)
raw = raw[
    raw["id"].between(1, 54)
    & raw["date"].between(
        "2004-02-29",
        "2004-03-06"
    )
].copy()

raw["id"] = raw["id"].astype(int)

raw["ts"] = pd.to_datetime(
    raw["date"] + " " + raw["time"],
    format="mixed",
    errors="coerce"
)



# aggregate observations into 1-minute intervals
raw["bin"] = raw["ts"].dt.floor("1min")

# for sensors with multiple light readings with a minute, take their mean
df_intel = (
    raw.groupby(["bin", "id"])["light"]
    .mean()
    .unstack("id")
)

idx = pd.date_range(
    start = "2004-02-29",
    end = "2004-03-07",
    freq = "1min",
    inclusive = "left"
)

df_intel = df_intel.reindex(
    index = idx,
    columns = range(1, 55)
)


# perform training test split
T_total = len(df_intel)
T = int(0.8 * T_total)



p_coords = df_intel.iloc[:T].notna().mean()
std_coords = df_intel.iloc[:T].std()

#extract sensors where p > 0.7 and Var(X_{ti}) > 0
selected = p_coords[
    (p_coords >= 0.7) & (std_coords > 0)
].index

df = df_intel[selected].copy()
n = df.shape[1]


P = df.notna().astype(float)

p_full = P.to_numpy().mean()
P_train = P.iloc[:T]
P_test = P.iloc[T:]


missing_frac = 1 - P_train.mean(axis = 1)

hourly_mean = (
    df.iloc[:T]
    .groupby(df.index[:T].hour)
    .mean()
)

print(hourly_mean.shape)

season = hourly_mean.reindex(
    df.index.hour
).to_numpy()

season = pd.DataFrame(
    season,
    index=df.index,
    columns=df.columns
)

df_anomaly = df - season



illumination = df_anomaly[1]
missing = illumination.isna()


# standardize
mean_train = df_anomaly.iloc[:T].mean()
std_train = df_anomaly.iloc[:T].std(ddof=0)
assert (std_train > 0).all()
df_std = (df_anomaly - mean_train) / std_train

Y = df_std.fillna(0).to_numpy()
P = df_std.notna().to_numpy()

Y_train = Y[:T]
Z = Y_train[:-1].T
Z_tilde = Y_train[1:].T

p_hat = P[:T-1].mean()
print(p_hat)

loc = pd.read_csv(
    "application/data/intel_locs.txt",
    sep=r"\s+",
    header=None,
    names=["id", "x", "y"]
).set_index("id")



coords = loc.loc[df.columns].to_numpy()

dist = np.linalg.norm(
    coords[:, None, :] - coords[None, :, :],
    axis = 2
)

# set diagonal to infinity so that sensor cannot be its own neighbour
np.fill_diagonal(dist, np.inf)

#construct adjacency matrix
G = np.zeros((n, n))
neighbours = np.argsort(dist, axis = 1, kind = "stable")[:, 0]
G[np.arange(n), neighbours] = 1

# choose r so that the rank saturates
for r in range(10):
    B = np.column_stack([
        np.linalg.matrix_power(G, j).ravel(order="F")
        for j in range(r + 1)
    ])

    print(r, np.linalg.matrix_rank(B))

r = 5
B = np.column_stack([
    np.linalg.matrix_power(G, j).ravel(order = "F")
    for j in range(r)
])


Q, _ = np.linalg.qr(B)
d = Q.shape[1]

ZZ = Z @ Z.T
M = ZZ - (1 - p_hat) * np.diag(np.diag(ZZ))
C = Z_tilde @ Z.T
eigs_M = np.linalg.eigvalsh(M)
H_K = 2 * Q.T @ np.kron(M, np.eye(n)) @ Q
eigs_H = np.linalg.eigvalsh(H_K)

mu = eigs_H.min()
L = eigs_H.max()

h = 2 * Q.T @ C.ravel(order = "F")
theta_exact = np.linalg.solve(H_K, h)
gamma_emp = 1 / L


A_hat, iter_norm = pgd.pgd(
    A0 = np.zeros((n, n)),
    G = M,
    C = C,
    step_size = gamma_emp,
    proj = pgd.subspace_proj,
    proj_args = (Q, ),
    max_iter = 500,
    tol = 1e-8
)

rho = np.max(
    np.abs(np.linalg.eigvals(A_hat))
)

beta = np.linalg.lstsq(B, A_hat.ravel(order = "F"), rcond = None)[0]


# ============================= Comparisons with other estimators ====================
M_unc = Z @ Z.T
C_unc = Z_tilde @ Z.T
H_unc = 2 * Q.T @ np.kron(M_unc, np.eye(n)) @ Q
eigs_unc = np.linalg.eigvalsh(H_unc)
gamma_unc = 1 / eigs_unc.max()

A_unc, iter_norm_unc = pgd.pgd(
    A0 = np.zeros((n, n)),
    G = M_unc,
    C = C_unc,
    step_size = gamma_unc,
    proj = pgd.subspace_proj,
    proj_args = (Q, ),
    max_iter = 500,
    tol = 1e-8
)


# LINEAR INTERPOLATION ============================================
df_interp = df_std.iloc[:T].interpolate(
    method = "linear",
    axis = 0,
    limit_direction = "both"
)

Y_interp = df_interp.to_numpy()
Z_interp = Y_interp[:-1, :].T
Z_tilde_interp = Y_interp[1:, :].T

M_interp = Z_interp @ Z_interp.T
C_interp = Z_tilde_interp @ Z_interp.T
H_interp = 2 * Q.T @ np.kron(M_interp, np.eye(n)) @ Q
eigs_interp = np.linalg.eigvalsh(H_interp)
gamma_interp = 1 / eigs_interp.max()

A_interp, iter_norm_interp = pgd.pgd(
    A0 = np.zeros((n, n)),
    G = M_interp,
    C = C_interp,
    step_size = gamma_interp,
    proj = pgd.subspace_proj,
    proj_args = (Q,),
    max_iter = 500,
    tol = 1e-8
)


H_bc = 2 * Q.T @ np.kron(M, np.eye(n)) @ Q
eigs_bc = np.linalg.eigvalsh(H_bc)

A_interp_unrestricted = np.linalg.lstsq(
    Z_interp.T,
    Z_tilde_interp.T,
    rcond=None
)[0].T

models = {
    "Proposed": A_hat,
    "Naive structured LS": A_unc,
    "Structured interpolation": A_interp,
    "Unrestricted interpolation": A_interp_unrestricted
}

for name, A in models.items():

    rho = np.max(np.abs(np.linalg.eigvals(A)))

    print(name, rho)


P = df_std.notna().to_numpy()
Y_pred = df_std.ffill().fillna(0).to_numpy()
Y_actual = df_std.to_numpy()


t_pred = np.arange(T - 1, len(df_std) - 1)
t_target = t_pred + 1

X_test = Y_pred[t_pred]
Y_test = Y_actual[t_target]
valid = P[t_target]


Y_hat = X_test @ A_hat.T
error = Y_hat[valid] - Y_test[valid]
rmse = np.sqrt(np.mean(error**2))
print("RMSE:", rmse)

results = {}

for name, A in models.items():

    Y_hat = X_test @ A.T

    error = Y_hat[valid] - Y_test[valid]

    results[name] = {
        "RMSE": np.sqrt(np.mean(error**2))
    }

results_df = pd.DataFrame(results).T


Y_pred = df_std.ffill().fillna(0).to_numpy()
Y_actual = df_std.to_numpy()

def forecast_rmse(A, h, raw_scale=False):

    # Forecast origins and targets
    t_pred = np.arange(T - 1, len(df_std) - h)
    t_target = t_pred + h

    # h-step forecast
    A_h = np.linalg.matrix_power(A, h)
    pred = Y_pred[t_pred] @ A_h.T

    # Mask of genuinely observed targets
    valid = P[t_target]

    if raw_scale:

        # Reverse standardization and deseasonalization
        pred = (
            pred * std_train.to_numpy()
            + mean_train.to_numpy()
            + season.iloc[t_target].to_numpy()
        )

        actual = df.iloc[t_target].to_numpy()

    else:

        actual = Y_actual[t_target]

    error = pred[valid] - actual[valid]

    return np.sqrt(np.mean(error**2))

horizons = [1, 5, 15, 30, 60]

forecast_df = pd.DataFrame({
    name: [forecast_rmse(A, h) for h in horizons]
    for name, A in models.items()
}, index=horizons)



table = forecast_df.T.copy()
table.index.name = "Estimator"
table.columns.name = "Forecast horizon"

latex_table = (
    table.style
    .format("{:.4f}")
    .highlight_min(
        axis=0,
        props="textbf:--rwrap;"
    )
    .to_latex(
        hrules=True,
        column_format="lccccc",
        position="htbp",
        position_float="centering",
        caption=(
            "Out-of-sample standardized RMSE for different "
            "forecasting horizons (in minutes). "
            "The lowest RMSE at each horizon is highlighted in bold."
        ),
        label="tab:forecast_rmse"
    )
)

print(latex_table)