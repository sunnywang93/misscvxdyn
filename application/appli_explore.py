import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import misscvxdyn.pgd as pgd
import misscvxdyn.utils as utils
import numpy as np
import pandas as pd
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

print("Total:", T_total)
print("Training:", T)
print("Testing:", T_total - T)
print("Training ends:", df_intel.index[T-1])
print("Testing starts:", df_intel.index[T])

p_coords = df_intel.iloc[:T].notna().mean()
std_coords = df_intel.iloc[:T].std()

#extract sensors where p > 0.7 and Var(X_{ti}) > 0
selected = p_coords[
    (p_coords >= 0.7) & (std_coords > 0)
].index

df = df_intel[selected].copy()
n = df.shape[1]
print("Selected sensors:", selected.to_list())


P = df.notna().astype(float)
p_full = P.to_numpy().mean()
P_train = P.iloc[:T]
P_test = P.iloc[T:]

print("Full observation probability:", p_full)
print("Training probability:", P_train.to_numpy().mean())
print("Test probability:", P_test.to_numpy().mean())
print("Full missingness:", 1 - p_full)

# we have only approximate missing homogeneity: possibly different
# probabilities p_i for each coordinate, but not too far apart
p_coords_train = P_train.mean()
print("Minimum:", p_coords_train.min())
print("Maximum:", p_coords_train.max())
print("Mean:", p_coords_train.mean())
print("Std:", p_coords_train.std())

# correlation between missingness is quite low, so workable
R_missing = P_train.corr()
R = R_missing.to_numpy()
off_diag = R[np.triu_indices(n, k=1)]

print("Mean absolute correlation:",
      np.nanmean(np.abs(off_diag)))


# examine lag-one autocorrelation for each sensor / variable
lag1 = P_train.apply(
    lambda s: s.autocorr(lag=1)
)

# relatively low autocorrelation for the missing variables
print("Mean absolute lag-one correlation:",
      lag1.abs().mean())




# empirical variance not far from theoretical variance for missingness
missing_frac = 1 - P_train.mean(axis = 1)
p_train = P_train.to_numpy().mean()
var_empirical = missing_frac.var(ddof = 0)
var_indep = p_train * (1 - p_train) / n
var_ratio = var_empirical / var_indep
print("Variance ratio:", var_ratio)

df[[1, 2, 3, 4]].plot(
    figsize=(14, 5),
    subplots=True
)

plt.tight_layout()
plt.show()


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


s = df_anomaly[1].sort_index()
missing = s.isna()

# Percentage of missing observations per 3-hour interval
missing_3h = missing.resample("3h").mean() * 100

fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(14, 6),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 1]},
    constrained_layout=True
)

# Upper panel: deseasonalized illumination
ax1.plot(
    s.index, s.values,
    color="steelblue",
    linewidth=1
)

ax1.set_title("Deseasonalized illumination", fontsize=20)
ax1.set_ylabel("Illumination", fontsize=16)

# Lower panel: missingness per 3-hour interval
ax2.bar(
    missing_3h.index,
    missing_3h.values,
    width=pd.Timedelta(hours=3),
    align="edge",
    color="indianred",
    edgecolor="white",
    linewidth=0.5
)

# Overall missingness
ax2.axhline(
    missing.mean() * 100,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label=f"Overall missingness: {missing.mean():.1%}"
)

# Labels and formatting
ax2.set_title(
    "Percentage of missing observations per 3-hour interval",
    fontsize=18
)

ax2.set_ylabel("Missing (%)", fontsize=16)
ax2.set_xlabel("Date", fontsize=16)
ax2.set_ylim(0, 100)
ax2.set_yticks([0, 25, 50, 75, 100])
ax2.legend(loc="upper right", fontsize=13)
ax2.grid(axis="y", alpha=0.2)

# Increase tick label sizes
ax1.tick_params(axis="both", labelsize=14)
ax2.tick_params(axis="both", labelsize=14)

# Format dates
ax2.xaxis.set_major_locator(mdates.DayLocator())
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

ax1.set_xlim(s.index.min(), s.index.max())

# Export publication-quality figures
fig.savefig("illumination.png", dpi=300, bbox_inches="tight")
fig.savefig("illumination.pdf", bbox_inches="tight")

plt.show()

fig.savefig(
   "application/deseasoned_illu.pgf",
   bbox_inches = "tight"
)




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

loc.head()


coords = loc.loc[df.columns].to_numpy()
print(coords.shape)

plt.figure(figsize=(10, 7))
plt.scatter(coords[:, 0], coords[:, 1])

for i, sensor_id in enumerate(df.columns):
    plt.annotate(
        str(sensor_id),
        (coords[i, 0], coords[i, 1])
    )

plt.xlabel("Horizontal position (m)")
plt.ylabel("Vertical position (m)")
plt.axis("equal")
plt.title("Selected Intel Lab sensors")
plt.show()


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

print(G.shape)
print(np.allclose(G.sum(axis = 1), 1))

plt.figure(figsize=(10, 7))

plt.scatter(coords[:, 0], coords[:, 1])

for i, j in enumerate(neighbours):

    plt.plot(
        coords[[i, j], 0],
        coords[[i, j], 1],
        color="gray",
        alpha=0.6
    )

for i, sensor_id in enumerate(df.columns):
    plt.annotate(
        str(sensor_id),
        coords[i]
    )

plt.axis("equal")
plt.title("Nearest-neighbour geographical graph")
plt.show()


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

print(B.shape)
print(np.linalg.matrix_rank(B))

Q, _ = np.linalg.qr(B)
d = Q.shape[1]
print(Q.shape)
print(np.allclose(Q.T @ Q, np.eye(d)))


ZZ = Z @ Z.T
M = ZZ - (1 - p_hat) * np.diag(np.diag(ZZ))
C = Z_tilde @ Z.T
eigs_M = np.linalg.eigvalsh(M)
print("Minimum eigenvalue:", eigs_M.min())
print("Maximum eigenvalue:", eigs_M.max())

H_K = 2 * Q.T @ np.kron(M, np.eye(n)) @ Q
eigs_H = np.linalg.eigvalsh(H_K)
mu = eigs_H.min()
L = eigs_H.max()
# we have RSC even though non-convex globally
print("Eigenvalues", eigs_H)
print("Condition number:", L / mu)


h = 2 * Q.T @ C.ravel(order = "F")
theta_exact = np.linalg.solve(H_K, h)
A_exact = (Q @ theta_exact).reshape((n, n), order = "F")

print(np.linalg.norm(pgd.subspace_proj(2 * (A_exact @ M - C), Q),
      "fro")
      )

gamma_emp = 1 / L
gamma_opt = 2 / (mu + L)
print("Empirical:", gamma_emp)
print("Optimal fixed:", gamma_opt)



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

plt.semilogy(
    np.maximum(iter_norm["rel_step_norm"], 1e-16)
)

plt.xlabel("Iteration")
plt.ylabel("Relative optimization error")
plt.title("PGD convergence")
plt.grid()
plt.show()

print("Final relative error:", iter_norm["rel_step_norm"][-1])

rho = np.max(
    np.abs(np.linalg.eigvals(A_hat))
)

print("Spectral radius:", rho)

beta = np.linalg.lstsq(B, A_hat.ravel(order = "F"), rcond = None)[0]
print(beta)



# ================== RESULTS USING THEORETICAL STEP SIZE ===========================
C1 = (
    Y_train[1:-1].T
    @ Y_train[:-2]
)

C2 = (
    Y_train[2:].T
    @ Y_train[:-2]
)

rho_hat = (
    np.linalg.norm(C2, 2)
    / np.linalg.norm(C1, 2)
)

assert 0 <= rho_hat < 1

J_hat = 1 / (1 - rho_hat)

print("Estimated rho:", rho_hat)
print("Estimated J:", J_hat)

gamma_theory = 1 / (
    2 * p_hat**2 * T * J_hat**2
)

print(gamma_theory)
print(gamma_emp / gamma_theory)

A_theory, norm_theory = pgd.pgd(
    A0 = np.zeros((n, n)),
    G = M,
    C = C,
    step_size = gamma_theory,
    proj = pgd.subspace_proj,
    proj_args = (Q, ),
    max_iter = 10000,
    tol = 1e-8
)

print(norm_theory["rel_step_norm"][-1])
print(norm_theory["step_norm"][-1])


eigs, V = np.linalg.eigh(H_K)

weights = V.T @ theta_exact

def exact_relative_error(gamma, k):

    factors = (1 - gamma * eigs)**k

    return (
        np.linalg.norm(factors * weights)
        / np.linalg.norm(theta_exact)
    )


iterations = np.unique(
    np.logspace(0, 6, 300).astype(int)
)

for label, gamma in [
    ("Empirical", gamma_emp),
    ("Optimal fixed", gamma_opt),
    ("Theoretical", gamma_theory)
]:

    errs = [
        exact_relative_error(gamma, k)
        for k in iterations
    ]

    plt.loglog(
        iterations,
        np.maximum(errs, 1e-16),
        label=label
    )

plt.xlabel("Iteration")
plt.ylabel("Relative optimization error")
plt.legend()
plt.grid()
plt.show()
# ============================= END OF THEORETICAL STEP SIZE ========================

plt.semilogy(
    np.maximum(iter_norm["rel_step_norm"], 1e-16)
)

plt.xlabel("Iteration")
plt.ylabel("Relative optimization error")
plt.title("PGD convergence")
plt.grid()
plt.show()

print("Final relative error:", iter_norm["rel_step_norm"][-1])

M_unc = Z @ Z.T
C_unc = Z_tilde @ Z.T
H_unc = 2 * Q.T @ np.kron(M_unc, np.eye(n)) @ Q

eigs_unc = np.linalg.eigvalsh(H_unc)
print("Minimum eigenvalue:", eigs_unc.min())
