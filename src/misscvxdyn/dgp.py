import numpy as np
import cvxpy as cp


def traj_partial(p, T, n, A):
    """
    Generates trajectories with partial linear measurements and gaussian noise.all

    Parameters 
    ----------
    p : float
        Probability of observing each coordinate. Missingness is generated from (T x n) i.i.d Bernoulli trials.

    T : int
        Length of output trajectory.

    n : int
        Dimension of the trajectories.

    A : numpy.ndarray
        Matrix of transition dynamics. Should be of n times n dimension.

    Returns
    -------
    Y : numpy.ndarray
        Observed trajectory of shape (T,n). Missing entries are indicated as NaN.

    S : numpy.ndarray
        Matrix of indicators representing if an observation is missing or not.
    """

    T = int(T)
    n = int(n)
    noise = np.random.normal(size = (T,n))
    X = np.zeros((T, n))
    S = np.random.binomial(n=1, p = p, size = (T, n))

    for t in range(T-1):
        X[t+1, :] = A @ X[t] + noise[t+1, :]
    
    Y = np.where(S == 1, X, np.nan)

    return Y, S



def block_isotonic_matrix(n, kr, kc, rho_target, seed = None, positive = True):
    """
    Construct a blockwise constant bi-isotonic matrix. A disjoint partition of the 
    index of the rows and columns are performed to determine the constant blocks.
    A subm-matrix Theta is generated with standard gaussian entries and projected
    onto the set of bi-isotonic matrices. Then, the sub-matrix is expanded into a 
    n x n matrix by partitioning {1, .., n}**2 into Kr row groups and Kc column groups.
    For example, for a sub-matrix Theta and full-matrix M, we have M_{ij} = Theta_{ab}, 
    if i in I_a, j in J_b.

    Parameters
    ----------
    n : int
        Dimension of the full matrix.
    kr : int
        Number of row groups.
    kc : int
        Number of column groups.
    rho_target : float
        Target spectral norm.
    seed : int
        Input seed for the generation of the gaussian entries.
    positive : bool
        Have all positive entries.

    Returns
    -------
    M : ndarray
        Full matrix with shape (n,n).

    Theta : ndarray
        Sub matrix with shape (kr, kc).
    
    rho : float
        Spectral norm of the M matrix before normalization.
    """

    rng = np.random.default_rng(seed)
    R = rng.standard_normal((kr, kc))

    Theta = cp.Variable((kr, kc))

    constraints = [
        Theta[:-1, :] <= Theta[1:, :],
        Theta[:, :-1] <= Theta[:, 1:]
    ]

    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(Theta - R)),
        constraints
    )

    problem.solve(solver = cp.OSQP)
    Theta = Theta.value

    if positive:
        Theta = Theta - Theta.min() + 0.1

    row_groups = np.array_split(np.arange(n), kr)
    col_groups = np.array_split(np.arange(n), kc)

    M = np.empty((n,n))

    for a, rows in enumerate(row_groups):
        for b, cols in enumerate(col_groups):
            M[np.ix_(rows, cols)] = Theta[a, b]

    rho = np.max(np.abs(np.linalg.eigvals(M)))

    M *= rho_target / rho

    return M, Theta, rho



