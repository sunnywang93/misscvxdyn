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
    n x n matrix by partitioning {1, .., n}**2 into kr row groups and kc column groups.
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
        Upper bound for the spectral radius.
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
        Spectral radius of the M matrix before normalization.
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

    if rho_target < rho:
        M *= rho_target / rho
        rho_final = rho_target
    else: 
        rho_final = rho

    return M, Theta, rho_final


def piecewise_linear_matrix(n, a, lambda_, L_vals, T_vals, rho_max, max_tries = 1000, seed = None):
    """
    Generate a matrix whose rows are Lipschitz continuous with constant L/T, by sampling from a 
    piecewise linear function.

    Parameters
    ----------
    n : int
        Dimension of the square matrix to be generated.
    
    a : ndarray
        Vector of length n, a constant shift for each of the n rows.

    lambda_ : float
        Parameter controlling how similar the rows should be. Smaller values correspond to increased
        similarity across rows.

    L_vals : iterable of float
        Lipschitz constants.

    T_vals : iterable of int
        Trajectory lengths. 

    rho : float
        Target spectral norm. If this is larger than the empirical spectral norm, then no 
        scaling is performed, so dgp ensures that spectral norm is at most rho.
    
    seed : int
        Input seed for the uniformly distributed individual entries.

    Returns
    -------
    Astar_dict : dict
        Dictionary indexed by T, where each element is a n x n
        matrix corresponding to trajectory length T.as_integer_ratio

    rho_dict : dict
        Dictionary indexed by T containing the spectral radius of each matrix.
    
    n_attempts : int
        Number of slope realizations tried before acceptance.
    """

    a = np.asarray(a)
    if a.shape != (n,):
        raise ValueError("a must be a vector of length n")
    
    T_vals = list(T_vals)
    L_vals = list(L_vals)

    rng = np.random.default_rng(seed)

    for tries in range(max_tries):
        
        q = rng.uniform(-1, 1, n-1)
        z = rng.uniform(-1, 1, (n, n-1))

        r_cumsum = (1 - lambda_) * np.cumsum(q) + lambda_ * np.cumsum(z, axis = 1)
        integrated_r = np.column_stack([np.zeros(n), r_cumsum])

        Astar_dict = {}
        rho_dict = {}

        stable = True

        for T in T_vals:
            for L in L_vals:

                Astar = a[:, None] + (L/T) * integrated_r
                rho_star = np.max(np.abs(np.linalg.eigvals(Astar)))

                Astar_dict[(T, L)] = Astar
                rho_dict[(T, L)] = rho_star

                if rho_star >= rho_max:
                    stable = False
                    break
            if not stable:
                break
        if stable:
            return Astar_dict, rho_dict, tries + 1

    raise RuntimeError(
        "Could not generate a strictly stable matrix."
    )


