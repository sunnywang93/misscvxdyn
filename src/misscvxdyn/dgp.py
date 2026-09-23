import numpy as np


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


