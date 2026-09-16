import numpy as np


def traj_partial(p, T, d, A):
    """
    Generates trajectories with partial linear measurements and gaussian noise.all

    Parameters 
    ----------
    p : float
        Probability of observing each coordinate. Missingness is generated from (T x d) i.i.d Bernoulli trials.

    T : int
        Length of output trajectory.

    d : int
        Dimension of the trajectories.

    A : numpy.ndarray
        Matrix of transition dynamics. Should be of d times d dimension.

    Returns
    -------
    Y : numpy.ndarray
        Observed trajectory of shape (T,d). Missing entries are indicated as NaN.

    S : numpy.ndarray
        Matrix of indicators representing if an observation is missing or not.
    """

    T = int(T)
    d = int(d)
    noise = np.random.normal(size = (T,d))
    X = np.zeros((T, d))
    S = np.random.binomial(n=1, p = p, size = (T, d))

    for t in range(T-1):
        X[t+1, :] = A @ X[t] + noise[t+1, :]
    
    Y = np.where(S == 1, X, np.nan)

    return Y, S


