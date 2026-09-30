import numpy as np


def global_obj(Y, A, p):
    """
    Construct the biased-corrected global objective function

    Parameters
    ----------
    Y : numpy.ndarray
        Observed trajectories of shape (T, d). Missing entries should be indicated as NaN.

    A : numpy.ndarray
        Input matrix. One will usually optimise the objective function across a range of matrices.

    p : float
        Probability of observing each coordinate. 

    Returns
    -------
    loss_corrected : float
        The corrected loss for given input matrix A.
    """

    Z = np.nan_to_num(Y[:len(Y)-1, ]).T
    Z_next = np.nan_to_num(Y[1:len(Y), ]).T

    loss_biased = np.linalg.norm(Z_next - A @ Z, ord = 'fro')**2
    D = np.diag(np.diag(Z @ Z.T))**0.5
    correction = (1-p) * np.linalg.norm(A @ D, ord = 2)**2
    loss_corrected = loss_biased - correction
    hessian = Z @ Z.T - (1-p) * np.diag(np.diag(Z @ Z.T))

    return loss_corrected, hessian 


def estimate_J(A, K):
    """
    Estimate the summed spectral powers of a matrix A up to some truncation parameter K.

    Parameters
    ----------
    A : numpy.ndarray
        Input matrix.
    K : int
        Largest power to be truncated at.

    Returns
    -------
    Jstar : float
        Estimated summed spectral power.
    """
    Ak = np.eye(A.shape[0])
    Jstar = 0.0
    for k in range(K+1):
        Jstar += np.linalg.norm(Ak, ord = 2)
        Ak = Ak @ A
    return Jstar


