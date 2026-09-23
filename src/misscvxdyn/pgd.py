import numpy as np


def pgd(A0, G, C, step_size, proj, proj_args = (), max_iter = 100, tol = 1e-8):
    """
    Perform the projected gradient descent algorithm for transition matrices.

    Parameters
    ----------
    A0 :  np.ndarray
        Initial iterate of shape (n,n).

    G : ndarray
        Biased corrected quadratic matrix of shape (n,n) of the form
        ZZ.T - (1-p) * diag(diag(ZZ.T)).

     C : ndarray 
        Cross product matrix of shape (n,n) of the form
        Z_tilde @ Z.T.
    
    proj : callable
        Function computing the orthogonal projection onto the convex set.
        Accept an array A of shape (n,n) and return an array of the same shape 
        containing the projection.

    step_size : float
        Step size.

    max_iter : int, optional
        Maximum number of PGD iterations. Default is set to 100.

    tol : float, optional
        Stopping rule based on the Frobenius norm of successive ierates. 
        Default is set to 1e-8.

    Returns
    -------
    A_hat : np.ndarray
        Final PGD iterate.

    hist: dict
        Dictionary containing iteration diagnostics.
    """
    A = A0.copy()

    hist = {
        "step_norm": [],
    }

    for _ in range(max_iter):

        grad = 2 * (A @ G - C)

        A_new = proj(A - step_size * grad, *proj_args)

        step_norm = np.linalg.norm(A_new - A, ord = "fro")

        hist["step_norm"].append(step_norm)

        A = A_new

        if step_norm <= tol:
            break
    
    return A, hist


def subspace_proj(M, Q):
    """
    Project a matrix M of shape (n, n) onto a d-dimensional linear
    subspace represented by an orthonormal basis Q.

    Parameters
    ----------
    M : ndarray
        Matrix of shape (n,n) to project.
    
    Q : ndarray 
        Matrix of shape (n**2, d) whose columns are vectorization
        of orthonormal (in Frobenius inner product) basis matrices.

    Returns
    -------
    M_proj : ndarray
        Orthogonal projection of M onto the subspace.
    """
    n = M.shape[0]
    d = Q.shape[1]

    M_proj = np.zeros_like(M)

    for j in range(d):

        B_j = Q[:, j].reshape((n,n), order = "F")
        coef = np.vdot(B_j, M)
        M_proj += coef * B_j
    
    return M_proj

