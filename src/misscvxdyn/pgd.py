import cvxpy as cp
import numpy as np
import time
from scipy.optimize import isotonic_regression
_lipschitz_projectors = {}


def pgd(A0, G, C, step_size, proj, proj_args = (), max_iter = 100, 
        tol = 1e-8, relative_stop = False):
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

    relative_stop : bool, optional
        To determine is the stopping rule is based on absolute or relative norm. Defaults
        to absolute.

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
        "rel_step_norm": [],
        "objective" : []
    }

    for _ in range(max_iter):

        grad = 2 * (A @ G - C)

        A_new = proj(A - step_size * grad, *proj_args)

        step_norm = np.linalg.norm(A_new - A, ord = "fro")

        rel_step_norm = (
            step_norm / max(1.0, np.linalg.norm(A, ord = "fro"))
        )

        hist["step_norm"].append(step_norm)
        hist["rel_step_norm"].append(rel_step_norm)

        obj = (np.trace(A_new @ G @ A_new.T) - 2 * np.sum(A_new * C))
        hist["objective"].append(obj)

        A = A_new

        if relative_stop:
            stopping_value = rel_step_norm
        else:
            stopping_value = step_norm

        if stopping_value <= tol:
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


def isotone_proj_brute(A):

    n = A.shape[0]

    M = cp.Variable((n,n))

    constraints = [
        M[:-1, :] <= M[1:, :],
        M[:, :-1] <= M[:, 1:]
    ]

    objective = cp.Minimize(cp.sum_squares(M - A))

    problem = cp.Problem(objective, constraints)

    problem.solve(
        solver = cp.OSQP,
        eps_abs = 1e-5,
        eps_rel = 1e-5,
        verbose = True
    )
    
    return M.value.copy()


def bi_isotonic_proj(A, tol = 1e-5, max_iter = 500):
    """
    Orthogonal projection onto the class of bi-isotonic matrices, of the form

    M[i,j] <= M[i+1, j]
    M[i,j] <= M[i,j+1]

    using PAVA with 1D isotonic projections.

    Parameters
    ----------
    A : ndarray
        Matrix of shape (n,n) to project.

    tol : float
        Numerical stopping rule.
    
    max_iter : int
        Maximum number of iterations.
    
    Returns
    -------
    X : ndarray, shape (n, n)
        Bi-isotonic projection of A.
    """

    X = A.copy()

    P = np.zeros_like(A)
    Q = np.zeros_like(A)

    n = A.shape[0]

    for k in range(max_iter):

        X_old = X.copy()

        U = X + P
        Z = np.empty_like(A)
        for i in range(n):
            Z[i, :] = isotonic_regression(
                U[i, :], 
                increasing = True
            ).x
        
        P = U - Z
        V = Z + Q

        X = np.empty_like(A)

        for j in range(n):
            X[:, j] = isotonic_regression(
                V[:, j],
                increasing = True
            ).x
        
        Q = V - X

        diff = np.linalg.norm(X - X_old, ord = "fro")
        scale = max(1.0, np.linalg.norm(X_old, ord = "fro"))

        if diff / scale <= tol:
            break

    return X


def lipschitz_brute(A, L, T, tol = 1e-3):
    n = A.shape[0]
    key = (n, float(L), int(T))

    if key not in _lipschitz_projectors:
        Y = cp.Parameter((n, n))
        M = cp.Variable((n, n))

        delta = L/T

        constraints = [
            M[:, 1:] - M[:, :-1] <= delta,
            M[:, 1:] - M[:, :-1] >= -delta
        ]

        objective = cp.Minimize(
            cp.sum_squares(M - Y)
        )

        problem = cp.Problem(
            objective,
            constraints
        )

        _lipschitz_projectors[key] = {
            "Y" : Y,
            "M" : M,
            "problem" : problem
        }

    projector = _lipschitz_projectors[key]
    
    projector["Y"].value = A

    projector["problem"].solve(
        solver = cp.OSQP,
        eps_abs = tol,
        eps_rel = tol,
        warm_start = True,
        verbose = False
    )

    return projector["M"].value.copy()
