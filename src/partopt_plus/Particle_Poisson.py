#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar  9 12:38:28 2025

@author: andrew

Poisson spatial clustering particle with a Laplace-approximated marginal
likelihood.

Parameter vector layout (thetabeta):
    [theta (n_obs x dim_cov, node order, row-major), beta (beta_dim_cov)]

Prior on theta: multivariate t with shape (beta/alpha) * blockdiag(Q_k), df 2*alpha,
where Q_k^{-1} = kron(P_k, diag(D)), P_k is the per-cluster precision factor and
D = diag(1/inter_scale, 1, ..., 1).
"""

import warnings

import numpy as np
import scipy.special as sc
from scipy import linalg
from scipy.linalg import block_diag, det, inv
from scipy.optimize import minimize

from partopt_plus.connected_Particle import connected_Particle


class Particle_Poisson(connected_Particle):

    def __init__(self, assignment, y, X, Z, W, C, prior="EP", k_0=0.1, mu=0.5,
                 nu=1.25, rho=0.95, prior_alpha=0.1, prior_theta=0.1, lambda_=1,
                 alpha=1, beta=1, inter_scale=1.0):
        super().__init__(assignment, y, X, W, prior, k_0, mu, nu, rho,
                         prior_alpha, prior_theta, lambda_)
        self.C = C
        self.Z = Z
        self.beta_dim_cov = self.Z.shape[2]
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.inter_scale = inter_scale
        self.order = np.argsort(np.asarray(self.assignment), kind='stable')
        self._struct_assign = None
        self._cache = None

    # ==================================================================
    # Partition prior (Pitman-Yor EPPF)
    # ==================================================================
    def calculate_prior(self):
        '''
        Log of the Pitman-Yor exchangeable partition probability function.
        prior_alpha is the concentration, prior_theta the discount.
        '''
        a, t = self.prior_alpha, self.prior_theta
        counts = np.bincount(np.asarray(self.assignment).astype(int))
        counts = counts[counts > 0]
        K = len(counts)
        log_prior = sc.gammaln(a) - sc.gammaln(a + self.n_obs)
        log_prior += np.sum(sc.gammaln(counts - t) - sc.gammaln(1 - t))
        log_prior += np.sum(np.log(a + np.arange(K) * t))
        return log_prior

    # ==================================================================
    # Prior structure
    # ==================================================================
    def _precision_factor(self, idx):
        '''
        For cluster nodes idx, return (Sigma, P) where P is the exact inverse
        of A = inv(Sigma) + (1/k_0) * 1 1^T  (Woodbury identity).
        '''
        W = self.W_mat[np.ix_(idx, idx)]
        Sigma = np.diag(1 - self.rho + self.rho * W.sum(axis=1)) - self.rho * W
        r = Sigma.sum(axis=1)
        P = Sigma - np.outer(r, r) / (self.k_0 + r.sum())
        return Sigma, P

    def _setup_prior_structure(self):
        a = np.asarray(self.assignment).astype(int)
        counts = np.bincount(a)
        if np.any(counts == 0):
            raise ValueError('Cluster labels must be contiguous 0..K-1, got '
                             f'{np.unique(a).tolist()}')
        self.assignment = a
        self.K = len(counts)
        self.order = np.argsort(a, kind='stable')

        d = self.dim_cov
        self._Dvec = np.ones(d)
        self._Dvec[0] = 1.0 / self.inter_scale

        self._idx, self._P = [], []
        logdet_Qinv = 0.0
        for c in range(self.K):
            idx = np.flatnonzero(a == c)          # ascending node order
            _, P = self._precision_factor(idx)
            self._idx.append(idx)
            self._P.append(P)
            sign, ld = np.linalg.slogdet(P)
            if sign <= 0:
                warnings.warn(f'Prior precision for cluster {c} is not positive definite')
            logdet_Qinv += d * ld + len(idx) * np.sum(np.log(self._Dvec))
        self._logdet_Q = -logdet_Qinv             # sum_k log det Q_k

        self._struct_assign = a.copy()
        self._Q = None
        self._Q_inv = None
        self._cache = None

    def _ensure_structure(self):
        a = np.asarray(self.assignment)
        if self._struct_assign is None or not np.array_equal(self._struct_assign, a):
            self._setup_prior_structure()

    def gen_B(self, indicies):
        '''
        Dense (Q_k, Q_k^{-1}) for the cluster with node indices `indicies`.
        Kept for compatibility; the optimiser does not use dense matrices.
        '''
        idx = np.asarray(indicies)
        n_k, d = len(idx), self.dim_cov
        Sigma, P = self._precision_factor(idx)
        A = inv(Sigma) + np.ones((n_k, n_k)) / self.k_0
        M = np.eye(d)
        M[0, 0] = self.inter_scale
        M_inv = np.eye(d)
        M_inv[0, 0] = 1.0 / self.inter_scale
        return np.kron(A, M), np.kron(P, M_inv)

    # Dense Q and Q_inv are built only if something asks for them
    def _build_dense_Q(self):
        self._ensure_structure()
        Dm = np.diag(self._Dvec)
        Dm_inv = np.diag(1.0 / self._Dvec)
        self._Q_inv = [np.kron(P, Dm) for P in self._P]
        self._Q = [np.kron(np.linalg.inv(P), Dm_inv) for P in self._P]

    @property
    def Q(self):
        if getattr(self, '_Q', None) is None:
            self._build_dense_Q()
        return self._Q

    @Q.setter
    def Q(self, value):
        self._Q = value

    @property
    def Q_inv(self):
        if getattr(self, '_Q_inv', None) is None:
            self._build_dense_Q()
        return self._Q_inv

    @Q_inv.setter
    def Q_inv(self, value):
        self._Q_inv = value

    def _theta_prior_parts(self, theta):
        '''quad = theta^T Q^{-1} theta and G = Q^{-1} theta (n_obs x d, node order).'''
        G = np.zeros_like(theta)
        quad = 0.0
        for idx, P in zip(self._idx, self._P):
            Gk = (P @ theta[idx]) * self._Dvec
            G[idx] = Gk
            quad += np.sum(theta[idx] * Gk)
        return quad, G

    # ==================================================================
    # Negative log-posterior (unnormalised): value+gradient, Hv, Hessian
    # ==================================================================
    def _negf_and_grad(self, x):
        nd = self.n_obs * self.dim_cov
        theta = x[:nd].reshape(self.n_obs, self.dim_cov)
        b = x[nd:]
        eta = np.einsum('imd,id->im', self.X, theta) + self.Z @ b + self.C
        w = np.exp(eta)

        quad, G = self._theta_prior_parts(theta)
        a3 = 0.5 * (2 * self.alpha + nd)
        den3 = 1 + quad / (2 * self.beta)
        a4 = 0.5 * (2 * self.mu + self.beta_dim_cov)
        den4 = 1 + (b @ b) / (2 * self.nu)

        f = (np.sum(self.y * (eta - self.C)) - w.sum()
             - a3 * np.log(den3) - a4 * np.log(den4))

        r = self.y - w
        g_theta = np.einsum('im,imd->id', r, self.X) - (a3 / self.beta) * G / den3
        g_beta = np.einsum('im,imb->b', r, self.Z) - (a4 / self.nu) * b / den4

        self._cache = (x.copy(), w, G, den3, den4)
        return -f, -np.concatenate([g_theta.ravel(), g_beta])

    def _ensure_cache(self, x):
        if self._cache is None or not np.array_equal(self._cache[0], x):
            self._negf_and_grad(x)
        return self._cache[1:]

    def _negf_hessp(self, x, v):
        w, G, den3, den4 = self._ensure_cache(x)
        nd = self.n_obs * self.dim_cov
        vt = v[:nd].reshape(self.n_obs, self.dim_cov)
        vb = v[nd:]
        b = x[nd:]

        ws = w * (np.einsum('imd,id->im', self.X, vt) + self.Z @ vb)
        h_theta = np.einsum('im,imd->id', ws, self.X)
        h_beta = np.einsum('im,imb->b', ws, self.Z)

        c3 = (2 * self.alpha + nd) / (2 * self.beta)
        _, Qv = self._theta_prior_parts(vt)
        h_theta += (c3 / den3) * Qv - (c3 / (self.beta * den3**2)) * G * np.sum(G * vt)

        c4 = (2 * self.mu + self.beta_dim_cov) / (2 * self.nu)
        h_beta += (c4 / den4) * vb - (c4 / (self.nu * den4**2)) * b * (b @ vb)
        return np.concatenate([h_theta.ravel(), h_beta])

    def _negf_hessian(self, x):
        '''Dense Hessian of the negative log-posterior.'''
        w, G, den3, den4 = self._ensure_cache(x)
        n, d, p = self.n_obs, self.dim_cov, self.beta_dim_cov
        nd = n * d
        b = x[nd:]
        H = np.zeros((nd + p, nd + p))

        blocks = np.arange(nd).reshape(n, d)
        H[blocks[:, :, None], blocks[:, None, :]] = np.einsum(
            'im,imd,ime->ide', w, self.X, self.X)
        H[:nd, nd:] = np.einsum('im,imd,imb->idb', w, self.X, self.Z).reshape(nd, p)
        H[nd:, :nd] = H[:nd, nd:].T
        H[nd:, nd:] = np.einsum('im,imb,imc->bc', w, self.Z, self.Z)

        c3 = (2 * self.alpha + nd) / (2 * self.beta)
        Dm = np.diag(self._Dvec)
        for idx, P in zip(self._idx, self._P):
            bi = blocks[idx].ravel()
            H[np.ix_(bi, bi)] += (c3 / den3) * np.kron(P, Dm)
        u = G.ravel()
        H[:nd, :nd] -= (c3 / (self.beta * den3**2)) * np.outer(u, u)

        c4 = (2 * self.mu + p) / (2 * self.nu)
        H[nd:, nd:] += (c4 / den4) * np.eye(p) - (c4 / (self.nu * den4**2)) * np.outer(b, b)
        return H

    # Compatibility wrappers (log-posterior f, not its negative)
    def func_to_optimise(self, thetabeta):
        self._ensure_structure()
        return -self._negf_and_grad(np.asarray(thetabeta, dtype=float))[0]

    def grad_to_optimise(self, thetabeta):
        self._ensure_structure()
        return -self._negf_and_grad(np.asarray(thetabeta, dtype=float))[1]

    def Hessian(self, thetabeta):
        self._ensure_structure()
        return -self._negf_hessian(np.asarray(thetabeta, dtype=float))

    def wrapped(self, thetabeta):
        self._ensure_structure()
        return self._negf_and_grad(np.asarray(thetabeta, dtype=float))[0]

    # ==================================================================
    # Fitting and Laplace approximation
    # ==================================================================
    def fit_model(self, x0):
        '''
        Two-stage optimisation of the log-posterior:
        1. L-BFGS-B from x0
        2. Newton-CG refinement using Hessian-vector products
        Returns the better of the two solutions.
        '''
        size = self.n_obs * self.dim_cov + self.beta_dim_cov
        if x0 is None or np.ndim(x0) == 0:            # e.g. start_1=True
            x0 = np.zeros(size)
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (size,):
            raise ValueError(
                f'Start vector has length {x0.size}, expected {size} '
                f'(n_obs={self.n_obs}, dim_cov={self.dim_cov}, '
                f'beta_dim_cov={self.beta_dim_cov})')

        self._cache = None
        res_1 = minimize(self._negf_and_grad, x0, jac=True, method='L-BFGS-B',
                         options={'maxiter': 500})
        res_2 = minimize(self._negf_and_grad, res_1.x, jac=True,
                         hessp=self._negf_hessp, method='Newton-CG',
                         options={'maxiter': 200, 'xtol': 1e-8})

        best = res_2 if np.isfinite(res_2.fun) and res_2.fun <= res_1.fun else res_1
        return best.x

    def point_estimate_theta_and_theta_k(self, starting_val=None, start_1=True):
        '''
        Posterior mode of (theta, beta) for the current partition.
        Sets self.thetabeta, self.theta and self.theta_k.
        '''
        self._setup_prior_structure()
        x0 = starting_val if starting_val is not None else start_1
        self.thetabeta = self.fit_model(x0)
        nd = self.n_obs * self.dim_cov
        self.theta = self.thetabeta[:nd].reshape(self.n_obs, self.dim_cov)
        self.theta_k = np.array([np.mean(self.theta[idx]) for idx in self._idx])

    def calculate_likelihood_given_clustering(self):
        '''
        Laplace approximation to log p(y | partition):

            log p(y | partition) ~ log p(y, x_hat) + (P/2) log(2 pi)
                                   - 0.5 log det(-Hessian at x_hat)

        log p(y, x_hat) includes all normalising constants of the Poisson
        likelihood and both multivariate-t priors.
        '''
        self._ensure_structure()
        x = np.asarray(self.thetabeta, dtype=float)
        n, d, p = self.n_obs, self.dim_cov, self.beta_dim_cov
        nd = n * d

        negf, _ = self._negf_and_grad(x)
        H = self._negf_hessian(x)
        sign, logdet_H = np.linalg.slogdet(H)
        if sign <= 0:
            warnings.warn('Hessian is not positive definite at the mode; '
                          'Laplace approximation unreliable')

        const_y = -np.sum(sc.gammaln(self.y + 1))
        const_theta = (sc.gammaln(self.alpha + nd / 2) - sc.gammaln(self.alpha)
                       - 0.5 * nd * np.log(2 * np.pi * self.beta)
                       - 0.5 * self._logdet_Q)
        const_beta = (sc.gammaln(self.mu + p / 2) - sc.gammaln(self.mu)
                      - 0.5 * p * np.log(2 * np.pi * self.nu))
        laplace = 0.5 * (nd + p) * np.log(2 * np.pi) - 0.5 * logdet_H

        self.likelihood = -negf + const_y + const_theta + const_beta + laplace

    # ==================================================================
    # Legacy helpers (kept in case the base class calls them)
    # ==================================================================
    def calc_gram(self, X):
        return [x.T @ x for x in X]

    def compute_det(self, X, B, lambda_):
        Xs = block_diag(*X)
        mat = lambda_ * B @ Xs.T @ Xs + np.eye(B.shape[0])
        return np.log(det(mat))

    def quad_term(self, Y, X, B, lambda_):
        mat = block_diag(*X)
        mat = lambda_ * (mat @ B @ mat.T) + np.eye(mat.shape[0])
        x = linalg.solve(mat, Y, assume_a="pos")
        return Y.T @ x
