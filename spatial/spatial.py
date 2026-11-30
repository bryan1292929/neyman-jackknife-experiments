"""Spatial network experiment: Section 6.2 and Section S4.2 (Table 2).

Graph G_0: n = 1000 points uniform on [0, 1]^2, joined when their distance is at most 0.045.
Design: RGCR with 1-hop-max clustering and independent randomization, p = 1/2 (Example 1):
W = ((A_j, B_j)), A_j ~ U[0, 1], B_j ~ Ber(p); unit i has cluster label c_i = argmax_{j in B_1(i)} A_j
and treatment Z_i = B_{c_i}. Exposures T_i = 1{Z_{B_1(i)} = 1}, C_i = 1{Z_{B_1(i)} = 0}, with
N_{i,1} = N_{i,0} = B_2(i). The propensities p_i, q_i are estimated from 40,000 stratified Monte Carlo
clusterings (footnote 7).
Estimator: Hajek.

Variance estimators. The baselines (Section S1) are applied to the linearized Hajek estimator,
the IPW estimator with Y_i replaced by the residual Y_i - mu_hat_w (Aronow and Samii, Section 7.2).
A = Cov(v) and the joint observation probabilities are estimated from 1,000,000 draws of the design.
    young            Young's inequality (Aronow and Samii)
    psd_bound        optimized PSD bound (Harshaw et al.), with B - A a sum of 100 PSD matrices,
                     one on the 1-hop closure of each cell of a 10 x 10 tiling (Section S4.2)
    spectral         spectral norm (Kandiros et al.)
    cauchy_schwarz   Cauchy-Schwarz (Lu et al.)
    hac              dependency graph HAC (Leung), G_ij = 1{d(i, j) <= 4}
    hac_psd          dependency graph HAC with PSD correction (Gao and Ding)
    nj               Neyman Jackknife (22): K = 32 parts V_k from k-means on the positions,
                     drop-and-recompute proxy with halo D_k = H_{V_k} = B_2(V_k)
    nj_cov           Neyman Jackknife (22) with the covariate proxy of Section S4.2; p~_i and q~_i are
                     estimated from 64 redraws of W_{V_k} (footnote 8)

Usage: python spatial.py  (about 10 min)  ->  results.json
"""
import json
import time

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2
import cvxpy as cp

n, r, p = 1000, 0.045, 0.5                 # units, edge radius, P(B_j = 1)
K = 32                                     # NJ parts
R2 = 0.75                                  # share of each arm field explained by its covariate
C_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)       # arm correlation c
SEED_GRAPH, SEEDS_COVARIATES = 0, (2010, 2011, 2012, 2013)
N_PROP, SEED_PROP = 40_000, 1              # clusterings for p_i, q_i
N_DESIGN, SEED_DESIGN = 1_000_000, 2024    # design draws for A and the joint observation probabilities
P_MIN = 0.002                              # pairs observed together less often are treated as unobservable
N_COND, SEED_COND = 64, 777                # redraws of W_{V_k} for p~_i, q~_i
N_DRAWS, CHUNK, SEED_DRAWS = 10_000, 2000, 11
z = 1.96
METHODS = ("young", "psd_bound", "spectral", "cauchy_schwarz", "hac", "hac_psd", "nj", "nj_cov")

# ------------------------------------------------------------------------------------------------
# Graph

pos = np.random.default_rng(SEED_GRAPH).random((n, 2))
edges = cKDTree(pos).query_pairs(r, output_type="ndarray")
B1 = sp.csr_matrix((np.ones(2 * len(edges) + n), (np.r_[edges[:, 0], edges[:, 1], np.arange(n)],
                                                  np.r_[edges[:, 1], edges[:, 0], np.arange(n)])), shape=(n, n))
B1.sort_indices()                          # B1[i, j] = 1{j in B_1(i)}
NBRS = (B1.indices, B1.indptr[:-1], np.repeat(np.arange(n), np.diff(B1.indptr)))   # neighbor lists


# ------------------------------------------------------------------------------------------------
# Design

def draw_W(rng):
    """One draw of W = ((A_j, B_j)): A_j ~ U[0, 1], drawn as Beta(1, 1), and B_j ~ Ber(p)."""
    return rng.beta(np.ones(n), 1.0), rng.random(n) < p


def cluster_labels(A, nbrs=NBRS):
    """c_i = argmax of A over B_1(i), for each listed unit (ties, which have probability zero, go to the
    largest index). nbrs = (neighbors, list starts, owner of each entry)."""
    nb, start, owner = nbrs
    Anb = A[..., nb]
    is_max = Anb == np.maximum.reduceat(Anb, start, axis=-1)[..., owner]
    return np.maximum.reduceat(np.where(is_max, nb, -1), start, axis=-1)


def exposures(Z, nbrs=NBRS):
    """T_i = 1{Z_{B_1(i)} = 1} and C_i = 1{Z_{B_1(i)} = 0}, for each listed unit."""
    nb, start, _ = nbrs
    Znb = Z[..., nb]
    return np.logical_and.reduceat(Znb, start, axis=-1), ~np.logical_or.reduceat(Znb, start, axis=-1)


def draw_exposures(rng, size):
    """T, C for `size` independent draws of the design."""
    T, C = np.empty((size, n), bool), np.empty((size, n), bool)
    for d in range(size):
        A, B = draw_W(rng)
        T[d], C[d] = exposures(B[cluster_labels(A)])
    return T, C


def propensities():
    """p_i, q_i by stratified Monte Carlo (Ugander and Yin): in each round, every unit j in turn is given
    the largest A. Given the clustering, P(T_i = 1) = p^k_i and P(C_i = 1) = (1 - p)^k_i, where k_i is
    the number of clusters that meet B_1(i)."""
    rng = np.random.default_rng(SEED_PROP)
    p_i, q_i = np.zeros(n), np.zeros(n)
    for _ in range(N_PROP // n):
        for j in range(n):
            A = draw_W(rng)[0]
            A[j] = 1.0
            k = (B1 @ sp.csr_matrix((np.ones(n), (np.arange(n), cluster_labels(A))), (n, n))).getnnz(axis=1)
            p_i += p ** k
            q_i += (1 - p) ** k
    return p_i / N_PROP, q_i / N_PROP


def tiling(rows, cols):
    """rows x cols tiling of the square into cells with (nearly) equal numbers of units: horizontal strips
    by y-rank, each cut by x-rank."""
    rank = lambda x: np.argsort(np.argsort(x))
    strip, cell = rank(pos[:, 1]) * rows // n, np.empty(n, int)
    for i in range(rows):
        idx = np.flatnonzero(strip == i)
        cell[idx] = i * cols + rank(pos[idx, 0]) * cols // len(idx)
    return cell


def partition():
    """The parts V_1, ..., V_K: k-means on the positions, started from the centroids of a 4 x 8 tiling."""
    cell = tiling(4, 8)
    start = np.array([pos[cell == k].mean(0) for k in range(K)])
    return kmeans2(pos, start, iter=50, minit="matrix")[1]


def kept_nj():
    """(K, n): row k indicates the units outside the halo D_k = {i : B_2(i) meets V_k}."""
    V = np.zeros((n, K))
    V[np.arange(n), partition()] = 1.0
    return ((B1 @ B1 @ V) == 0).T.astype(float)


# ------------------------------------------------------------------------------------------------
# Potential outcomes (Section S4.2)

def covariates():
    """x_0, x_1, u_0, u_1: the neighborhood average (A v)_i = |B_1(i)|^-1 sum_{j in B_1(i)} v_j applied
    twice to four standard normal vectors, centered, orthogonalized by Gram-Schmidt in the order
    x~_0, x~_1, u~_0, u~_1, then each rescaled to variance one."""
    average = sp.diags(1.0 / np.diff(B1.indptr)) @ B1
    normals = [np.random.default_rng(seed).standard_normal(n) for seed in SEEDS_COVARIATES]
    tilde = [average @ (average @ x) for x in normals]
    tilde = [x - x.mean() for x in tilde]
    basis = []
    for x in tilde:
        for h in basis:
            x = x - (x @ h) / (h @ h) * h
        basis.append(x)
    return [x / x.std() for x in basis]


def potential_outcomes(c):
    """Y_i(1) = 2 + eps_1i and Y_i(0) = eps_0i at arm correlation c, and X_i = (1, x_0i, x_1i)."""
    x0, x1, u0, u1 = covariates()
    eta0 = np.sqrt(R2) * x0 + np.sqrt(1 - R2) * u0
    eta1 = np.sqrt(R2) * x1 + np.sqrt(1 - R2) * u1
    eps0, eps1 = eta0, c * eta0 + np.sqrt(1 - c ** 2) * eta1
    return 2 + eps1, eps0, np.column_stack([np.ones(n), x0, x1])


# ------------------------------------------------------------------------------------------------
# Baseline matrices (Section S1)

def young_bound(A, unobservable):
    """B for Young's inequality: move each entry of A on a pair that is never observed together to
    the diagonal, as an absolute value."""
    B = np.where(unobservable, 0.0, A)
    B[np.diag_indices_from(B)] += np.abs(np.where(unobservable, A, 0.0)).sum(1)
    return B


def psd_bound(A, unobservable):
    """B = A + S minimizing ||B||_F, where S is a sum of PSD matrices S_c, one on the 1-hop closure of
    each cell c of a 10 x 10 tiling (both arms), and S = -A on the unobservable pairs. Unobservable
    pairs outside every block (none in this graph; kept as a safeguard) are handled by Young's inequality."""
    cell = tiling(10, 10)
    blocks = [np.flatnonzero(B1 @ (cell == c) > 0) for c in range(100)]
    blocks = [np.r_[blk, n + blk] for blk in blocks]
    covered = np.zeros_like(unobservable)
    for blk in blocks:
        covered[np.ix_(blk, blk)] = True
    A, unobservable = young_bound(A, unobservable & ~covered), unobservable & covered
    scale = np.abs(A).max()                                       # SCS tolerances are absolute
    A = A / scale
    # the entries of sum_c S_c on the union of the blocks, as a sparse linear map of the S_c
    keys = np.concatenate([(np.minimum.outer(blk, blk) * 2 * n + np.maximum.outer(blk, blk)).ravel()
                           for blk in blocks])                    # pair (k, l), k <= l, as k * 2n + l
    support = np.unique(keys)
    k, l = support // (2 * n), support % (2 * n)
    to_support = sp.csr_matrix((np.where(keys // (2 * n) == keys % (2 * n), 1.0, 0.5),
                                (np.searchsorted(support, keys), np.arange(len(keys)))),
                               shape=(len(support), len(keys)))
    S = [cp.Variable((len(blk), len(blk)), PSD=True) for blk in blocks]
    S_sum = to_support @ cp.hstack([cp.vec(Sc, order="C") for Sc in S])
    a, weight = A[k, l], np.where(k == l, 1.0, np.sqrt(2.0))      # weights give the Frobenius norm
    fixed = np.flatnonzero(unobservable[k, l])
    cp.Problem(cp.Minimize(cp.norm(cp.multiply(weight, a + S_sum))),
               [S_sum[fixed] == -a[fixed]]).solve(solver=cp.SCS, eps=1e-6, max_iters=50_000)
    S_val = np.zeros_like(A)
    for blk, Sc in zip(blocks, S):
        S_val[np.ix_(blk, blk)] += Sc.value
    S_val = (S_val + S_val.T) / 2
    S_val[unobservable] = -A[unobservable]                        # impose the constraint exactly,
    S_val -= min(0.0, np.linalg.eigvalsh(S_val).min()) * np.eye(2 * n)   # then restore S >= 0
    return scale * (A + S_val)


def design():
    """Propensities, the baseline matrices and the NJ deletions.

    theta = (Y_i(1), Y_i(0)) and v = (T_i / p_i, -C_i / q_i), so the HT estimator is v' theta / n and
    A = Cov(v). A is set to zero beyond graph distance 4, where the entries of v are independent.
    """
    d = {}
    d["p"], d["q"] = propensities()
    pq = np.r_[d["p"], d["q"]]
    sign = np.r_[np.ones(n), -np.ones(n)]
    rng = np.random.default_rng(SEED_DESIGN)
    count1, count2 = np.zeros(2 * n), np.zeros((2 * n, 2 * n))
    for start in range(0, N_DESIGN, 10_000):
        T, C = draw_exposures(rng, min(10_000, N_DESIGN - start))
        obs = np.hstack([T, C]).astype(float)                     # 1{theta_k observed}
        count1 += obs.sum(0)
        count2 += obs.T @ obs
    P = count2 / N_DESIGN                                         # P(theta_k and theta_l both observed)
    Ev = sign * count1 / N_DESIGN / pq
    Evv = np.outer(sign, sign) * P / np.outer(pq, pq)
    band = (B1 @ B1 @ B1 @ B1).toarray() > 0                      # graph distance <= 4
    band2 = np.tile(band, (2, 2))
    A = np.where(band2, Evv - np.outer(Ev, Ev), 0.0)
    unobservable = band2 & (P < P_MIN)
    ipw = lambda B: np.divide(B, P, out=np.zeros_like(B), where=P > 0)   # x' ipw(B) x estimates theta' B theta
    d["Q_A"] = ipw(A)
    d["Q_young"] = ipw(young_bound(A, unobservable))
    d["Q_psd"] = ipw(psd_bound(A, unobservable))
    d["lambda_1"], d["P_diag"] = np.linalg.eigvalsh(A).max(), np.diag(P)
    d["G"] = band.astype(float)                                   # dependency graph
    eigval, eigvec = np.linalg.eigh(d["G"])
    d["G_plus"] = (eigvec * np.maximum(eigval, 0)) @ eigvec.T
    d["keep"] = kept_nj()
    return d


# ------------------------------------------------------------------------------------------------
# Conditional propensities p~_i = P(T_i = 1 | W_{-V_k}), q~_i = P(C_i = 1 | W_{-V_k}) on each halo

def neighbor_lists(units, local=None):
    """(neighbors, list starts, owner of each entry) for the given units; neighbors are mapped
    through `local` if given."""
    lists = [B1.indices[B1.indptr[i]:B1.indptr[i + 1]] for i in units]
    nb, size = np.concatenate(lists), [len(x) for x in lists]
    if local is not None:
        nb = local[nb]
    return nb, np.cumsum([0] + size[:-1]), np.repeat(np.arange(len(units)), size)


def part_geometry(part):
    """For each part: V_k, its halo D_k, the neighbor lists of R_k = B_1(D_k) (whose cluster labels set
    Z on B_1(D_k)), and the neighbor lists of D_k indexed within R_k."""
    B2, geometry = B1 @ B1, []
    for k in range(K):
        Vk = np.flatnonzero(part == k)
        Dk = np.flatnonzero(np.asarray(B2[:, Vk].sum(1)).ravel())
        Rk = np.flatnonzero(np.asarray(B1[:, Dk].sum(1)).ravel())
        local = np.full(n, -1)
        local[Rk] = np.arange(len(Rk))
        geometry.append((Vk, Dk, neighbor_lists(Rk), neighbor_lists(Dk, local)))
    return geometry


def conditional_propensities(A, B, Vk, Dk, nbrs_R, nbrs_D, rng, p_i, q_i):
    """p~_i / p_i and q~_i / q_i for i in D_k, from N_COND redraws of W_{V_k} with W_{-V_k} fixed."""
    A_re, B_re = np.tile(A, (N_COND, 1)), np.tile(B, (N_COND, 1))
    A_re[:, Vk] = rng.beta(np.ones((len(Vk), 1)), 1.0, (len(Vk), N_COND)).T
    B_re[:, Vk] = (rng.random((len(Vk), N_COND)) < p).T
    Z_R = np.take_along_axis(B_re, cluster_labels(A_re, nbrs_R), 1)
    T, C = exposures(Z_R, nbrs_D)
    return T.mean(0) / p_i[Dk], C.mean(0) / q_i[Dk]


def draw_assignments(d):
    """T, C for the N_DRAWS randomizations and, for each draw and part, p~_i / p_i and q~_i / q_i on D_k."""
    geometry = part_geometry(partition())
    halos = [g[1] for g in geometry]
    offset = np.cumsum([0] + [len(Dk) for Dk in halos])
    rng, rng_cond = np.random.default_rng(SEED_DRAWS), np.random.default_rng(SEED_COND)
    T, C = np.empty((N_DRAWS, n), bool), np.empty((N_DRAWS, n), bool)
    p_ratio, q_ratio = (np.empty((N_DRAWS, offset[-1]), np.float32) for _ in range(2))
    for draw in range(N_DRAWS):
        A, B = draw_W(rng)
        T[draw], C[draw] = exposures(B[cluster_labels(A)])
        for k, g in enumerate(geometry):
            p_ratio[draw, offset[k]:offset[k + 1]], q_ratio[draw, offset[k]:offset[k + 1]] = \
                conditional_propensities(A, B, *g, rng_cond, d["p"], d["q"])
    return T, C, p_ratio, q_ratio, halos, offset


# ------------------------------------------------------------------------------------------------
# Monte Carlo

def quad(Q, x):
    """x_r' Q x_r for each row x_r of x."""
    return ((x @ Q) * x).sum(1)


def wls(w, X, Y, keep):
    """beta_hat minimizing sum_j w_j (Y_j - X_j' beta)^2 over the units kept by each deletion.
    w: (draws, n); keep: (n, K). Returns (draws, K, dim X)."""
    dim = X.shape[1]
    XWX = np.stack([np.stack([(w * X[:, a] * X[:, b]) @ keep for b in range(dim)], -1) for a in range(dim)], -2)
    XWY = np.stack([(w * X[:, a] * Y) @ keep for a in range(dim)], -1)
    return np.linalg.solve(XWX, XWY[..., None])[..., 0]


def simulate(Y1, Y0, X, d, draws):
    """tau_hat and every variance estimate over the N_DRAWS randomizations."""
    T_all, C_all, p_ratio, q_ratio, halos, offset = draws
    keep = d["keep"].T
    tau_hat, V = [], {k: [] for k in METHODS}
    for start in range(0, N_DRAWS, CHUNK):
        rows = slice(start, start + CHUNK)
        Ti, Ci = T_all[rows], C_all[rows]
        wT, wC = Ti / d["p"], Ci / d["q"]
        mu1 = (wT @ Y1)[:, None] / wT.sum(1, keepdims=True)
        mu0 = (wC @ Y0)[:, None] / wC.sum(1, keepdims=True)
        t_hat = (mu1 - mu0)[:, 0]
        tau_hat.append(t_hat)

        x = np.hstack([Ti * (Y1 - mu1), Ci * (Y0 - mu0)])     # observed entries of theta (residuals)
        V["young"].append(quad(d["Q_young"], x) / n ** 2)
        V["psd_bound"].append(quad(d["Q_psd"], x) / n ** 2)
        V["spectral"].append(d["lambda_1"] * (x ** 2 / d["P_diag"]).sum(1) / n ** 2)
        v1 = np.maximum(quad(d["Q_A"][:n, :n], x[:, :n]), 0) / n ** 2   # estimates of Var(mu_hat_1),
        v0 = np.maximum(quad(d["Q_A"][n:, n:], x[:, n:]), 0) / n ** 2   # Var(mu_hat_0)
        V["cauchy_schwarz"].append((np.sqrt(v1) + np.sqrt(v0)) ** 2)
        psi = wT * (Y1 - mu1) - wC * (Y0 - mu0)               # sums to zero, so no centering is needed
        V["hac"].append(quad(d["G"], psi) / n ** 2)
        V["hac_psd"].append(quad(d["G_plus"], psi) / n ** 2)

        # drop-and-recompute proxy f^(-V_k)
        f = ((wT * Y1) @ keep) / (wT @ keep) - ((wC * Y0) @ keep) / (wC @ keep)
        V["nj"].append(((t_hat[:, None] - f) ** 2).sum(1))
        # covariate proxy: sum_{i in D_k} (p~_i / p_i) X_i, and likewise for the control arm; the first
        # entry is sum_{i in D_k} p~_i / p_i, since X_i0 = 1
        Xp = np.stack([p_ratio[rows, offset[k]:offset[k + 1]] @ X[Dk] for k, Dk in enumerate(halos)], 1)
        Xq = np.stack([q_ratio[rows, offset[k]:offset[k + 1]] @ X[Dk] for k, Dk in enumerate(halos)], 1)
        imputed1 = (wls(wT, X, Y1, keep) * Xp).sum(-1)        # sum_{i in D_k} (p~_i / p_i) mu_hat_i1
        imputed0 = (wls(wC, X, Y0, keep) * Xq).sum(-1)
        f = (((wT * Y1) @ keep + imputed1) / (wT @ keep + Xp[..., 0])
             - ((wC * Y0) @ keep + imputed0) / (wC @ keep + Xq[..., 0]))
        V["nj_cov"].append(((t_hat[:, None] - f) ** 2).sum(1))
    return np.concatenate(tau_hat), {k: np.concatenate(v) for k, v in V.items()}


if __name__ == "__main__":
    start = time.time()
    d = design()
    print(f"design: {time.time() - start:.0f} s", flush=True)
    draws = draw_assignments(d)
    print(f"assignments and conditional propensities: {time.time() - start:.0f} s", flush=True)
    results = {}
    for c in C_GRID:
        Y1, Y0, X = potential_outcomes(c)
        tau = (Y1 - Y0).mean()
        tau_hat, V = simulate(Y1, Y0, X, d, draws)
        var = tau_hat.var(ddof=1)
        covered = lambda v: np.abs(tau_hat - tau) <= z * np.sqrt(np.maximum(v, 0))
        results[f"c={c:g}"] = {"var_tau_hat": var, **{
            k: {"ratio": v.mean() / var, "coverage": covered(v).mean()} for k, v in V.items()}}
        print(f"c = {c:+.1f}: sd(tau_hat) = {np.sqrt(var):.3f}, "
              f"NJ ratio = {V['nj'].mean() / var:.2f} ({time.time() - start:.0f} s)", flush=True)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=1)
