"""Switchback experiment: Section 6.1 and Section S4.1 (Table 1).

Design: T = 10,000 time steps in m = 100 blocks of T/m = 100 steps; W_j ~ Ber(1/2) independently
and Z_t = W_j for t in block j. For j >= 2, the first b = 30 steps of block j are burn-in units with
N_t = {j - 1, j}; all other steps of block j have N_t = {j}.
Estimator: Hajek, tau_hat = mu_hat_1 - mu_hat_0 with T_t = 1{W_{N_t} = 1}, C_t = 1{W_{N_t} = 0}.

All steps in the burn-in part (or the focal part) of a block share the same exposure set, so the
baselines treat each part as one outcome unit with its averaged outcome (Section S4.1). This does
not change tau_hat or either jackknife. Outcomes are linear in Z, so the part means are affine in W.

Variance estimators. The baselines (Section S1) are applied to the linearized Hajek estimator,
the IPW estimator with Y_t replaced by the residual Y_t - mu_hat_w (Aronow and Samii, Section 7.2).
    young            Young's inequality (Aronow and Samii)
    psd_bound        optimized PSD bound (Harshaw et al.)
    spectral         spectral norm (Kandiros et al.)
    cauchy_schwarz   Cauchy-Schwarz (Lu et al.)
    hac              dependency graph HAC (Leung)
    hac_psd          dependency graph HAC with PSD correction (Gao and Ding)
    block_jk         block jackknife of Hu and Wager, Algorithm 2 (Section S4.1)
    nj               Neyman Jackknife (5): S = {l, ..., l + s - 1} with l ~ Unif[m], wrapping from m
                     to 1, s = 5, s_eff = s; drop-and-recompute proxy

Usage: python switchback.py  (about 20 s)  ->  results.json
"""
import json
import time

import numpy as np
import cvxpy as cp
from scipy.signal import lfilter

T, m, b = 10_000, 100, 30                  # time steps, blocks, burn-in length
L = T // m                                 # block length
n_parts = 2 * m                            # burn-in part and focal part of each block
phi, gamma, alpha = 0.9, 0.3, 0.1          # AR(1) coefficient, carryover strength, carryover decay rate
s = 5                                      # NJ update-set size
C_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)       # arm correlation c
N_DRAWS, CHUNK = 200_000, 4000             # randomizations, randomizations per batch
SEED_PATHS, SEED_DRAWS = (0, 71), 11
z = 1.96
METHODS = ("young", "psd_bound", "spectral", "cauchy_schwarz", "hac", "hac_psd", "block_jk", "nj")


# ------------------------------------------------------------------------------------------------
# Potential outcomes (Section S4.1)

def ar1_paths():
    """eta_0, eta_1: two stationary AR(1) paths eta~_z, centered, eta~_1 replaced by its residual after
    projecting onto eta~_0, then each rescaled to variance one."""
    rng = np.random.default_rng(SEED_PATHS)

    def ar1():
        nu = rng.standard_normal(T)
        eta = np.empty(T)
        eta[0] = nu[0]
        for t in range(1, T):
            eta[t] = phi * eta[t - 1] + np.sqrt(1 - phi ** 2) * nu[t]
        return eta

    eta0, eta1 = ar1(), ar1()
    eta0, eta1 = eta0 - eta0.mean(), eta1 - eta1.mean()
    eta1 = eta1 - (eta1 @ eta0) / (eta0 @ eta0) * eta0
    return eta0 / eta0.std(), eta1 / eta1.std()


def arm_baselines(c):
    """eps_0, eps_1 with empirical correlation c."""
    eta0, eta1 = ar1_paths()
    return eta0, c * eta0 + np.sqrt(1 - c ** 2) * eta1


def outcomes(Z, eps0, eps1):
    """Y_t(Z) = (1 - Z_t) eps_0t + Z_t (2 + eps_1t) + gamma sum_{s>=1} (1 - alpha)^s Z_{t-s}."""
    kappa = 1 - alpha
    carryover = gamma * lfilter([0.0, kappa], [1.0, -kappa], Z, axis=-1)
    return (1 - Z) * eps0 + Z * (2 + eps1) + carryover


def part_means(Y):
    """Mean of Y over the burn-in part and the focal part of each block, in time order."""
    Yb = Y.reshape(len(Y), m, L)
    return np.stack([Yb[:, :, :b].mean(2), Yb[:, :, b:].mean(2)], axis=2).reshape(len(Y), n_parts)


def potential_outcomes(c):
    """Part means Ybar(W) = Ybar_0 + W @ D, and the GATE tau."""
    eps0, eps1 = arm_baselines(c)
    paths = np.repeat(np.vstack([np.zeros(m), np.eye(m)]), L, axis=1)   # W = 0, then W = e_j for each j
    Ybar = part_means(outcomes(paths, eps0, eps1))
    tau = (outcomes(np.ones(T), eps0, eps1) - outcomes(np.zeros(T), eps0, eps1)).mean()
    return Ybar[0], Ybar[1:] - Ybar[0], tau


# ------------------------------------------------------------------------------------------------
# Design quantities

def exposure_sets():
    """N_k for the 2m parts, blocks indexed 0, ..., m - 1. Block 0 has no burn-in units; both its parts
    have N_k = {0}."""
    return [N for j in range(m) for N in (({j - 1, j} if j > 0 else {j}), {j})]


def young_bound(A, unobservable):
    """B for Young's inequality: move each entry of A on a pair that is never observed together to
    the diagonal, as an absolute value."""
    B = np.where(unobservable, 0.0, A)
    B[np.diag_indices_from(B)] += np.abs(np.where(unobservable, A, 0.0)).sum(1)
    return B


def psd_bound(A, unobservable):
    """B = A + S with S PSD and S = -A on the unobservable pairs, minimizing ||B||_F."""
    scale = np.abs(A).max()                                   # SCS tolerances are absolute
    A = A / scale
    S = cp.Variable(A.shape, PSD=True)
    rows, cols = np.where(np.triu(unobservable))
    cp.Problem(cp.Minimize(cp.norm(A + S, "fro")),
               [S[rows, cols] == -A[rows, cols]]).solve(solver=cp.SCS, eps=1e-7, max_iters=50_000)
    S = (S.value + S.value.T) / 2
    S[unobservable] = -A[unobservable]                        # impose the constraint exactly,
    S -= min(0.0, np.linalg.eigvalsh(S).min()) * np.eye(len(S))   # then restore S >= 0
    return scale * (A + S)


def kept(deleted):
    """(2m, number of deletions): column a indicates the parts kept by deletion a."""
    keep = np.ones((len(deleted), n_parts))
    for a, parts in enumerate(deleted):
        keep[a, list(parts)] = 0.0
    return keep.T


def design():
    """Propensities, the baseline matrices of Section S1 and the deletion sets of both jackknives.

    theta = (Ybar_k(1), Ybar_k(0)) over the parts k and v = (n_k T_k / p_k, -n_k C_k / q_k), so the
    HT estimator is v' theta / T, A = Cov(v), and P[k, l] = P(theta_k and theta_l both observed).
    """
    N = exposure_sets()
    E = np.array([[j in Nk for j in range(m)] for Nk in N], dtype=float)   # part-block incidence
    size, shared = E.sum(1), E @ E.T
    d = {"E": E, "size": size,
         "p": 0.5 ** size,                                    # p_k = q_k
         "n_k": np.tile([b, L - b], m).astype(float)}         # time steps in part k
    nn = np.outer(d["n_k"], d["n_k"])
    A_same, A_cross = nn * (2.0 ** shared - 1), nn * (shared > 0)
    A = np.block([[A_same, A_cross], [A_cross, A_same]])
    P_same = 0.5 ** (size[:, None] + size[None, :] - shared)
    P_cross = np.where(shared > 0, 0.0, 0.5 ** (size[:, None] + size[None, :]))
    P = np.block([[P_same, P_cross], [P_cross, P_same]])
    unobservable = P == 0
    ipw = lambda B: np.divide(B, P, out=np.zeros_like(B), where=P > 0)   # x' ipw(B) x estimates theta' B theta
    d["Q_A"], d["Q_young"], d["Q_psd"] = ipw(A), ipw(young_bound(A, unobservable)), ipw(psd_bound(A, unobservable))
    d["lambda_1"], d["P_diag"] = np.linalg.eigvalsh(A).max(), np.diag(P)
    d["G"] = (shared > 0).astype(float)                       # dependency graph: parts sharing a block
    eigval, eigvec = np.linalg.eigh(d["G"])
    d["G_plus"] = (eigvec * np.maximum(eigval, 0)) @ eigvec.T
    # NJ: the halo H_S = parts k with N_k meeting S, for each of the m update sets
    S_all = [set(np.arange(l, l + s) % m) for l in range(m)]
    d["keep_nj"] = kept([[k for k, Nk in enumerate(N) if Nk & S] for S in S_all])
    # block jackknife: A_j = focal part of block j, both parts of block j + 1, burn-in part of block j + 2
    d["keep_bjk"] = kept([range(2 * j + 1, 2 * j + 5) for j in range(m - 2)])
    return d


# ------------------------------------------------------------------------------------------------
# Monte Carlo

def quad(Q, x):
    """x_r' Q x_r for each row x_r of x."""
    return ((x @ Q) * x).sum(1)


def simulate(Ybar0, D, d):
    """tau_hat and every variance estimate over N_DRAWS randomizations."""
    rng = np.random.default_rng(SEED_DRAWS)
    s_eff = s                                                 # Lemma 6
    hajek = lambda wT, wC, Y, keep: ((wT * Y) @ keep) / (wT @ keep) - ((wC * Y) @ keep) / (wC @ keep)
    tau_hat, V = [], {k: [] for k in METHODS}
    for start in range(0, N_DRAWS, CHUNK):
        W = rng.integers(0, 2, size=(min(CHUNK, N_DRAWS - start), m)).astype(float)
        Y = Ybar0 + W @ D
        count = W @ d["E"].T
        Tk, Ck = count == d["size"], count == 0
        wT, wC = d["n_k"] * Tk / d["p"], d["n_k"] * Ck / d["p"]
        mu1 = (wT * Y).sum(1, keepdims=True) / wT.sum(1, keepdims=True)
        mu0 = (wC * Y).sum(1, keepdims=True) / wC.sum(1, keepdims=True)
        t_hat = (mu1 - mu0)[:, 0]
        tau_hat.append(t_hat)

        x = np.hstack([Tk * (Y - mu1), Ck * (Y - mu0)])       # observed entries of theta (residuals)
        V["young"].append(quad(d["Q_young"], x) / T ** 2)
        V["psd_bound"].append(quad(d["Q_psd"], x) / T ** 2)
        V["spectral"].append(d["lambda_1"] * (x ** 2 / d["P_diag"]).sum(1) / T ** 2)
        k = n_parts
        v1 = np.maximum(quad(d["Q_A"][:k, :k], x[:, :k]), 0) / T ** 2   # estimates of Var(mu_hat_1),
        v0 = np.maximum(quad(d["Q_A"][k:, k:], x[:, k:]), 0) / T ** 2   # Var(mu_hat_0)
        V["cauchy_schwarz"].append((np.sqrt(v1) + np.sqrt(v0)) ** 2)
        psi = wT * (Y - mu1) - wC * (Y - mu0)                 # sums to zero, so no centering is needed
        V["hac"].append(quad(d["G"], psi) / T ** 2)
        V["hac_psd"].append(quad(d["G_plus"], psi) / T ** 2)
        f_bjk = hajek(wT, wC, Y, d["keep_bjk"])
        V["block_jk"].append((m - 3) ** 2 / (2 * (m - 2) ** 2) * ((t_hat[:, None] - f_bjk) ** 2).sum(1))
        f_nj = hajek(wT, wC, Y, d["keep_nj"])
        V["nj"].append(m / s_eff * ((t_hat[:, None] - f_nj) ** 2).mean(1))
    return np.concatenate(tau_hat), {k: np.concatenate(v) for k, v in V.items()}


if __name__ == "__main__":
    start = time.time()
    d = design()
    results = {}
    for c in C_GRID:
        Ybar0, D, tau = potential_outcomes(c)
        tau_hat, V = simulate(Ybar0, D, d)
        var = tau_hat.var(ddof=1)
        covered = lambda v: np.abs(tau_hat - tau) <= z * np.sqrt(np.maximum(v, 0))
        results[f"c={c:g}"] = {"var_tau_hat": var, **{
            k: {"ratio": v.mean() / var, "coverage": covered(v).mean()} for k, v in V.items()}}
        print(f"c = {c:+.1f}: sd(tau_hat) = {np.sqrt(var):.3f}, "
              f"NJ ratio = {V['nj'].mean() / var:.2f} ({time.time() - start:.0f} s)", flush=True)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=1)
