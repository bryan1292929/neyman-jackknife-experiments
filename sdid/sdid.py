"""SDID with spillovers: Section 6.3 and Section S4.3 (Table 3).

Graph G_0: n = 300 points uniform on [0, 1]^2; the 2n closest pairs are joined (average degree 4).
Panel: T_0 = 8 pre-treatment periods and one post-treatment period (Section S4.3).
Design: completely randomized requester design (Example 3). Exactly n_1 = 30 requests are granted;
granting i treats B_1(i). T_i = 1{i granted} and C_i = 1{no granted unit within 2 hops of i}.
Estimator: SDID (Arkhangelsky et al.) on the treated units and the donors {j : C_j = 1}.

Variance estimators:
    jackknife    SDID jackknife, weights held fixed (as in synthdid::jackknife_se)
    bootstrap    SDID bootstrap with 200 replicates (as in synthdid::bootstrap_se)
    nj_s0=1      Neyman Jackknife (14) with 500 update sets S of s_1 = 1 granted and s_0 = 1 ungranted unit
    nj_s0=2      the same with s_0 = 2 ungranted units
                 Proxy f^(-S): SDID on T^(-S) = granted units outside S and C^(-S) = donors with no unit
                 of S within two hops, re-solving omega, lambda and zeta (omega from a random start).

Ratio and Cov. use 10,000 randomizations per gamma; Var(tau_hat) uses 20,000 separate randomizations.

Usage: python sdid.py [gamma ...]  (default: all five; about 15 min per gamma with 4 processes)
       ->  results.json (only the listed gammas are updated)
"""
import json
import math
import os
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")       # one BLAS thread per worker process

from multiprocessing import Pool

import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import pdist, squareform

n, T0, n1 = 300, 8, 30                     # units, pre-treatment periods, granted requests
n0 = n - n1
SEED = 20261008                            # every stream is np.random.default_rng([SEED, key, ...])
KEY_TIME, KEY_FIELDS, KEY_SHOCKS, KEY_THETA = 4242, 4243, 4244, 5150   # keys of the world's streams
KEY_VAR, KEY_DRAW, KEY_NJ1, KEY_BOOT = 555, 777, 778, 999              # keys of the randomizations' streams
KEY_START = 1234                           # key of the optimizer's random starting values
GAMMAS = (0, 0.25, 0.5, 0.75, 1)           # spillover strength gamma
N_REPS, N_VAR = 10_000, 20_000             # randomizations for Ratio and Cov., and for Var(tau_hat)
N_SETS, N_BOOT = 500, 200                  # NJ update sets, bootstrap replicates
s1 = 1                                     # granted units per NJ update set
WORKERS = 4
z = 1.96
METHODS = ("jackknife", "bootstrap", "nj_s0=1", "nj_s0=2")


# ------------------------------------------------------------------------------------------------
# Potential outcomes (Section S4.3)

def gp_draws(pos, k, seed, length=0.2, n_waves=200):
    """k independent draws of GP(0, Sigma), Sigma(p, p') = exp(-|p - p'|^2 / (2 length^2)), at pos.
    Each draw is approximated by n_waves random cosine waves and standardized across units."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(k):
        freq = rng.normal(0, 1 / length, (n_waves, 2))
        phase = rng.uniform(0, 2 * math.pi, n_waves)
        f = np.cos(pos @ freq.T + phase).sum(1)
        draws.append((f - f.mean()) / f.std())
    return np.column_stack(draws)


def make_world():
    """Graph and control-arm panel Y_it(0) = a_i + b_t + g_i' F_t + 0.5 s_it + e_it, t = 1, ..., T_0 + 1,
    and the unit effects theta_i ~ N(1, 0.3^2)."""
    pos = np.random.default_rng(SEED).uniform(size=(n, 2))
    dist = squareform(pdist(pos))
    radius = np.sort(pdist(pos))[2 * n - 1]
    adj = (dist <= radius) & ~np.eye(n, dtype=bool)
    B1 = adj | np.eye(n, dtype=bool)                          # B1[i, j] = 1{j in B_1(i)}
    B2 = (B1.astype(int) @ B1.astype(int)) > 0                # B2[i, j] = 1{j in B_2(i)}
    fields = gp_draws(pos, 3, [SEED, KEY_FIELDS])
    a, g = fields[:, 0], fields[:, 1:]                        # unit fixed effects, factor loadings
    s = gp_draws(pos, T0 + 1, [SEED, KEY_SHOCKS])                   # spatial shocks, s[:, t - 1] = s^(t)
    rng = np.random.default_rng([SEED, KEY_TIME])
    b = 0.2 * np.arange(T0 + 1) + rng.normal(0, 0.3, T0 + 1)  # time effects b_t = 0.2 (t - 1) + N(0, 0.3^2)
    F = rng.normal(0, 1, (T0 + 1, 2))                         # factors F_t
    e = rng.normal(0, 0.5, (n, T0 + 1))                       # noise e_it
    Y = a[:, None] + b[None, :] + g @ F.T + 0.5 * s + e
    theta = np.random.default_rng([SEED, KEY_THETA, 0]).normal(1, 0.3, n)
    return dict(pos=pos, adj=adj, B1=B1, B2=B2.astype(np.int32), degree=adj.sum(1),
                Y_pre=Y[:, :T0], Y0_post=Y[:, T0], theta=theta)


class Panel:
    """The fixed world at spillover strength gamma:
    Y_{i,T_0+1}(1_{B_1(i)}) = Y_{i,T_0+1}(0) + theta_i + gamma (|B_1(i)| - 1)."""

    def __init__(self, gamma):
        self.world = make_world()
        self.Y0 = self.world["Y0_post"]
        self.Y1 = self.Y0 + self.world["theta"] + gamma * self.world["degree"]
        self.tau = (self.Y1 - self.Y0).mean()

    def sample(self, granted):
        """Observed post-period outcomes, the treated units (T_i = 1) and the donors (C_i = 1) for a
        granted set. Units with B_1(i) partly treated have no specified outcome and get NaN; SDID never
        uses them."""
        Z = self.world["B1"][granted].any(0)                  # Z_i = 1 if i is in B_1 of a granted unit
        n_treated = self.world["B1"].astype(int) @ Z          # number of treated units in B_1(i)
        full = n_treated == self.world["B1"].sum(1)
        Y_post = np.where(full, self.Y1, np.where(n_treated == 0, self.Y0, np.nan))
        donors = np.flatnonzero(self.world["B2"][:, granted].sum(1) == 0)
        return Y_post, np.sort(granted), donors

    def tau_hat(self, granted, rng):
        Y_post, treated, donors = self.sample(granted)
        return sdid(self.world["Y_pre"], Y_post, treated, donors, rng)["tau_hat"]


_panels = {}


def get_panel(gamma):
    """Panel(gamma), built once per process."""
    if gamma not in _panels:
        _panels[gamma] = Panel(gamma)
    return _panels[gamma]


def draw_granted(rng):
    """The n_1 granted requests of one draw of the design."""
    return np.sort(rng.choice(n, n1, replace=False))


# ------------------------------------------------------------------------------------------------
# SDID

def project_simplex(x):
    """Euclidean projection of x onto the simplex."""
    u = np.sort(x)[::-1]
    shift = (np.cumsum(u) - 1) / np.arange(1, len(x) + 1)
    return np.maximum(x - shift[np.nonzero(u > shift)[0][-1]], 0)


def simplex_ls_few_columns(M, y, eta):
    """argmin over the simplex of ||M w - y||^2 + eta ||w||^2, for few columns (the time weights).
    On the simplex M w - y = (M - y 1') w, and the objective is then homogeneous of degree 2 in w,
    so NNLS with the extra row scale * (1' w - 1) gives the minimizer up to scale."""
    k = M.shape[1]
    M = np.vstack([M - y[:, None], math.sqrt(eta) * np.eye(k)])
    scale = np.abs(M).max() + 1e-300
    M = np.vstack([M, scale * np.ones((1, k))])
    rhs = np.zeros(M.shape[0])
    rhs[-1] = scale
    w, _ = nnls(M, rhs)
    return w / w.sum() if w.sum() > 0 else np.full(k, 1 / k)


def simplex_ls_few_rows(M, y, eta, r):
    """The same problem for few rows and eta > 0 (the unit weights), by Newton steps with step halving on
    the concave dual D(r) = 2 r'(y - M w) - r'r + eta w'w, where w = project_simplex(M' r / eta).
    The dual is strictly concave, so up to the stopping tolerance the result does not depend on the
    starting value r."""
    def dual(r):
        w = project_simplex(M.T @ r / eta)
        resid = y - M @ w
        return w, resid, 2 * r @ resid - r @ r + eta * (w @ w)

    w, resid, value = dual(r)
    tol = 1e-12 * (1 + np.abs(y).max())
    for _ in range(100):
        grad = resid - r
        if np.abs(grad).max() <= tol:
            return w
        Ma = M[:, w > 0]
        Ma = Ma - Ma.mean(1, keepdims=True)
        step = np.linalg.solve(np.eye(len(y)) + Ma @ Ma.T / eta, grad)
        t = 1.0
        while t > 1e-9:
            w_new, resid_new, value_new = dual(r + t * step)
            if value_new >= value + 1e-4 * t * 2 * (grad @ step):
                break
            t /= 2
        else:
            break
        r, w, resid, value = r + t * step, w_new, resid_new, value_new
    return w


def sdid(Y_pre, Y_post, treated, donors, rng, zeta=None):
    """SDID estimate with unit weights omega and time weights lambda; the intercepts omega_0 and
    lambda_0 are removed by centering. zeta = (zeta_omega, zeta_lambda) defaults to (n_1^(1/4) sigma,
    1e-6 sigma), sigma = sd of the donors' first differences in the pre-period; zeta_lambda is a
    negligible ridge that keeps the time weights unique. The omega problem starts at a random point
    r ~ N(0, sd(y)^2 I) drawn from rng, where y is the treated units' centered pre-period mean path, so
    a refit depends only on the units it is given and on rng."""
    Yd_pre, Yd_post = Y_pre[donors], Y_post[donors]
    yt_pre, yt_post = Y_pre[treated].mean(0), Y_post[treated].mean()
    if zeta is None:
        sigma = np.diff(Yd_pre, axis=1).std(ddof=1)
        zeta = (len(treated) ** 0.25 * sigma, 1e-6 * sigma)
    lam = simplex_ls_few_columns(Yd_pre - Yd_pre.mean(0), Yd_post - Yd_post.mean(),
                                 len(donors) * zeta[1] ** 2)
    y = yt_pre - yt_pre.mean()
    r_start = rng.normal(0, y.std() or 1.0, T0)
    omega = simplex_ls_few_rows((Yd_pre - Yd_pre.mean(1, keepdims=True)).T, y, T0 * zeta[0] ** 2, r_start)
    tau_hat = (yt_post - omega @ Yd_post) - lam @ (yt_pre - omega @ Yd_pre)
    return dict(tau_hat=tau_hat, omega=omega, lam=lam, zeta=zeta)


# ------------------------------------------------------------------------------------------------
# Variance estimators

def sdid_jackknife(Y_pre, Y_post, treated, donors, fit):
    """Leave-one-unit-out jackknife with the weights held fixed (omega renormalized without a donor)."""
    d = Y_post - Y_pre @ fit["lam"]
    omega, d_donors, d_treated = fit["omega"], d[donors], d[treated]
    without_donor = d_treated.mean() - (omega @ d_donors - omega * d_donors) / (1 - omega)
    without_treated = (d_treated.sum() - d_treated) / (len(treated) - 1) - omega @ d_donors
    u = np.concatenate([without_donor, without_treated])
    return (len(u) - 1) / len(u) * ((u - u.mean()) ** 2).sum()


def sdid_bootstrap(Y_pre, Y_post, treated, donors, fit, rng, rng_start):
    """Resample units with replacement, skipping resamples without treated units or donors, and refit
    with zeta fixed. rng draws the resamples, rng_start the optimizer's starting values."""
    units = np.concatenate([donors, treated])
    is_treated = np.arange(len(units)) >= len(donors)
    estimates = []
    while len(estimates) < N_BOOT:
        idx = rng.integers(len(units), size=len(units))
        b_treated, b_donors = units[idx[is_treated[idx]]], units[idx[~is_treated[idx]]]
        if len(b_treated) == 0 or len(b_donors) == 0:
            continue
        refit = sdid(Y_pre, Y_post, b_treated, b_donors, rng_start, zeta=fit["zeta"])
        estimates.append(refit["tau_hat"])
    return np.var(estimates)


def neyman_jackknife(Y_pre, Y_post, B2, treated, donors, fit, granted, ungranted, s0, rng, rng_start):
    """V_MC = (n / s_eff) (1 / N_SETS) sum_b (tau_hat - f^(-S_b))^2 with
    s_eff = n (1/n_1 + 1/n_0) / (1/s_1 + 1/s_0) (Proposition 7). rng draws the sets S; rng_start draws
    the refits' starting values, independently of the data, so f^(-S) uses only T^(-S) and C^(-S)."""
    s_eff = n * (1 / n1 + 1 / n0) / (1 / s1 + 1 / s0)
    total = 0.0
    for _ in range(N_SETS):
        g = rng.choice(granted)                               # the s_1 = 1 granted unit of S
        S = np.r_[g, rng.choice(ungranted, s0, replace=False)]
        near_S = B2[:, S].sum(1) > 0
        f = sdid(Y_pre, Y_post, treated[treated != g], donors[~near_S[donors]], rng_start)
        total += (fit["tau_hat"] - f["tau_hat"]) ** 2
    return n / s_eff * total / N_SETS


# ------------------------------------------------------------------------------------------------
# Monte Carlo (each job runs in a worker process)

def var_job(job):
    """tau_hat for randomizations lo, ..., hi - 1 of the Var(tau_hat) run; starting values from
    sub-stream 0 of KEY_START."""
    gamma, lo, hi = job
    rng = np.random.default_rng([SEED, KEY_VAR, 0, lo])
    rng_start = np.random.default_rng([SEED, KEY_START, 0, lo])
    return [get_panel(gamma).tau_hat(draw_granted(rng), rng_start) for _ in range(lo, hi)]


def rep_job(job):
    """tau_hat and the four variance estimates for randomization `rep`. The NJ sets with s_0 = 2 continue
    the stream of the assignment; the other estimators have their own streams. Every SDID fit starts its
    optimizer from a random point drawn from stream KEY_START: sub-stream 1 for the fit, 2 and 3 for the
    NJ refits with s_0 = 2 and s_0 = 1, and 4 for the bootstrap refits."""
    gamma, rep = job
    panel = get_panel(gamma)
    Y_pre, B2 = panel.world["Y_pre"], panel.world["B2"]
    rng = np.random.default_rng([SEED, KEY_DRAW, 0, rep])
    granted = draw_granted(rng)
    ungranted = np.setdiff1d(np.arange(n), granted)
    Y_post, treated, donors = panel.sample(granted)
    start = lambda k: np.random.default_rng([SEED, KEY_START, k, rep])
    fit = sdid(Y_pre, Y_post, treated, donors, start(1))
    nj = lambda s0, rng, rng_start: neyman_jackknife(Y_pre, Y_post, B2, treated, donors, fit, granted,
                                                     ungranted, s0, rng, rng_start)
    return {"tau_hat": fit["tau_hat"],
            "nj_s0=2": nj(2, rng, start(2)),
            "nj_s0=1": nj(1, np.random.default_rng([SEED, KEY_NJ1, 0, rep]), start(3)),
            "jackknife": sdid_jackknife(Y_pre, Y_post, treated, donors, fit),
            "bootstrap": sdid_bootstrap(Y_pre, Y_post, treated, donors, fit,
                                        np.random.default_rng([SEED, KEY_BOOT, 0, rep]), start(4))}


if __name__ == "__main__":
    gammas = [float(g) for g in sys.argv[1:]] or GAMMAS
    results = {}
    if os.path.exists("results.json"):
        with open("results.json") as f:
            results = json.load(f)
    with Pool(WORKERS) as pool:
        for gamma in gammas:
            start = time.time()
            batches = [(gamma, lo, min(lo + 500, N_VAR)) for lo in range(0, N_VAR, 500)]
            var = np.concatenate(pool.map(var_job, batches)).var(ddof=1)
            reps = list(pool.imap(rep_job, [(gamma, rep) for rep in range(N_REPS)], chunksize=4))
            tau, tau_hat = get_panel(gamma).tau, np.array([r["tau_hat"] for r in reps])
            row = {"var_tau_hat": var}
            for k in METHODS:
                V = np.array([r[k] for r in reps])
                covered = np.abs(tau_hat - tau) <= z * np.sqrt(np.maximum(V, 0))
                row[k] = {"ratio": V.mean() / var, "coverage": covered.mean()}
            results[f"gamma={gamma:g}"] = row
            with open("results.json", "w") as f:
                json.dump(results, f, indent=1)
            print(f"gamma = {gamma:g}: sd(tau_hat) = {np.sqrt(var):.3f}, "
                  + ", ".join(f"{k} {row[k]['ratio']:.2f}/{row[k]['coverage']:.3f}" for k in METHODS)
                  + f" ({time.time() - start:.0f} s)", flush=True)
