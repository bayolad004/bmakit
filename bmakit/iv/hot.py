"""
Hot-chain (T = 1) machinery of León-González & Montolio (2015).

NumPy port of the GAUSS procedures

    calcsomeQu      sufficient statistics of a model          -> :func:`calc_some_qu`
    EfmainmeanRob2  conditional posterior of gamma | pi00     -> :func:`efmain`
    drawparameters  draw (gamma, Sigma, Pi_X) | pi00          -> :func:`draw_parameters`
    drawpi00        draw (gamma, pi00) | Sigma                -> :func:`draw_pi00`
    drawpi00cold    draw pi00 around its ML estimate          -> :func:`draw_pi00_cold`
    drawPix         draw Pi_X | gamma, pi00, Sigma            -> :func:`draw_pix`
    margionSigma    log marginal likelihood given Sigma       -> :func:`margion_sigma`
    BayesHotCold    ratio used for the hot <-> cold switch    -> :func:`bayes_hot_cold`

Matrix conventions follow the GAUSS code (``Y'Z`` stored as ``zy``; ``vec`` stacks
columns, ``reshape`` fills rows).  The inverted-Wishart draws use
``scipy.stats.invwishart`` (same distribution as the hand-written Bartlett
construction of ``EFdrawiwish``).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import invwishart

from .likelihood import Context, johan3
from .linalg import iwish_const, logdet, sel
from .model import Adapted, ModelState


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _inv(a):
    return np.linalg.inv(a)


def sqrt_psd(a: np.ndarray) -> np.ndarray:
    """GAUSS ``raiz``: V * sqrt(|lambda|) * V' of a symmetric matrix."""
    a = np.atleast_2d(a)
    w, v = np.linalg.eigh(0.5 * (a + a.T))
    return (v * np.sqrt(np.abs(w))) @ v.T


def rinvwish(df: float, scale, rng) -> np.ndarray:
    """One draw from IW(df, scale), always returned as a 2-D array."""
    scale = np.atleast_2d(np.asarray(scale, dtype=float))
    scale = 0.5 * (scale + scale.T)
    if scale.shape[0] == 1:
        return np.atleast_2d(invwishart.rvs(df=df, scale=float(scale[0, 0]), random_state=rng))
    return np.atleast_2d(invwishart.rvs(df=df, scale=scale, random_state=rng))


def rt_vector(df, P, Q, mu, rng) -> np.ndarray:
    """GAUSS ``EfdrawT``: draw sigma ~ IW(df, Q), then N(mu, sigma * inv(P))."""
    sig = float(rinvwish(df, Q, rng)[0, 0])
    L = np.linalg.cholesky(sig * _inv(P))
    return L @ rng.standard_normal(len(mu)) + mu


def vec(a: np.ndarray) -> np.ndarray:
    """Column-stacking (GAUSS ``vec``)."""
    return np.asarray(a).reshape(-1, order="F")


# ---------------------------------------------------------------------------
def calc_some_qu(st: ModelState, ad: Adapted, ctx: Context, g: float = None) -> Dict:
    """Sufficient statistics of a model (GAUSS ``calcsomeQu``)."""
    g = ctx.g if g is None else g
    K = ctx.K
    v1, v2, v3 = st.v1, ad.v2, ad.v3
    au1 = np.concatenate([v1, v2 * (1 - v3)]).astype(bool)
    au2 = (v2 * v3).astype(bool)
    au = np.concatenate([np.zeros(len(v1), dtype=bool), au2])
    zz, z2z2, zy, yy = ad.zz, ad.z2z2, ad.zy, ad.yy

    z1z1m = sel(zz, au1)
    z1ym = zy[:, au1]                      # (m, n_z1)
    z2z2m = sel(z2z2, au2)
    z1z2m = zz[np.ix_(au1, au)]
    z2ym = zy[:, au]                       # (m, n_z2)

    priorz2z2 = np.eye(z2z2m.shape[0])
    pseco = int((v2[:K] * v3[:K]).sum())
    priorz2z2[:pseco, :pseco] = z2z2m[:pseco, :pseco]
    priorz1z1 = np.eye(z1z1m.shape[0])
    psecu = int(v1.sum() + (v2[:K] * (1 - v3[:K])).sum())
    priorz1z1[:psecu, :psecu] = z1z1m[:psecu, :psecu]
    post = z1z1m + priorz1z1 / g
    ipost = _inv(post)

    Theta = (ipost @ z1z2m).T                                   # (n_z2, n_z1)
    Pzero = z2z2m + Theta @ post @ Theta.T - Theta @ z1z2m - z1z2m.T @ Theta.T
    TXy0 = (ipost @ z1ym.T).T                                   # (m, n_z1)
    YMxgY = yy + TXy0 @ post @ TXy0.T - TXy0 @ z1ym.T - z1ym @ TXy0.T
    TXy1, TXy2 = TXy0[0:1, :], TXy0[1:, :]
    Daniel = (z2ym[1:, :].T + Theta @ post @ TXy2.T - Theta @ z1ym[1:, :].T
              - z1z2m.T @ TXy2.T)                               # Z'Mx Y2  (n_z2, m-1)
    ZMxgY1 = (z2ym[0:1, :].T + Theta @ post @ TXy1.T - Theta @ z1ym[0:1, :].T
              - z1z2m.T @ TXy1.T)                               # (n_z2, 1)
    return {
        "Sxx": z1z1m, "Sxy": z1ym.T, "Sxz": z1z2m, "Szz": z2z2m, "Szy": z2ym.T,
        "Y2MxgY2": YMxgY[1:, 1:], "Y2MxgZ": Daniel.T, "ZMxgZ": Pzero,
        "Y2MxgY1": YMxgY[0:1, 1:].T, "ZMxgY1": ZMxgY1, "Y1MxgY1": float(YMxgY[0, 0]),
        "YMxgY": YMxgY,
        # internals reused elsewhere
        "post": post, "ipost": ipost, "Theta": Theta, "TXy1": TXy1, "TXy2": TXy2,
        "z1ym": z1ym, "z2ym": z2ym, "z1z2m": z1z2m, "priorz1z1": priorz1z1,
        "priorz2z2": priorz2z2, "Daniel": Daniel, "au1": au1, "m": ad.m,
        "n_z1": z1z1m.shape[0], "n_z2": z2z2m.shape[0],
    }


def efmain(Q: Dict, pi00: np.ndarray, ccv4: np.ndarray, ctx: Context) -> Dict:
    """Conditional posterior of gamma given pi00 (GAUSS ``EfmainmeanRob2``)."""
    g, ge, N = ctx.g, ctx.gexe, ctx.N
    m = Q["m"]
    post, Theta = Q["post"], Q["Theta"]
    TXy1, TXy2 = Q["TXy1"], Q["TXy2"]
    z1ym, z2ym, z1z2m = Q["z1ym"], Q["z2ym"], Q["z1z2m"]
    Pzero, Daniel, Maite = Q["ZMxgZ"], Q["Daniel"], Q["Y2MxgY2"]
    ayuda1 = Q["Y2MxgY1"].T                                      # (1, m-1)
    ayuda4 = Q["Y1MxgY1"]
    PPi = Pzero + Q["priorz2z2"] / g
    MPi = _inv(PPi) @ Daniel
    QPi = Maite - MPi.T @ PPi @ MPi + np.eye(Maite.shape[0]) / g

    primitiva = pi00 @ Pzero @ pi00.T
    Th_t = pi00 @ Theta
    ayuda2 = (pi00 @ z2ym[1:, :].T + Th_t @ post @ TXy2.T - Th_t @ z1ym[1:, :].T
              - pi00 @ z1z2m.T @ TXy2.T)
    Ftilde = -(primitiva - ayuda2)
    ayuda3 = (pi00 @ z2ym[0:1, :].T + Th_t @ post @ TXy1.T - Th_t @ z1ym[0:1, :].T
              - pi00 @ z1z2m.T @ TXy1.T)
    Ddelta = (ayuda1 - ayuda3.T).T
    S22 = Maite + primitiva - ayuda2 - ayuda2.T
    S22hat = S22 + np.eye(S22.shape[0]) / ge
    iS = _inv(S22hat)
    laQ = ayuda4 - float((Ddelta.T @ iS @ Ddelta)[0, 0])
    Phat = primitiva - Ftilde @ iS @ Ftilde.T + np.diag(np.asarray(ccv4, float)) / g
    laM = _inv(Phat) @ (ayuda3 - Ftilde @ iS @ Ddelta)
    laQ = laQ - float((laM.T @ Phat @ laM)[0, 0])
    S22tilde = S22 + pi00 @ Q["priorz2z2"] @ pi00.T / g
    S22tilde = S22tilde + np.eye(S22tilde.shape[0]) / g
    return {"MPi": MPi, "PPi": PPi, "QPi": QPi, "Pfree": N + m, "laM": laM.ravel(),
            "Phat": Phat, "laQ": laQ, "Gfree": N, "laS22": S22tilde, "laS22hat": S22hat,
            "comp1": (ayuda1 - ayuda3.T).ravel(), "comp2": -Ftilde}


def draw_pix(Q: Dict, pi00: np.ndarray, gam: np.ndarray, sigred: np.ndarray,
             ctx: Context, rng) -> np.ndarray:
    """Draw Pi_X | gamma, pi00, Sigma (GAUSS ``drawPix``)."""
    g = ctx.g
    Sxx, Sxy, Sxz = Q["Sxx"], Q["Sxy"], Q["Sxz"]
    # GAUSS: pseco = sum(v1 | v2*(1-v3)) = rows(Sxx), so the prior is Sxx itself
    var2 = _inv(Sxx + Sxx / g)
    m = Q["m"]
    Pz = np.vstack([gam[None, :], np.eye(m - 1)]) @ pi00           # (m, n_z2)
    mean2 = var2 @ (Sxy - Sxz @ Pz.T)
    z = rng.standard_normal(mean2.shape)
    return sqrt_psd(var2) @ z @ sqrt_psd(sigred) + mean2


def draw_parameters(Q: Dict, E: Dict, ccv4: np.ndarray, pi00: np.ndarray,
                    ctx: Context, rng, need_pix: bool = True):
    """
    Draw (gamma, structural Sigma, reduced-form Sigma, Pi_X) given pi00
    (GAUSS ``drawparameters``).  ``gamma`` has length m-1 (zeros where restricted).
    """
    m = Q["m"]
    ccv4 = np.asarray(ccv4, float)
    GM, GP, GQ, Gfree = E["laM"], E["Phat"], E["laQ"], E["Gfree"]
    s4 = ccv4.sum()
    if 0 < s4 < m - 1:
        seq = np.arange(m - 1)
        un, do = seq[ccv4 == 0], seq[ccv4 == 1]
        M11, M22, M12 = GP[np.ix_(un, un)], GP[np.ix_(do, do)], GP[np.ix_(un, do)]
        M112 = M11 - M12 @ _inv(M22) @ M12.T
        mu1, mu2 = GM[un], GM[do]
        s2 = GQ + float((-mu1) @ M112 @ (-mu1))
        conlaM = mu2 - _inv(M22) @ M12.T @ (-mu1)
        free2 = Gfree + len(un)
        gami = np.zeros(m - 1)
        gami[do] = rt_vector(free2, M22, np.array([[s2]]), conlaM, rng)
    elif s4 == m - 1:
        gami = rt_vector(Gfree, GP, np.array([[GQ]]), GM, rng)
    else:
        gami = np.zeros(m - 1)

    sigi22 = rinvwish(E["Pfree"], E["laS22"], rng)
    laS112 = GQ + float((gami - GM) @ GP @ (gami - GM))
    sigi112 = float(rinvwish(Gfree, laS112, rng)[0, 0])
    laS12 = E["comp1"] + gami @ E["comp2"]
    var1 = _inv(E["laS22hat"]) * sigi112
    mean1 = _inv(E["laS22hat"]) @ laS12
    sigi12 = sqrt_psd(var1) @ rng.standard_normal(m - 1) + mean1

    sigi = np.eye(m)
    sigi[1:, 1:] = sigi22
    sigi[0, 1:] = sigi22 @ sigi12
    sigi[1:, 0] = sigi[0, 1:]
    sigi[0, 0] = sigi112 + sigi[0, 1:] @ _inv(sigi22) @ sigi[1:, 0]

    pix = draw_pix(Q, pi00, gami, sigi, ctx, rng) if need_pix else None
    B = np.eye(m)
    B[0, 1:] = gami
    iB = _inv(B)
    sigstru = iB @ sigi @ iB.T
    return gami, sigstru, sigi, pix


def _gamma_pi_system(Q: Dict, ccv4: np.ndarray, sigi: np.ndarray, ctx: Context,
                     ge_terms: bool = None):
    """
    Quantities shared by ``drawpi00`` and ``margionSigma``: (itildeD + laT, laU).
    ``ge_terms``: include the g_e part of the gamma prior (returns_Steel); the Rodney
    program and the GAUSS diagnostics omit it.  Default: ``ctx.steel``.
    """
    g, ge = ctx.g, ctx.gexe
    ge_terms = ctx.steel if ge_terms is None else ge_terms
    m = Q["m"]
    Y2MxgY2, Y2MxgZ, ZMxgZ = Q["Y2MxgY2"], Q["Y2MxgZ"], Q["ZMxgZ"]
    Y2MxgY1, ZMxgY1 = Q["Y2MxgY1"], Q["ZMxgY1"]
    pz22 = Q["priorz2z2"]
    sig22 = sigi[1:, 1:]
    s112 = float(sigi[0, 0] - sigi[0, 1:] @ _inv(sig22) @ sigi[1:, 0])
    isig = _inv(sigi)
    a11, a12, a21, a22 = isig[0, 0], isig[0:1, 1:], isig[1:, 0:1], isig[1:, 1:]
    aux1 = np.kron(_inv(sig22), pz22) / g
    ccv4 = np.asarray(ccv4, float)
    k = int(ccv4.sum())
    if k > 0:
        term = np.flatnonzero(ccv4 == 1)
        laT = np.block([
            [a11 * Y2MxgY2[np.ix_(term, term)], np.kron(a12, Y2MxgZ[term, :])],
            [np.kron(a21, Y2MxgZ[term, :].T), np.kron(a22, ZMxgZ)]])
        laU = np.concatenate([
            vec(Y2MxgY2[term, :] @ a21) + vec(Y2MxgY1[term, :] * a11),
            vec(ZMxgY1 @ a12) + vec(Y2MxgZ.T @ a22)])
        itD = np.zeros((k + aux1.shape[0],) * 2)
        itD[:k, :k] = np.eye(k) * (1 / s112) * (1 / g + (1 / ge if ge_terms else 0.0))
        itD[k:, k:] = aux1
        if ge_terms:
            s21t = _inv(sig22) @ sigi[1:, 0]
            laU[:k] += -(1 / s112) * (1 / ge) * s21t[term]
    else:
        term = np.array([], dtype=int)
        laT = np.kron(a22, ZMxgZ)
        laU = vec(ZMxgY1 @ a12) + vec(Y2MxgZ.T @ a22)
        itD = aux1
    return itD + laT, laU, term, s112, sig22, isig


def draw_pi00(Q: Dict, ccv4: np.ndarray, sigi: np.ndarray, ctx: Context, rng,
              pi_star: np.ndarray = None, ge_terms: bool = None):
    """
    Draw (gamma, pi00) | Sigma (GAUSS ``drawpi00``).  Returns (gamma, pi00); with
    ``pi_star`` also returns the log density, at pi_star, of the Gaussian conditional of
    pi00 (the Rao-Blackwell term used by Chib's method in ``Converg_Hot``).
    """
    m = Q["m"]
    ivar, laU, term, _, _, _ = _gamma_pi_system(Q, ccv4, sigi, ctx, ge_terms)
    var = _inv(ivar)
    var = 0.5 * (var + var.T)
    mean = var @ laU
    draw = np.linalg.cholesky(var) @ rng.standard_normal(len(mean)) + mean
    gam = np.zeros(m - 1)
    k = len(term)
    if k:
        gam[term] = draw[:k]
        draw = draw[k:]
    pi00 = draw.reshape(m - 1, Q["n_z2"])                # row-major reshape (GAUSS)
    if pi_star is None:
        return gam, pi00
    theta = pi_star.reshape(-1)                          # vec(pi*'), row-major
    mu, V = mean[k:], var[k:, k:]
    dev = mu - theta
    ordinate = (-0.5 * logdet(V) - 0.5 * float(dev @ _inv(V) @ dev)
                - len(theta) / 2 * np.log(2 * np.pi))
    return gam, pi00, float(ordinate)


def margion_sigma(st: ModelState, ad: Adapted, Q: Dict, ccv4: np.ndarray,
                  sigi: np.ndarray, ctx: Context) -> float:  # uses ctx.steel
    """Log marginal likelihood of a model given Sigma (GAUSS ``margionSigma``)."""
    g = ctx.g
    m = Q["m"]
    K = ctx.K
    v1, v2, v3 = st.v1, ad.v2, ad.v3
    ivar, laU, term, s112, sig22, isig = _gamma_pi_system(Q, ccv4, sigi, ctx)
    var = _inv(ivar)
    var = 0.5 * (var + var.T)
    mean = var @ laU
    kk1 = v1.sum() + (v2 * (1 - v3)).sum()
    kk2 = (v2 * v3).sum()
    k = len(term)
    marg = (-kk1 * m / 2 * np.log(g) + m / 2 * logdet(Q["priorz1z1"]) - m / 2 * logdet(Q["post"]))
    marg = marg - 0.5 * float(np.trace(isig @ Q["YMxgY"])) + 0.5 * float(mean @ ivar @ mean) \
        + 0.5 * logdet(var)
    marg = (marg - k / 2 * np.log(s112) - kk2 / 2 * logdet(sig22)
            + (m - 1) / 2 * logdet(Q["priorz2z2"]))
    marg = marg - k / 2 * np.log(g) - kk2 * (m - 1) / 2 * np.log(g)
    return float(marg)


def draw_pi00_cold(st: ModelState, ad: Adapted, Q: Dict, ctx: Context, rng) -> np.ndarray:
    """Draw pi00 around its ML estimate (GAUSS ``drawpi00cold``): matrix-t."""
    m = ad.m
    n_inst = int((ad.v2 * ad.v3).sum())
    n_here = ctx.N + m + 1 + n_inst + m
    la, redusig, _ = johan3(st.v1, ad.v2, ad.v3, ad, ctx, m, n_here)
    pi_star = la[-n_inst:, 1:m].T                                   # (m-1, n_z2)
    PPi = Q["ZMxgZ"] + Q["priorz2z2"] / ctx.g
    laQ = redusig[1:, 1:] * ctx.N
    sigi = rinvwish(ctx.N, laQ, rng)
    Lp = np.linalg.cholesky(_inv(PPi))
    Rs = np.linalg.cholesky(sigi).T                                 # upper, Rs'Rs = sigi
    z = rng.standard_normal((Q["n_z2"], m - 1))
    return (Lp @ z @ Rs + pi_star.T).T


def bayes_hot_cold(st: ModelState, ad: Adapted, Q: Dict, ccv4: np.ndarray,
                   pi_eval: np.ndarray, ctx: Context):
    """
    The two terms of the hot <-> cold acceptance ratio (GAUSS ``BayesHotCold``),
    reproduced exactly as written -- including that the gamma-block part of
    ``dif2`` is overwritten by the S22 part.
    """
    g, ge, N = ctx.g, ctx.gexe, ctx.N
    m = ad.m
    n_inst = int((ad.v2 * ad.v3).sum())
    n_here = N + m + 1 + n_inst + m
    la, redusig, _ = johan3(st.v1, ad.v2, ad.v3, ad, ctx, m, n_here)
    pi_hat = la[-n_inst:, 1:m].T
    laQdelML = redusig[1:, 1:] * N

    Pzero, Daniel, Maite = Q["ZMxgZ"], Q["Daniel"], Q["Y2MxgY2"]
    PPi = Pzero + Q["priorz2z2"] / g
    kk2 = (ad.v2 * ad.v3).sum()
    pz22 = Q["priorz2z2"]

    def s22_parts(pi):
        primitiva = pi @ Pzero @ pi.T
        ay2 = pi @ Daniel
        S22 = Maite + primitiva - ay2 - ay2.T
        S22hat = S22 + np.eye(S22.shape[0]) / ge
        S22tilde = S22 + pi @ pz22 @ pi.T / g
        if ctx.steel:
            S22tilde = S22tilde + np.eye(S22.shape[0]) / g   # prior Sigma22 ~ (1/g) I (Steel only)
        return S22hat, S22tilde

    S22hat, S22tilde = s22_parts(pi_hat)
    dS22hat, dS22tilde = s22_parts(pi_eval)
    dif2 = -iwish_const(dS22tilde, N + kk2) - 0.5 * logdet(dS22hat)
    dif2 = -iwish_const(S22tilde, N + kk2) - 0.5 * logdet(S22hat) - dif2
    freepi = N                                                       # (N+kk2)-(kk2)
    dif1 = -(freepi + kk2) / 2 * logdet(laQdelML)
    delta = pi_eval - pi_hat
    dif1 = -(freepi + kk2) / 2 * logdet(laQdelML + delta @ PPi @ delta.T) - dif1
    return float(dif1), float(dif2)
