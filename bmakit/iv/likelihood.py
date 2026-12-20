"""
Marginal likelihood of the *cold* model (León-González & Montolio 2015 /
Koop, León-González & Strachan 2012).

Faithful NumPy translation of the GAUSS procedures ``Johan3`` (ML estimate of
the reduced-rank system), ``BayesCalcu`` (analytic marginal likelihood given
that estimate), ``Todasexo`` (all variables exogenous), ``BayesFull`` (the
block of variables declared exogenous) and ``evaluate``.

Notation follows the GAUSS code:  zy is Y'Z, yy is Y'Y,  ``g`` is g_Dreze,
``gexe`` is g_e and ``grodney`` the prior scale for the exogenous block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.linalg import sqrtm

from .linalg import iwish_const, logdet, matrixt_const, sel
from .model import Adapted, ModelState, adapt_data


@dataclass
class Context:
    """Everything the likelihood needs that does not depend on the model."""
    mom: dict            # DAIzz, DAIz2z2, DAIzy, DAIyy, N
    k1: int
    K: int               # DAIk2: number of potential instruments
    m: int               # DAIm
    g: float             # g_Dreze
    gexe: float
    grodney: float
    steel: bool = True   # True: returns_Steel conditionals (g_e terms); False: returns3_5_Rodney_new

    @property
    def N(self) -> int:
        return self.mom["N"]


def _inv(a):
    return np.linalg.inv(a)


def _s(x) -> float:
    """1x1 array -> float."""
    return float(np.asarray(x).reshape(-1)[0])


# ---------------------------------------------------------------------------
def johan3(v1, v2, v3, ad: Adapted, ctx: Context, m: int, n_here: float):
    """
    ML estimate of the reduced-rank model (rank m-1, no gamma restrictions).
    Returns ``la`` ((n_z1+n_z2) x m: [full-rank block; -Pi']), ``redusig`` and
    ``shadow`` (the z1 block).
    """
    K, g = ctx.K, ctx.g
    zz, z2z2, zy, yy = ad.zz, ad.z2z2, ad.zy, ad.yy

    au1 = np.concatenate([v1, v2 * (1 - v3)]).astype(bool)
    au2 = (v2 * v3).astype(bool)
    au = np.concatenate([np.zeros(len(v1), dtype=bool), au2])

    z1z1m = sel(zz, au1)
    z1ym = zy[:, au1].T                       # (n_z1, m)
    z2z2m = sel(z2z2, au2)
    z1z2m = zz[np.ix_(au1, au)]               # (n_z1, n_z2)
    z2ym = zy[:, au].T                        # (n_z2, m)

    priorz2z2 = np.eye(z2z2m.shape[0])
    pseco = int((v2[:K] * v3[:K]).sum())
    priorz2z2[:pseco, :pseco] = z2z2m[:pseco, :pseco]
    priorz1z1 = np.eye(z1z1m.shape[0])
    psecu = int(v1.sum() + (v2[:K] * (1 - v3[:K])).sum())
    priorz1z1[:psecu, :psecu] = z1z1m[:psecu, :psecu]
    postz1z1m = z1z1m + priorz1z1 / g

    ipost = _inv(postz1z1m)
    beta0t = ipost @ z1ym
    betakt = ipost @ z1z2m

    S00 = (yy + beta0t.T @ postz1z1m @ beta0t - beta0t.T @ z1ym - z1ym.T @ beta0t) / n_here
    Skk = (z2z2m + betakt.T @ postz1z1m @ betakt - betakt.T @ z1z2m
           - z1z2m.T @ betakt + priorz2z2 / g) / n_here
    S0k = (z2ym.T + beta0t.T @ postz1z1m @ betakt - beta0t.T @ z1z2m
           - z1ym.T @ betakt) / n_here
    Sk0 = S0k.T

    Skk = 0.5 * (Skk + Skk.T)
    ayu1 = _inv(np.real(sqrtm(Skk)))
    A = ayu1 @ Sk0 @ _inv(S00) @ S0k @ ayu1
    va, ve = np.linalg.eigh(0.5 * (A + A.T))
    ve = ayu1 @ ve
    ve = ve[:, -(m - 1):]                     # eigenvectors of the m-1 largest roots

    sigmaest = S00 - S0k @ ve @ ve.T @ Sk0
    alpha = -S0k @ ve
    the = alpha @ ve.T                        # reduced-rank matrix (m x n_z2)
    shadow = _inv(z1z1m) @ (z1ym + z1z2m @ the.T)
    la = np.vstack([shadow, -the.T])
    return la, sigmaest, shadow


# ---------------------------------------------------------------------------
def bayes_calcu(v1, v2, v3, v4, pi0, Q_ml, m, ad: Adapted, ctx: Context,
                return_parts: bool = False, post_pi: float = None):
    """
    Analytic approximation to the marginal likelihood of the cold model given
    the ML estimate ``pi0`` ((m-1) x n_z2) of the instrument-strength matrix.
    ``v4`` are the gamma restrictions of the endogenous regressors that remain
    endogenous (length m-1).
    """
    K, g, gexe, N = ctx.K, ctx.g, ctx.gexe, ctx.N
    zz, z2z2, zy, yy = ad.zz, ad.z2z2, ad.zy, ad.yy
    ccv4 = np.asarray(v4, dtype=float)
    dfS22 = m

    au1 = np.concatenate([v1, v2 * (1 - v3)]).astype(bool)
    au2 = (v2 * v3).astype(bool)
    au = np.concatenate([np.zeros(len(v1), dtype=bool), au2])

    z1z1m = sel(zz, au1)
    z1ym = zy[:, au1]                         # (m, n_z1)  Y'Z1
    z2z2m = sel(z2z2, au2)
    z1z2m = zz[np.ix_(au1, au)]
    z2ym = zy[:, au]                          # (m, n_z2)  Y'Z2

    priorz2z2 = np.eye(z2z2m.shape[0])
    pseco = int((v2[:K] * v3[:K]).sum())
    priorz2z2[:pseco, :pseco] = z2z2m[:pseco, :pseco]
    priorz1z1 = np.eye(z1z1m.shape[0])
    psecu = int(v1.sum() + (v2[:K] * (1 - v3[:K])).sum())
    priorz1z1[:psecu, :psecu] = z1z1m[:psecu, :psecu]
    postz1z1m = z1z1m + priorz1z1 / g

    ipost = _inv(postz1z1m)
    Theta = (ipost @ z1z2m).T                                  # (n_z2, n_z1)
    priorf = (1 / g) / (1 / g + 1)
    Pzero = z2z2m + Theta @ postz1z1m @ Theta.T - Theta @ z1z2m - z1z2m.T @ Theta.T
    TXy = ipost @ z1ym.T                                       # (n_z1, m)
    TXy2 = TXy[:, 1:].T                                        # (m-1, n_z1)
    TXy1 = TXy[:, 0:1].T                                       # (1, n_z1)
    PPi = Pzero + priorz2z2 / g
    y1z = z1ym[0:1, :]                                         # (1, n_z1)
    y2z = z1ym[1:, :]                                          # (m-1, n_z1)
    Daniel = (z2ym[1:, :].T + Theta @ postz1z1m @ TXy2.T - Theta @ y2z.T
              - z1z2m.T @ TXy2.T)                              # (n_z2, m-1)
    Maite = (yy[1:, 1:] + TXy2 @ postz1z1m @ TXy2.T - TXy2 @ y2z.T - y2z @ TXy2.T)

    primitiva = pi0 @ Pzero @ pi0.T
    ayuda1 = (yy[0:1, 1:] + TXy1 @ postz1z1m @ TXy2.T - TXy1 @ y2z.T - y1z @ TXy2.T)
    Theta_t = pi0 @ Theta
    ayuda2 = pi0 @ Daniel
    Ftilde = -(primitiva - ayuda2)
    ayuda3 = (pi0 @ z2ym[0:1, :].T + Theta_t @ postz1z1m @ TXy1.T
              - Theta_t @ y1z.T - pi0 @ z1z2m.T @ TXy1.T)      # (m-1, 1)
    Ddelta = (ayuda1 - ayuda3.T).T
    ayuda4 = _s(yy[0, 0] + TXy1 @ postz1z1m @ TXy1.T - TXy1 @ y1z.T - y1z @ TXy1.T)

    S22 = Maite + primitiva - ayuda2 - ayuda2.T
    S22hat = S22 + np.eye(m - 1) / gexe
    iS22hat = _inv(S22hat)
    laQ = ayuda4 - _s(Ddelta.T @ iS22hat @ Ddelta)
    Phat = primitiva - Ftilde @ iS22hat @ Ftilde.T + np.diag(ccv4) / g
    laM = _inv(Phat) @ (ayuda3 - Ftilde @ iS22hat @ Ddelta)    # (m-1, 1)
    laQ = laQ - _s(laM.T @ Phat @ laM)
    s22tilde = S22 + pi0 @ priorz2z2 @ pi0.T / g

    kk1 = v1.sum() + (v2 * (1 - v3)).sum()
    kk2 = (v2 * v3).sum()
    freegam = N
    freepi = N
    sum4 = ccv4.sum()
    mm1 = m - 1
    parts: Dict = {}

    if 0 < sum4 < mm1:
        seq = np.arange(mm1)
        un = seq[ccv4 == 0]
        do = seq[ccv4 == 1]
        M11 = Phat[np.ix_(un, un)]
        M22 = Phat[np.ix_(do, do)]
        M12 = Phat[np.ix_(un, do)]
        M112 = M11 - M12 @ _inv(M22) @ M12.T
        mu1 = laM[un]
        mu2 = laM[do]
        s2 = _s(laQ + (-mu1).T @ M112 @ (-mu1))
        conlaM = mu2 - _inv(M22) @ M12.T @ (-mu1)
        free2 = freegam + len(un)
        postgama = (-(free2 + len(do)) / 2 * np.log(s2)
                    + matrixt_const(M22, np.array([[s2]]), free2))
        gamahat = np.zeros((mm1, 1))
        gamahat[do] = conlaM
        s112tilde = _s((gamahat - laM).T @ Phat @ (gamahat - laM) + laQ)
        parts.update(kind="partial", loc=conlaM.ravel(), scale=s2 / free2 * _inv(M22),
                     df=free2, free_idx=do)
    elif sum4 == mm1:
        s112tilde = _s(laQ)
        postgama = (-(freegam + mm1) / 2 * np.log(s112tilde)
                    + matrixt_const(Phat, np.array([[_s(laQ)]]), freegam))
        parts.update(kind="full", loc=laM.ravel(), scale=laQ / freegam * _inv(Phat),
                     df=freegam, free_idx=np.arange(mm1))
    else:
        postgama = 0.0
        s112tilde = _s(laM.T @ Phat @ laM + laQ)
        parts.update(kind="none")

    enie = kk2 * mm1 + sum4
    if kk1 > psecu:
        like = (-m / 2 * logdet(postz1z1m) + m / 2 * logdet(priorz1z1 / g))
    else:
        like = (kk1 * m) / 2 * np.log(priorf)
    like = like - enie / 2 * np.log(2 * np.pi) - iwish_const(s22tilde, N + kk2 + dfS22)
    like = like - iwish_const(np.array([[s112tilde]]), N + sum4)
    like = like - 0.5 * logdet(S22hat)
    like = like - (kk2 * mm1) / 2 * np.log(g) - sum4 / 2 * np.log(g) - mm1 / 2 * np.log(gexe)
    like = like + mm1 / 2 * logdet(priorz2z2)
    like = like + iwish_const(np.eye(s22tilde.shape[0]) / g, dfS22)
    if post_pi is None:
        postpi = (-(freepi + kk2) / 2 * logdet(Q_ml)
                  + matrixt_const(PPi, Q_ml, freepi))        # analytic approximation (cold)
    else:
        postpi = post_pi                                      # Gibbs / Chib estimate (hot)
    marg = float(like - postgama - postpi)
    if return_parts:
        parts["laM"] = laM.ravel()
        parts.update(ipost=ipost, z1ym=z1ym, yy=yy, au1=au1)
        return marg, parts
    return marg


# ---------------------------------------------------------------------------
def todas_exo(v1, v2, v3, ad: Adapted, ctx: Context, return_parts: bool = False):
    """Marginal likelihood of the first equation when every y2 is exogenous."""
    g, N = ctx.g, ctx.N
    superv = np.concatenate([v1, v2 * (1 - v3)]).astype(bool)
    zz = sel(ad.zz, superv)
    zy = ad.zy[:, superv]                                      # (1, k)
    yy = ad.yy
    bols = _inv((1 + 1 / g) * zz) @ zy.T
    resis = yy - bols.T @ zz @ ((1 + 1 / g) * bols)
    superk = int(superv.sum())
    freeus = N + superk
    marg = (yy.shape[0] / 2 * logdet(zz) - superk / 2 * np.log(g)
            - superk / 2 * np.log(2 * np.pi) - iwish_const(np.eye(yy.shape[0]), freeus)
            - matrixt_const(zz * (1 + 1 / g), resis, freeus))
    if return_parts:
        return float(marg), {"bols": bols.ravel(), "resis": float(resis[0, 0]),
                             "P": (1 + 1 / g) * zz, "df": freeus, "superv": superv}
    return float(marg)


def bayes_full(v1, v2, losunos, ctx: Context) -> float:
    """Marginal likelihood contribution of the block declared exogenous."""
    g, N = ctx.g, ctx.N
    mom = ctx.mom
    e1 = np.asarray(losunos, dtype=int) + 1
    yyexo = mom["yy"][np.ix_(e1, e1)]
    superv = np.concatenate([v1, v2[:ctx.K]]).astype(bool)
    zzexo = sel(mom["zz"], superv)
    zyexo = mom["zy"][e1][:, superv]
    dfhere = yyexo.shape[0] + 1
    bols = _inv((1 + 1 / g) * zzexo) @ zyexo.T
    resis = (yyexo - bols.T @ zzexo @ ((1 + 1 / g) * bols) + np.eye(yyexo.shape[0]) / g)
    superk = int(superv.sum())
    freeus = N + superk + dfhere
    otsu = yyexo.shape[0]
    marg = (otsu / 2 * logdet(zzexo) - superk * otsu / 2 * np.log(g)
            - superk * otsu / 2 * np.log(2 * np.pi)
            + iwish_const(np.eye(otsu) / ctx.grodney, dfhere)
            - iwish_const(np.eye(otsu), freeus)
            - matrixt_const(zzexo * (1 + 1 / g), resis, freeus - superk))
    return float(marg)


# ---------------------------------------------------------------------------
def evaluate(st: ModelState, ctx: Context, parts: bool = False):
    """Log marginal likelihood of a model (GAUSS ``evaluate``)."""
    ad = adapt_data(ctx.mom, ctx.k1, ctx.K, ctx.m, st)
    v1, v2, v3 = st.v1, ad.v2, ad.v3
    n_exo = int((1 - st.exogi).sum())
    info: Dict = {"adapted": ad}
    if st.exogi.sum() == 0:
        if parts:
            marg, p = todas_exo(v1, v2, v3, ad, ctx, return_parts=True)
            info.update(p, kind_exo="all")
        else:
            marg = todas_exo(v1, v2, v3, ad, ctx)
    else:
        m = ad.m
        n_inst = int((v2 * v3).sum())
        n_here = ctx.N + m + 1 + n_inst + m
        la, redusig, shadow = johan3(v1, v2, v3, ad, ctx, m, n_here)
        pi0 = la[-n_inst:, 1:m].T
        Q_ml = redusig[1:, 1:] * ctx.N
        res = bayes_calcu(v1, v2, v3, st.v4[ad.losdos], pi0, Q_ml, m, ad, ctx,
                          return_parts=parts)
        if parts:
            marg, p = res
            info.update(p, shadow=shadow, kind_exo="some")
        else:
            marg = res
    if n_exo > 0:
        marg += bayes_full(v1, st.v2, ad.losunos, ctx)
    marg = float(marg)
    return (marg, info) if parts else marg
