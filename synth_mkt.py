"""Deterministic synthetic market for the Market Tools tests (no network)."""
import numpy as np
import pandas as pd

import mkt_engine as E

IST = "Asia/Kolkata"


def _ohlc(close, seed, vol_base=1e6, vol=None):
    rng = np.random.default_rng(seed)
    n = len(close)
    o = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002, n))
    hi = np.maximum(o, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(o, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    v = vol if vol is not None else vol_base * (1 + 0.3 * rng.standard_normal(n)).clip(0.3)
    return o, hi, lo, close, v


def daily_index(n=520):
    return pd.bdate_range(end=pd.Timestamp("2026-12-24"), periods=n, tz=IST)


def vcp_path(n=520):
    """Uptrend to a base high, then pullbacks that shrink: -20% -> -11% -> -4.5%, ending ~1.5% under the last swing high."""
    rng = np.random.default_rng(5)
    up = 100 * np.exp(np.cumsum(rng.normal(0.0016, 0.008, n - 110)))
    p0 = up[-1]
    t1, p1 = 0.80 * p0, 0.93 * p0
    t2, p2 = p1 * 0.89, 0.97 * p0
    t3 = p2 * 0.955
    pts = np.array([p0, t1, p1, t2, p2, t3, p2 * 0.985])
    tail = np.interp(np.arange(110), np.linspace(0, 109, len(pts)), pts) * (1 + rng.normal(0, 0.0015, 110))
    return np.r_[up, tail]


def stock(seed, n=520, drift=0.0004, vol=0.015, kind=None):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    volu = None
    if kind == "vcp":
        close = vcp_path(n)
        volu = 1e6 * (1 + 0.2 * rng.standard_normal(n)).clip(0.3)
        volu[-15:] *= 0.5
    o, h, l, c, v = _ohlc(close, seed, vol=volu)
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=daily_index(n))


def universe(n=70, seed=0):
    syms = E.FNO_FALLBACK[:n]
    out = {s: stock(seed + i * 7 + 1, drift=0.0006 if i % 5 == 0 else (-0.0004 if i % 5 == 1 else 0.0002)) for i, s in enumerate(syms)}
    out[syms[3]] = stock(999, kind="vcp")
    return out


def bench(n=520, seed=77):
    d = stock(seed, n=n, drift=0.0003, vol=0.008)
    return d


def intraday(seed, days=5, bars=25, base=500.0, trend=0.0):
    """15-minute bars, 09:15 onward, for `days` sessions ending 24 Dec 2026."""
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range(end=pd.Timestamp("2026-12-24"), periods=days)
    idx, px = [], []
    p = base
    for d in sessions:
        ts = pd.date_range(d + pd.Timedelta(hours=9, minutes=15), periods=bars, freq="15min", tz=IST)
        for t in ts:
            p *= 1 + rng.normal(trend, 0.0015)
            idx.append(t); px.append(p)
    c = np.array(px)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0007, len(c))))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0007, len(c))))
    v = 1e5 * (1 + 0.4 * rng.standard_normal(len(c))).clip(0.2)
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=pd.DatetimeIndex(idx))
