"""
mkt_engine.py - analytics behind the "🧰 Market Tools" page.  Pure numpy / pandas (no Streamlit, no network) so everything is unit-tested.

Tools: Money Flow · Follow the Money · Market Strength · Breakout Circle · Stock Verdict · Stock Radar · Levels · Risk Ladder · VCP ·
       Order Blocks · Confluence List (+ Screen Lab: a walk-through of how often the confluence screens worked in the past).

Honesty notes that apply to the whole module
  * Money-flow numbers are ESTIMATES from price x volume (the exchange does not publish who bought).  Each bar's turnover is split into buy /
    sell by a bulk-volume-classification rule (where the bar closed versus its usual move), never by guessing a news story.
  * Every screen is price / volume based so it can be tested on history.  There is no fundamentals feed, so the "growth" screen of other
    screeners is replaced by "beating the market over 3 months".
  * Screen Lab uses today's stocks (survivorship bias) and a short history; it measures, it does not promise.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# ----------------------------------------------------------------------------------------------------------------------------------
# Universe: F&O stocks by sector.  If the daily NSE job has stored the lot-size list, the app uses that for membership and this table only
# supplies the sector.  A symbol Yahoo cannot serve is simply skipped.
# ----------------------------------------------------------------------------------------------------------------------------------
FNO_SECTORS = {
    "Banks": "HDFCBANK ICICIBANK SBIN KOTAKBANK AXISBANK INDUSINDBK BANKBARODA PNB CANBK FEDERALBNK IDFCFIRSTB BANDHANBNK AUBANK RBLBANK UNIONBANK YESBANK",
    "Financials": "BAJFINANCE BAJAJFINSV CHOLAFIN SHRIRAMFIN MUTHOOTFIN SBICARD LICHSGFIN RECLTD PFC HDFCLIFE SBILIFE ICICIPRULI ICICIGI LICI JIOFIN "
                  "MANAPPURAM CDSL BSE ANGELONE HDFCAMC LTF PNBHOUSING POLICYBZR",
    "IT": "TCS INFY HCLTECH WIPRO TECHM LTIM PERSISTENT COFORGE MPHASIS OFSS KPITTECH TATAELXSI",
    "Healthcare": "SUNPHARMA DRREDDY CIPLA DIVISLAB LUPIN AUROPHARMA TORNTPHARM ZYDUSLIFE ALKEM APOLLOHOSP MAXHEALTH BIOCON GLENMARK LAURUSLABS MANKIND FORTIS",
    "Auto": "MARUTI M&M EICHERMOT BAJAJ-AUTO HEROMOTOCO TVSMOTOR ASHOKLEY TATAMOTORS BOSCHLTD BHARATFORG MOTHERSON BALKRISIND MRF APOLLOTYRE SONACOMS "
            "UNOMINDA EXIDEIND",
    "Consumer": "TITAN TRENT ASIANPAINT PAGEIND HAVELLS VOLTAS DIXON INDHOTEL JUBLFOOD ETERNAL SWIGGY NYKAA PAYTM KALYANKJIL NAUKRI IRCTC PVRINOX CROMPTON "
                "BLUESTARCO",
    "FMCG": "HINDUNILVR ITC NESTLEIND BRITANNIA DABUR TATACONSUM GODREJCP MARICO COLPAL UNITDSPR VBL",
    "Energy": "RELIANCE ONGC BPCL IOC HINDPETRO GAIL OIL PETRONET IGL COALINDIA NTPC POWERGRID TATAPOWER NHPC ADANIPOWER JSWENERGY ADANIGREEN ADANIENSOL "
              "SUZLON INOXWIND TORNTPOWER",
    "Metals": "TATASTEEL JSWSTEEL HINDALCO VEDL JINDALSTEL SAIL NMDC NATIONALUM HINDZINC APLAPOLLO JSL",
    "Telecom": "BHARTIARTL IDEA INDUSTOWER TATACOMM",
    "Infra & Capital Goods": "LT SIEMENS ABB BHEL HAL BEL CUMMINSIND POLYCAB CGPOWER BDL MAZDOCK RVNL IRFC KEI SUPREMEIND ASTRAL HFCL ADANIENT ADANIPORTS "
                             "GMRAIRPORT KAYNES",
    "Cement": "ULTRACEMCO GRASIM AMBUJACEM SHREECEM DALBHARAT JKCEMENT",
    "Realty": "DLF GODREJPROP OBEROIRLTY PRESTIGE LODHA PHOENIXLTD",
    "Chemicals": "PIDILITIND SRF UPL PIIND DEEPAKNTR NAVINFLUOR TATACHEM COROMANDEL",
    "Services": "INDIGO CONCOR DELHIVERY",
}
SECTOR_OF = {s: sec for sec, lst in FNO_SECTORS.items() for s in lst.split()}
FNO_FALLBACK = list(SECTOR_OF)


# ----------------------------------------------------------------------------------------------------------------------------------
# Data shaping
# ----------------------------------------------------------------------------------------------------------------------------------
def clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d[[c for c in OHLCV if c in d.columns]].copy()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d.dropna(subset=["Close"])


def day_index(d: pd.DataFrame) -> pd.DataFrame:
    """Daily bars on a tz-naive, midnight index so stocks and the benchmark line up."""
    out = d.copy()
    idx = pd.DatetimeIndex(out.index)
    out.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return out[~out.index.duplicated(keep="last")]


def panels(data: dict, min_rows: int = 60) -> dict:
    """{symbol: daily OHLCV} -> {field: DataFrame(dates x symbols)}."""
    fr = {k: {} for k in OHLCV}
    for s, d in data.items():
        if d is None or len(d) < min_rows:
            continue
        x = day_index(clean(d))
        for k in OHLCV:
            fr[k][s] = x[k]
    return {k: pd.DataFrame(v).sort_index() for k, v in fr.items()}


def align_bench(bench: pd.Series | None, index: pd.Index) -> pd.Series:
    if bench is None or len(bench) == 0:
        return pd.Series(np.nan, index=index)
    b = bench.copy()
    idx = pd.DatetimeIndex(b.index)
    b.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    b = b[~b.index.duplicated(keep="last")].sort_index()
    return b.reindex(index.union(b.index)).ffill().reindex(index)


# ----------------------------------------------------------------------------------------------------------------------------------
# Indicators (work on a Series or on a whole panel)
# ----------------------------------------------------------------------------------------------------------------------------------
def rsi(c, n: int = 14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.where(dn > 0))


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = d["Close"].shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def macd_hist(c):
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return m - m.ewm(span=9, adjust=False).mean()


def _cdf(x):
    """Standard normal CDF (tanh approximation, error < 1e-3) that works on arrays and DataFrames."""
    return 0.5 * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


# ----------------------------------------------------------------------------------------------------------------------------------
# Trend template, relative-strength rating, sector strength
# ----------------------------------------------------------------------------------------------------------------------------------
TREND_NAMES = ["Close above 150-day", "Close above 200-day", "150-day above 200-day", "200-day rising for 1 month", "50-day above 150-day",
               "50-day above 200-day", "Close above 50-day", "Within 25% of 52-week high and 30%+ above low"]


def trend_panel(P: dict) -> dict:
    c, h, l = P["Close"], P["High"], P["Low"]
    s50, s150, s200 = (c.rolling(n, min_periods=n).mean() for n in (50, 150, 200))
    hi52 = h.rolling(252, min_periods=150).max()
    lo52 = l.rolling(252, min_periods=150).min()
    bull = [c > s150, c > s200, s150 > s200, s200 > s200.shift(21), s50 > s150, s50 > s200, c > s50, (c >= 1.3 * lo52) & (c >= 0.75 * hi52)]
    bear = [c < s150, c < s200, s150 < s200, s200 < s200.shift(21), s50 < s150, s50 < s200, c < s50, (c <= 1.25 * lo52) & (c <= 0.70 * hi52)]
    cnt = lambda xs: sum(x.astype(int) for x in xs)
    return dict(bull=bull, bear=bear, bull_n=cnt(bull), bear_n=cnt(bear), s50=s50, s150=s150, s200=s200, hi52=hi52, lo52=lo52)


def rs_composite(c: pd.DataFrame) -> pd.DataFrame:
    """IBD-style weighted return (3m 40%, 6m / 9m / 12m 20% each); falls back to 3m / 6m when the history is short."""
    if len(c) >= 260:
        return 0.4 * c.pct_change(63) + 0.2 * c.pct_change(126) + 0.2 * c.pct_change(189) + 0.2 * c.pct_change(252)
    return 0.6 * c.pct_change(63) + 0.4 * c.pct_change(126)


def rs_rating(c: pd.DataFrame) -> pd.DataFrame:
    """1..99 percentile of the composite return across the universe, date by date."""
    return (rs_composite(c).rank(axis=1, pct=True) * 98 + 1).round()


def rs_rating_of(value: float, universe_values: pd.Series) -> float:
    u = universe_values.dropna()
    if len(u) < 10 or not np.isfinite(value):
        return float("nan")
    return float(round((u < value).mean() * 98 + 1))


def sector_flags(c: pd.DataFrame, smap: dict, n: int = 5, top: int = 3):
    """(top-3 sector flag, bottom-3 sector flag) per stock and date, by the average n-day return of the sector's stocks."""
    cols = [s for s in c.columns if s in smap]
    if len(cols) < 6:
        z = pd.DataFrame(False, index=c.index, columns=c.columns)
        return z, z.copy()
    g = c[cols].pct_change(n).T.groupby([smap[s] for s in cols]).mean().T
    top = max(1, min(top, g.shape[1] // 3))                      # top and bottom groups can never overlap
    topf, botf = g.rank(axis=1, ascending=False) <= top, g.rank(axis=1, ascending=True) <= top

    def spread(flag):
        out = pd.DataFrame({s: flag[smap[s]] for s in cols})
        return out.reindex(index=c.index, columns=c.columns).fillna(False).astype(bool)
    return spread(topf), spread(botf)


# ----------------------------------------------------------------------------------------------------------------------------------
# Confluence screens (8 bullish, 8 bearish)
# ----------------------------------------------------------------------------------------------------------------------------------
SCREEN_BULL = ["Stage 2 uptrend", "RS rating 80+", "Within 5% of 52-week high", "Sector in the top 3 this week", "Volume spike, up close",
               "Accumulation (delivery / money flow)", "Above 50 and 200-day average", "Beating the market (3M)"]
SCREEN_BEAR = ["Stage 4 downtrend", "RS rating 20 or less", "Within 5% of 52-week low", "Sector in the bottom 3 this week", "Volume spike, down close",
               "Distribution (delivery / money flow)", "Below 50 and 200-day average", "Lagging the market (3M)"]


def screens(P: dict, bench: pd.Series | None, smap: dict, deliv: pd.DataFrame | None = None):
    """-> (bull, bear): {screen name: bool DataFrame}.  `deliv` (NSE delivery table) only adjusts the latest row; history stays price-only."""
    c, o, h, l, v = (P[k] for k in ("Close", "Open", "High", "Low", "Volume"))
    T = trend_panel(P)
    rs = rs_rating(c)
    vr = v / v.rolling(21).mean().shift(1)
    up, dn = (c > c.shift(1)) & (c > o), (c < c.shift(1)) & (c < o)
    rng = (h - l).where((h - l) > 0)
    cmf = (((c - l) - (h - c)) / rng * v).rolling(20).sum() / v.rolling(20).sum()
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    obv_up = obv > obv.rolling(20).mean()
    accum, distr = (cmf > 0.05) & obv_up, (cmf < -0.05) & ~obv_up
    if deliv is not None and len(deliv) and len(c):
        last = c.index[-1]
        for _, r in deliv.iterrows():
            s = str(r.get("symbol", "")).upper()
            if s in c.columns:
                rd = str(r.get("read", ""))
                if rd.startswith("Accumulation"):
                    accum.at[last, s] = True
                if rd.startswith("Distribution"):
                    distr.at[last, s] = True
    b = align_bench(bench, c.index)
    rel63 = c.pct_change(63).sub(b.pct_change(63), axis=0)
    r21 = c.pct_change(21)
    sec_up, sec_dn = sector_flags(c, smap)
    near_hi, near_lo = c >= 0.95 * T["hi52"], c <= 1.05 * T["lo52"]
    bull = {SCREEN_BULL[0]: T["bull_n"] >= 8, SCREEN_BULL[1]: rs >= 80, SCREEN_BULL[2]: near_hi, SCREEN_BULL[3]: sec_up, SCREEN_BULL[4]: (vr >= 1.5) & up,
            SCREEN_BULL[5]: accum, SCREEN_BULL[6]: (c > T["s50"]) & (c > T["s200"]), SCREEN_BULL[7]: (rel63 > 0.05) & (r21 > 0)}
    bear = {SCREEN_BEAR[0]: T["bear_n"] >= 8, SCREEN_BEAR[1]: rs <= 20, SCREEN_BEAR[2]: near_lo, SCREEN_BEAR[3]: sec_dn, SCREEN_BEAR[4]: (vr >= 1.5) & dn,
            SCREEN_BEAR[5]: distr, SCREEN_BEAR[6]: (c < T["s50"]) & (c < T["s200"]), SCREEN_BEAR[7]: (rel63 < -0.05) & (r21 < 0)}
    return {k: x.fillna(False).astype(bool) for k, x in bull.items()}, {k: x.fillna(False).astype(bool) for k, x in bear.items()}


def agree_count(sc: dict) -> pd.DataFrame:
    return sum(x.astype(int) for x in sc.values())


def confluence_latest(P: dict, sc: dict, side: str, rs: pd.DataFrame, smap: dict, min_agree: int = 5) -> pd.DataFrame:
    """Stocks where at least `min_agree` screens agree on the latest bar, best first, with a one-line reading."""
    names = list(sc)
    cnt = agree_count(sc).iloc[-1]
    c, hi, lo = P["Close"], P["High"].rolling(252, min_periods=150).max(), P["Low"].rolling(252, min_periods=150).min()
    rows = []
    for s in cnt[cnt >= min_agree].index:
        passed = [n for n in names if bool(sc[n].iloc[-1][s])]
        px = float(c[s].iloc[-1])
        chg = float(c[s].iloc[-1] / c[s].iloc[-2] - 1) * 100 if len(c) > 1 and c[s].iloc[-2] > 0 else float("nan")
        far = (hi[s].iloc[-1] / px - 1) * 100 if side == "bull" else (px / lo[s].iloc[-1] - 1) * 100
        r = float(rs[s].iloc[-1]) if s in rs and np.isfinite(rs[s].iloc[-1]) else float("nan")
        rows.append(dict(Symbol=s, Sector=smap.get(s, "-"), Close=round(px, 2), **{"Chg %": round(chg, 2)}, Agree=int(cnt[s]), **{"RS rating": r},
                         **{"From 52w " + ("high" if side == "bull" else "low") + " %": round(float(far), 1)}, Passed=passed,
                         Reading=f"{int(cnt[s])} of {len(names)} {'bullish' if side == 'bull' else 'bearish'} screens agree; RS {r:.0f}; "
                                 f"{far:.1f}% from the 52-week {'high' if side == 'bull' else 'low'}."))
    df = pd.DataFrame(rows)
    return df.sort_values(["Agree", "RS rating"], ascending=[False, False if side == "bull" else True]).reset_index(drop=True) if len(df) else df


def screen_lab(P: dict, bench: pd.Series | None, sc: dict, ks=(4, 5, 6, 7), hs=(5, 10, 20), cost_pct: float = 0.2, warmup: int = 260, side: str = "bull") -> pd.DataFrame:
    """How did 'k or more screens agree' signals do afterwards?  Entry = next session's open, exit = close h sessions after the signal day.
    Only the FIRST day a stock reaches k screens is counted (no repeats of the same setup).  Compared with every stock-day (baseline) and the benchmark.
    side="bear" measures SHORT trades (return = minus the price move), so a bearish screen is judged by whether the stock really fell."""
    cnt = agree_count(sc)
    sg = -1.0 if side == "bear" else 1.0
    o, c = P["Open"], P["Close"]
    b = align_bench(bench, c.index)
    cn = cnt.to_numpy()
    prev = np.vstack([np.zeros((1, cn.shape[1]), dtype=cn.dtype), cn[:-1]])
    rows = []
    for h in hs:
        F = sg * (c.shift(-h) / o.shift(-1) - 1).to_numpy()
        BF = sg * (b.shift(-h) / b.shift(-1) - 1).to_numpy()                     # benchmark close-to-close over the same window
        ok = np.isfinite(F) & (np.arange(len(c)) >= warmup)[:, None]
        base = F[ok]
        base_avg = float((base - cost_pct / 100).mean()) * 100 if len(base) else float("nan")
        base_hit = float(((base - cost_pct / 100) > 0).mean()) * 100 if len(base) else float("nan")
        for k in ks:
            r_, c_ = np.nonzero((cn >= k) & (prev < k) & ok)
            if len(r_) == 0:
                rows.append({"Screens": f">= {k}", "Hold": f"{h} days", "Signals": 0})
                continue
            x = F[r_, c_]
            bx = BF[r_]
            net = x - cost_pct / 100
            rows.append({"Screens": f">= {k}", "Hold": f"{h} days", "Signals": int(len(x)), "Hit-rate %": round(float((net > 0).mean()) * 100, 1),
                         "Avg return %": round(float(net.mean()) * 100, 2), "Median %": round(float(np.median(net)) * 100, 2),
                         "Baseline avg %": round(base_avg, 2), "Baseline hit %": round(base_hit, 1),
                         "Edge vs baseline (pts)": round(float(net.mean()) * 100 - base_avg, 2),
                         "Beat benchmark %": round(float(np.mean(x[np.isfinite(bx)] > bx[np.isfinite(bx)])) * 100, 1) if np.isfinite(bx).any() else float("nan"),
                         "Worst %": round(float(net.min()) * 100, 1)})
    return pd.DataFrame(rows)


def lab_verdict(row: pd.Series) -> str:
    n = row.get("Signals", 0)
    if not n or n < 100:
        return "Too few signals (< 100) to trust"
    if row["Edge vs baseline (pts)"] > 0 and row["Hit-rate %"] >= row["Baseline hit %"] + 3:
        return "Measured edge in this sample"
    if row["Edge vs baseline (pts)"] > 0:
        return "Small / unclear edge"
    return "No edge in this sample"


# ----------------------------------------------------------------------------------------------------------------------------------
# Intraday confluence (latest 15-minute bar).  NOT back-tested: the Screen Lab covers the swing screens only.
# ----------------------------------------------------------------------------------------------------------------------------------
INTRA_BULL = ["Above today's VWAP", "Above the opening-range high", "Above yesterday's high", "9-bar average above 21-bar", "Stronger than Nifty today",
              "Volume pace 1.3x or more", "Closing near the day's high", "Up 0.5%+ from yesterday's close"]
INTRA_BEAR = ["Below today's VWAP", "Below the opening-range low", "Below yesterday's low", "9-bar average below 21-bar", "Weaker than Nifty today",
              "Volume pace 1.3x or more (selling)", "Closing near the day's low", "Down 0.5%+ from yesterday's close"]


def intraday_screens(intra: dict, nifty: pd.DataFrame | None = None):
    """(bull, bear): DataFrames symbol x 8 booleans for the latest session, plus a features frame."""
    nchg = float("nan")
    if nifty is not None and len(nifty):
        nn = clean(nifty)
        nd = pd.Index(nn.index.date)
        if (nd != nd[-1]).any():
            nchg = (float(nn[nd == nd[-1]]["Close"].iloc[-1]) / float(nn[nd != nd[-1]]["Close"].iloc[-1]) - 1) * 100
    bull, bear, feat = {}, {}, {}
    for s, d in intra.items():
        x = clean(d)
        dts = pd.Index(x.index.date)
        today, prior = x[dts == dts[-1]], x[dts != dts[-1]]
        if len(today) < 3 or len(prior) < 10:
            continue
        k = len(today)
        tp = (today["High"] + today["Low"] + today["Close"]) / 3
        vwap = float((tp * today["Volume"]).sum() / max(today["Volume"].sum(), 1))
        px = float(today["Close"].iloc[-1])
        orh, orl = float(today["High"].iloc[:2].max()), float(today["Low"].iloc[:2].min())
        pday = prior[pd.Index(prior.index.date) == prior.index.date[-1]]
        pdh, pdl, pdc = float(pday["High"].max()), float(pday["Low"].min()), float(pday["Close"].iloc[-1])
        e9, e21 = x["Close"].ewm(span=9, adjust=False).mean().iloc[-1], x["Close"].ewm(span=21, adjust=False).mean().iloc[-1]
        chg = (px / pdc - 1) * 100
        usual = np.mean([g["Volume"].iloc[:k].sum() for _, g in prior.groupby(pd.Index(prior.index.date)) if len(g) >= k] or [np.nan])
        pace = float(today["Volume"].sum() / usual) if usual and np.isfinite(usual) and usual > 0 else float("nan")
        rng = float(today["High"].max() - today["Low"].min())
        pos = (px - float(today["Low"].min())) / rng if rng > 0 else 0.5
        rel = chg - nchg if np.isfinite(nchg) else float("nan")
        hv = np.isfinite(pace) and pace >= 1.3
        bull[s] = [px > vwap, px > orh, px > pdh, e9 > e21, bool(np.isfinite(rel) and rel > 0.3), bool(hv and chg > 0), pos >= 0.75, chg >= 0.5]
        bear[s] = [px < vwap, px < orl, px < pdl, e9 < e21, bool(np.isfinite(rel) and rel < -0.3), bool(hv and chg < 0), pos <= 0.25, chg <= -0.5]
        feat[s] = dict(Close=px, **{"Chg %": chg}, VWAP=vwap, **{"Vol pace": pace})
    mk = lambda dct, cols: pd.DataFrame.from_dict(dct, orient="index", columns=cols).astype(bool)
    return mk(bull, INTRA_BULL), mk(bear, INTRA_BEAR), pd.DataFrame.from_dict(feat, orient="index")


# ----------------------------------------------------------------------------------------------------------------------------------
# Market Strength: trend score 0-100 for every stock + sector scores
# ----------------------------------------------------------------------------------------------------------------------------------
def strength_table(P: dict, bench: pd.Series | None, smap: dict) -> pd.DataFrame:
    c, h = P["Close"], P["High"]
    s20, s50, s200 = (c.rolling(n, min_periods=n).mean() for n in (20, 50, 200))
    hi52 = h.rolling(252, min_periods=150).max()
    b = align_bench(bench, c.index)
    pts = ((c > s20) * 10 + (c > s50) * 15 + (c > s200) * 15 + (s50 > s200) * 10 + (s50 > s50.shift(20)) * 10 + (rsi(c) > 50) * 10 + (macd_hist(c) > 0) * 10 +
           (c.pct_change(63).sub(b.pct_change(63), axis=0) > 0) * 10 + (c >= 0.85 * hi52) * 10)
    last = pts.iloc[-1]
    chg = (c.iloc[-1] / c.iloc[-2] - 1) * 100
    df = pd.DataFrame({"Symbol": last.index, "Score": last.values.astype(float), "Chg %": chg.reindex(last.index).values}).dropna(subset=["Score"])
    df["Sector"] = df["Symbol"].map(smap).fillna("-")
    df["Bucket"] = np.select([df["Score"] >= 70, df["Score"] <= 30], ["Bullish", "Bearish"], "Choppy")
    return df.sort_values("Score", ascending=False).reset_index(drop=True)


def sector_scores(st_df: pd.DataFrame) -> pd.DataFrame:
    g = st_df[st_df["Sector"] != "-"].groupby("Sector").agg(Score=("Score", "mean"), Stocks=("Symbol", "count"), **{"Chg %": ("Chg %", "mean")})
    return g.sort_values("Score", ascending=False).reset_index()


# ----------------------------------------------------------------------------------------------------------------------------------
# Money flow (estimates)
# ----------------------------------------------------------------------------------------------------------------------------------
def flow_panels(P: dict) -> dict:
    """Per stock and day: estimated buy / sell value in Rs crore.  Buy share = CDF((close-open) / usual |close-open|) (bulk volume classification)."""
    o, c, v = P["Open"], P["Close"], P["Volume"]
    sig = (c - o).abs().rolling(20, min_periods=5).mean().shift(1).replace(0, np.nan)
    f = _cdf(((c - o) / sig).clip(-6, 6)).fillna(0.5)
    turnover = c * v / 1e7
    return dict(buy=turnover * f, sell=turnover * (1 - f), turnover=turnover)


def flow_table(P: dict, smap: dict, days: int = 1) -> pd.DataFrame:
    fp = flow_panels(P)
    c = P["Close"]
    buy, sell = fp["buy"].iloc[-days:].sum(), fp["sell"].iloc[-days:].sum()
    chg = (c.iloc[-1] / c.iloc[-1 - days] - 1) * 100 if len(c) > days else pd.Series(np.nan, index=c.columns)
    usual = fp["turnover"].iloc[-21 - days:-days].mean() if len(c) > 21 + days else fp["turnover"].mean()
    df = pd.DataFrame({"Symbol": c.columns, "Inflow cr": buy.reindex(c.columns).values, "Outflow cr": sell.reindex(c.columns).values,
                       "Chg %": chg.reindex(c.columns).values, "Usual cr/day": usual.reindex(c.columns).values}).dropna(subset=["Inflow cr"])
    df["Net cr"] = df["Inflow cr"] - df["Outflow cr"]
    df["Surge x"] = (fp["turnover"].iloc[-days:].mean().reindex(df["Symbol"]).values / df["Usual cr/day"].replace(0, np.nan).values)
    df["Sector"] = df["Symbol"].map(smap).fillna("-")
    return df.reset_index(drop=True)


def flow_sectors(ft: pd.DataFrame) -> pd.DataFrame:
    g = ft[ft["Sector"] != "-"].groupby("Sector").agg(Inflow=("Inflow cr", "sum"), Outflow=("Outflow cr", "sum"), Stocks=("Symbol", "count"), Chg=("Chg %", "mean"))
    g["Net"] = g["Inflow"] - g["Outflow"]
    return g.sort_values("Net", ascending=False).reset_index()


def flow_summary(ft: pd.DataFrame) -> dict:
    inflow, outflow = float(ft["Inflow cr"].sum()), float(ft["Outflow cr"].sum())
    return dict(inflow=inflow, outflow=outflow, net=inflow - outflow, in_share=100 * inflow / (inflow + outflow) if inflow + outflow else 50.0,
                adv=int((ft["Chg %"] > 0).sum()), dec=int((ft["Chg %"] < 0).sum()), buy_stocks=int((ft["Net cr"] > 0).sum()), sell_stocks=int((ft["Net cr"] < 0).sum()))


# ----------------------------------------------------------------------------------------------------------------------------------
# VCP (volatility contraction pattern)
# ----------------------------------------------------------------------------------------------------------------------------------
def zigzag(h: np.ndarray, l: np.ndarray, dev: float = 0.035):
    """Swing pivots [(index, price, 'H'|'L')] alternating; a swing needs a `dev` reversal.  The last, still-open extreme is appended as well."""
    n = len(h)
    if n < 5:
        return []
    piv, trend = [], 0
    hi, hi_i, lo, lo_i = h[0], 0, l[0], 0
    for i in range(1, n):
        if trend == 0:
            if h[i] > hi:
                hi, hi_i = h[i], i
            if l[i] < lo:
                lo, lo_i = l[i], i
            if h[i] >= lo * (1 + dev) and lo_i < i:
                piv.append((lo_i, lo, "L")); trend, hi, hi_i = 1, h[i], i
            elif l[i] <= hi * (1 - dev) and hi_i < i:
                piv.append((hi_i, hi, "H")); trend, lo, lo_i = -1, l[i], i
        elif trend == 1:
            if h[i] > hi:
                hi, hi_i = h[i], i
            elif l[i] <= hi * (1 - dev):
                piv.append((hi_i, hi, "H")); trend, lo, lo_i = -1, l[i], i
        else:
            if l[i] < lo:
                lo, lo_i = l[i], i
            elif h[i] >= lo * (1 + dev):
                piv.append((lo_i, lo, "L")); trend, hi, hi_i = 1, h[i], i
    if trend == 1:
        piv.append((hi_i, hi, "H"))
    elif trend == -1:
        piv.append((lo_i, lo, "L"))
    return piv


def vcp_scan(d: pd.DataFrame, lookback: int = 150, dev: float = 0.035, uptrend_min: int = 7):
    """VCP read of one stock's daily bars or None.  Contractions = pullbacks from successive swing highs, measured from the base high."""
    d = day_index(clean(d))
    if len(d) < 220:
        return None
    T = trend_panel({k: d[[k]].rename(columns={k: "S"}) for k in OHLCV})
    n_up = int(T["bull_n"]["S"].iloc[-1])
    w = d.iloc[-lookback:]
    base_i = int(np.argmax(w["High"].values))
    if base_i >= len(w) - 10 and len(w) > 40:                 # the highest high is a fresh breakout: the base is the high BEFORE it
        base_i = int(np.argmax(w["High"].values[:len(w) - 10]))
    seg = w.iloc[base_i:]
    pv = zigzag(seg["High"].values, seg["Low"].values, dev)
    pv = [p for p in pv if p[2] in ("H", "L")]
    if not pv or pv[0][2] != "H":
        pv = [(0, float(seg["High"].iloc[0]), "H")] + [p for p in pv if p[0] > 0]
    falls, highs = [], []
    for a, b in zip(pv, pv[1:]):
        if a[2] == "H" and b[2] == "L":
            falls.append(round((a[1] - b[1]) / a[1] * 100, 1))
            highs.append(a)                       # a swing high that was followed by a pullback = a real pivot candidate
    last_h = highs[-1] if highs else pv[0]        # a new high made AFTER the last pullback is a breakout, not the pivot
    pivot, pivot_date = float(last_h[1]), seg.index[last_h[0]]
    close = float(d["Close"].iloc[-1])
    vol_ratio = float(d["Volume"].iloc[-5:].mean() / d["Volume"].iloc[-55:-5].mean()) if d["Volume"].iloc[-55:-5].mean() > 0 else float("nan")
    tightening = len(falls) >= 2 and all(b <= a * 1.1 for a, b in zip(falls, falls[1:])) and falls[-1] <= falls[0] * 0.75
    tight = bool(falls) and falls[-1] <= 6.0 and (vol_ratio < 0.9 if np.isfinite(vol_ratio) else False)
    recent = d.iloc[-10:]
    broke = recent.index[(recent["Close"] > pivot).to_numpy()]
    breakout = None if len(broke) == 0 or not (len(falls) >= 2) else broke[0]
    status = "Moved past pivot" if breakout is not None and tightening else "Tight and quiet" if tight and tightening else "Tightening" if tightening else "Forming"
    return dict(uptrend=n_up, strong=n_up >= uptrend_min, falls=falls, pivot=pivot, pivot_date=pivot_date, close=close, under_pivot=round((pivot / close - 1) * 100, 1),
                tightening=bool(tightening), tight=bool(tight), vol_ratio=round(vol_ratio, 2), breakout=breakout, status=status,
                last_low=float(seg["Low"].iloc[last_h[0]:].min()) if last_h[0] < len(seg) else close, base_start=seg.index[0])


# ----------------------------------------------------------------------------------------------------------------------------------
# Order blocks (daily scan)
# ----------------------------------------------------------------------------------------------------------------------------------
def find_order_blocks(d: pd.DataFrame, impulse: float = 2.0, look: int = 3, max_age: int = 80) -> list:
    """Last opposite candle before a strong move of `impulse` x ATR within `look` bars.  Status: Held (retested and defended), Untested, or Broken (dropped)."""
    d = clean(d)
    if len(d) < 40:
        return []
    o, c, h, l = (d[k].to_numpy(float) for k in ("Open", "Close", "High", "Low"))
    a = atr(d).to_numpy(float)
    n, out = len(d), []
    for i in range(max(14, n - 1 - max_age), n - look - 1):
        if not np.isfinite(a[i]) or a[i] <= 0:
            continue
        for side, cond, imp in ((1, c[i] < o[i], c[i + look] - c[i]), (-1, c[i] > o[i], c[i] - c[i + look])):
            if not cond or imp <= impulse * a[i] or n - 1 - i > max_age:
                continue
            lo_z, hi_z, status, touched = l[i], h[i], "Untested", False
            for j in range(i + look + 1, n):
                if (side == 1 and c[j] < lo_z) or (side == -1 and c[j] > hi_z):
                    status = "Broken"; break
                inside = (l[j] <= hi_z) if side == 1 else (h[j] >= lo_z)
                if inside:
                    touched = True
                    if (side == 1 and c[j] > hi_z) or (side == -1 and c[j] < lo_z):
                        status = "Held"
            if status != "Broken":
                out.append(dict(side="bull" if side == 1 else "bear", i=i, date=d.index[i], low=float(lo_z), high=float(hi_z), status=status if touched else "Untested",
                                multiple=round(float(imp / a[i]), 1), age=n - 1 - i))
    return out


def ob_setup(d: pd.DataFrame, side: str, blocks: list | None = None):
    """Best active order block on the side + 4 confirmation checks and a 0-100 setup score, or None."""
    d = clean(d)
    obs = [x for x in (blocks if blocks is not None else find_order_blocks(d)) if x["side"] == side]
    if not obs:
        return None
    ob = obs[-1]
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    px, a = float(c.iloc[-1]), float(atr(d).iloc[-1])
    pos = (px - float(l.iloc[-1])) / max(float(h.iloc[-1] - l.iloc[-1]), 1e-9)
    vwap20 = ((h + l + c) / 3 * v).rolling(20).sum() / v.rolling(20).sum()
    volx = float(v.iloc[-1] / v.iloc[-21:-1].mean()) if v.iloc[-21:-1].mean() > 0 else 1.0
    s50 = float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else float("nan")
    bull = side == "bull"
    dist = (px - ob["high"]) / a if bull else (ob["low"] - px) / a             # ATRs between price and the zone edge (negative = inside)
    checks = [pos >= 0.6 if bull else pos <= 0.4,
              volx >= 1.0 and ((c.iloc[-1] > c.iloc[-2]) if bull else (c.iloc[-1] < c.iloc[-2])),
              (px > float(vwap20.iloc[-1])) if bull else (px < float(vwap20.iloc[-1])),
              (px > s50) if bull else (px < s50)]
    near = max(0.0, 1 - max(dist, 0) / 3.0)
    score = 100 * (0.30 * (1.0 if ob["status"] == "Held" else 0.7) + 0.20 * min(ob["multiple"] / 3, 1) + 0.35 * sum(map(bool, checks)) / 4 + 0.15 * near)
    pv = d.iloc[-120:]
    hs, ls = [float(pv["High"].iloc[i]) for i in range(5, len(pv) - 5) if pv["High"].iloc[i] == pv["High"].iloc[i - 5:i + 6].max()], \
             [float(pv["Low"].iloc[i]) for i in range(5, len(pv) - 5) if pv["Low"].iloc[i] == pv["Low"].iloc[i - 5:i + 6].min()]
    res = min([x for x in hs if x > px], default=float("nan"))
    sup = max([x for x in ls if x < px], default=float("nan"))
    return dict(ob, checks=[bool(x) for x in checks], n_checks=int(sum(map(bool, checks))), score=round(float(score)), price=px, volx=round(volx, 1),
                resistance=res, support=sup, spark=[round(float(x), 2) for x in c.iloc[-30:]])


# ----------------------------------------------------------------------------------------------------------------------------------
# Stock verdict / radar
# ----------------------------------------------------------------------------------------------------------------------------------
def _mk(name, status, text, score, radar):
    return dict(name=name, status=status, text=text, score=float(score), radar=float(max(0, min(100, radar))))


def _lin(x, a, b, lo, hi):
    """Map x from [a, b] to [lo, hi] linearly, clipped."""
    if not np.isfinite(x):
        return 0.0
    t = (x - a) / (b - a) if b != a else 0.0
    return lo + max(0.0, min(1.0, t)) * (hi - lo)


def verdict_swing(d: pd.DataFrame, bench: pd.Series | None, rs_universe: pd.Series | None, deliv: dict | None, flags: list | None) -> dict:
    """Seven plain-English checks on daily bars -> green / amber / red, a -10..+10 score each, radar value 0-100 each."""
    d = day_index(clean(d))
    P1 = {k: d[[k]].rename(columns={k: "S"}) for k in OHLCV}
    T = trend_panel(P1)
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    px = float(c.iloc[-1])
    n_up, n_dn = int(T["bull_n"]["S"].iloc[-1]), int(T["bear_n"]["S"].iloc[-1])
    checks = []
    if n_up >= n_dn:
        st_ = "green" if n_up >= 7 else "amber" if n_up >= 4 else "red"
        checks.append(_mk("Trend", st_, f"{'Stage 2 (uptrend)' if n_up == 8 else 'Uptrend building'}, {n_up} of 8 trend checks met; price {'above' if px > T['s50']['S'].iloc[-1] else 'below'} its 50-day "
                                       f"and {'above' if px > T['s200']['S'].iloc[-1] else 'below'} its 200-day average.", (n_up - 4) / 4 * 10, n_up / 8 * 100))
    else:
        st_ = "red" if n_dn >= 5 else "amber"
        checks.append(_mk("Trend", st_, f"Downtrend: {n_dn} of 8 bearish trend checks met.", -(n_dn - 4) / 4 * 10 if n_dn > 4 else -2, 100 - n_dn / 8 * 100))
    b = align_bench(bench, d.index)
    r63 = float(c.iloc[-1] / c.iloc[-64] - 1) if len(c) > 64 else float("nan")
    br63 = float(b.iloc[-1] / b.iloc[-64] - 1) if len(b) > 64 and np.isfinite(b.iloc[-64]) and np.isfinite(b.iloc[-1]) else float("nan")
    comp = float(rs_composite(c.to_frame("S")).iloc[-1, 0]) if len(c) > 130 else float("nan")
    rs = rs_rating_of(comp, rs_universe) if rs_universe is not None else float("nan")
    bt = f" against Nifty's {br63 * 100:+.1f}%" if np.isfinite(br63) else ""
    if np.isfinite(rs):
        checks.append(_mk("Relative strength", "green" if rs >= 70 else "amber" if rs >= 40 else "red",
                          f"RS rating {rs:.0f} of 99: {'stronger' if rs >= 50 else 'weaker'} than most stocks ({r63 * 100:+.1f}% in 3 months{bt}).", (rs - 50) / 5, rs))
    else:
        checks.append(_mk("Relative strength", "amber", f"{r63 * 100:+.1f}% in 3 months{bt}; universe too small for a rating.", 0, 50))
    vx = float(v.iloc[-1] / v.iloc[-22:-1].mean()) if v.iloc[-22:-1].mean() > 0 else float("nan")
    upday = px > float(c.iloc[-2])
    vst = "amber" if not np.isfinite(vx) or vx < 1.2 else ("green" if upday else "red")
    checks.append(_mk("Volume", vst, f"Last session's volume was {vx:.1f}x its 21-day average" + (": quiet." if vx < 0.7 else ": normal." if vx < 1.2 else (": buyers active on a rising day." if upday else ": sellers active on a falling day.")),
                      0 if vst == "amber" else (6 if vst == "green" else -6), _lin(vx, 0, 2, 0, 100) if upday else _lin(vx, 0, 2, 50, 0)))
    if deliv and np.isfinite(deliv.get("deliv_pct", np.nan)):
        ratio = deliv["deliv_pct"] / deliv["avg_deliv"] if deliv.get("avg_deliv") else float("nan")
        dst = "green" if ratio >= 1.15 and upday else "red" if ratio >= 1.15 and not upday else "amber"
        checks.append(_mk("Delivery", dst, f"Delivery {deliv['deliv_pct']:.0f}% against its average of {deliv['avg_deliv']:.0f}%: "
                          + ("shares taken home on a rising day." if dst == "green" else "heavy delivery on a falling day." if dst == "red" else "nothing unusual."),
                          5 if dst == "green" else -5 if dst == "red" else 0, _lin(ratio, 0.5, 1.5, 0, 100)))
    else:
        checks.append(_mk("Delivery", "grey", "No delivery data stored yet (run the daily NSE job). Not counted.", 0, 50))
    hi52, lo52 = float(h.iloc[-252:].max()), float(l.iloc[-252:].min())
    below = (hi52 / px - 1) * 100
    checks.append(_mk("52-week range", "green" if below <= 10 else "amber" if below <= 25 else "red", f"{below:.1f}% below its 52-week high of {hi52:,.0f}.",
                      (10 - below) / 2.5 if below <= 25 else -6, 100 - below * 2.5))
    s50 = float(T["s50"]["S"].iloc[-1])
    gap = (px / s50 - 1) * 100 if np.isfinite(s50) else float("nan")
    gst = "grey" if not np.isfinite(gap) else "green" if 0 <= gap <= 10 else "amber" if (-5 <= gap < 0 or 10 < gap <= 20) else "red"
    checks.append(_mk("From the 50-day average", gst, f"{abs(gap):.1f}% {'above' if gap >= 0 else 'below'} it: " + ("close to its average." if 0 <= gap <= 10 else "stretched, pullback risk." if gap > 10 else "under its average."),
                      {"green": 4, "amber": 0, "red": -5, "grey": 0}[gst], 100 - abs(gap - 4) * 3))
    fl = flags or []
    blk = [f for f in fl if f.get("level") == "block"]
    wrn = [f for f in fl if f.get("level") == "warn"]
    checks.append(_mk("Warnings", "red" if blk else "amber" if wrn else "green", "; ".join(f["name"] for f in (blk + wrn)) if fl else "No results due, surveillance or F&O ban flag.",
                      -8 if blk else -3 if wrn else 4, 10 if blk else 45 if wrn else 90))
    counted = [x for x in checks if x["status"] != "grey"]
    g, a, r = (sum(1 for x in counted if x["status"] == s) for s in ("green", "amber", "red"))
    mean = float(np.mean([x["score"] for x in counted])) if counted else 0.0
    label = ("Strong uptrend." if n_up >= 7 and mean >= 2 else "Leaning strong." if mean >= 1 else "Mixed signals." if mean > -1 else "Leaning weak." if mean > -3 else "Weak / downtrend.")
    conv = "High" if max(g, r) >= 5 and min(g, r) == 0 else "Medium" if max(g, r) >= 4 and min(g, r) <= 1 else "Low"
    a14 = float(atr(d).iloc[-1])
    sw_hi = [float(h.iloc[i]) for i in range(len(h) - 60, len(h) - 5) if i >= 5 and h.iloc[i] == h.iloc[max(0, i - 5):i + 6].max()]
    sw_lo = [float(l.iloc[i]) for i in range(len(l) - 60, len(l) - 5) if i >= 5 and l.iloc[i] == l.iloc[max(0, i - 5):i + 6].min()]
    return dict(checks=checks, green=g, amber=a, red=r, mean=round(mean, 1), label=label, conviction=conv, price=px, rsi=round(float(rsi(c).iloc[-1]), 0),
                atr_pct=round(a14 / px * 100, 1), week_pct=round(a14 / px * 100 * math.sqrt(5), 1), rs=rs, trend_n=n_up,
                resistance=min([x for x in sw_hi if x > px], default=float("nan")), support=max([x for x in sw_lo if x < px], default=float("nan")),
                room_up=round((min([x for x in sw_hi if x > px], default=hi52) / px - 1) * 100, 1), room_down=round((px / s50 - 1) * 100, 1) if np.isfinite(s50) and px > s50 else 0.0,
                chg=round((px / float(c.iloc[-2]) - 1) * 100, 2), asof=d.index[-1])


def verdict_intraday(d15: pd.DataFrame, n15: pd.DataFrame | None, daily: pd.DataFrame | None, flags: list | None = None) -> dict:
    """Intraday read on 15-minute bars of the latest session: VWAP, opening range, previous-day levels, trend, strength vs Nifty, volume pace."""
    d = clean(d15)
    days = pd.Index(d.index.date)
    last = days[-1]
    today, prior = d[days == last], d[days != last]
    if len(today) < 3 or len(prior) < 10:
        return dict(error="Not enough 15-minute bars for an intraday read.")
    tp = (today["High"] + today["Low"] + today["Close"]) / 3
    vwap = float((tp * today["Volume"]).cumsum().iloc[-1] / max(today["Volume"].cumsum().iloc[-1], 1))
    px = float(today["Close"].iloc[-1])
    orh, orl = float(today["High"].iloc[:2].max()), float(today["Low"].iloc[:2].min())
    pday = prior[pd.Index(prior.index.date) == prior.index.date[-1]]
    pdh, pdl, pdc = float(pday["High"].max()), float(pday["Low"].min()), float(pday["Close"].iloc[-1])
    ema9, ema21 = d["Close"].ewm(span=9, adjust=False).mean().iloc[-1], d["Close"].ewm(span=21, adjust=False).mean().iloc[-1]
    chg = (px / pdc - 1) * 100
    nchg = float("nan")
    if n15 is not None and len(n15):
        nn = clean(n15)
        nd = pd.Index(nn.index.date)
        nt, npd = nn[nd == nd[-1]], nn[nd != nd[-1]]
        if len(nt) and len(npd):
            nchg = (float(nt["Close"].iloc[-1]) / float(npd["Close"].iloc[-1]) - 1) * 100
    k = len(today)
    pace = float(today["Volume"].sum() / max(np.mean([g["Volume"].iloc[:k].sum() for _, g in prior.groupby(pd.Index(prior.index.date)) if len(g) >= k] or [np.nan]), 1))
    rel = chg - nchg if np.isfinite(nchg) else float("nan")
    st = lambda ok, bad: "green" if ok else "red" if bad else "amber"
    checks = [
        _mk("VWAP", st(px > vwap * 1.001, px < vwap * 0.999), f"Price {px:,.2f} is {abs(px / vwap - 1) * 100:.2f}% {'above' if px >= vwap else 'below'} today's VWAP {vwap:,.2f}.", np.clip((px / vwap - 1) * 600, -10, 10), 50 + (px / vwap - 1) * 3000),
        _mk("Opening range", st(px > orh, px < orl), f"First 30 minutes range {orl:,.2f} - {orh:,.2f}: price is {'above it' if px > orh else 'below it' if px < orl else 'inside it'}.", 6 if px > orh else -6 if px < orl else 0, 90 if px > orh else 10 if px < orl else 50),
        _mk("Yesterday's levels", st(px > pdh, px < pdl), f"Yesterday's high {pdh:,.2f}, low {pdl:,.2f}: price is {'above the high' if px > pdh else 'below the low' if px < pdl else 'inside the range'}.", 6 if px > pdh else -6 if px < pdl else 0, 90 if px > pdh else 10 if px < pdl else 50),
        _mk("Short-term trend", st(ema9 > ema21 and px > ema9, ema9 < ema21 and px < ema9), f"9-bar average is {'above' if ema9 > ema21 else 'below'} the 21-bar average on 15-minute bars.", 5 if ema9 > ema21 else -5, 50 + (ema9 / ema21 - 1) * 4000),
        _mk("Strength vs Nifty", "grey" if not np.isfinite(rel) else st(rel > 0.3, rel < -0.3), "Nifty intraday data not available." if not np.isfinite(rel) else f"Stock {chg:+.2f}% against Nifty {nchg:+.2f}% today.", 0 if not np.isfinite(rel) else float(np.clip(rel * 4, -10, 10)), 50 + (0 if not np.isfinite(rel) else rel * 15)),
        _mk("Volume pace", "amber" if not np.isfinite(pace) or pace < 1.2 else ("green" if chg > 0 else "red"), f"Volume so far is {pace:.1f}x the usual for this time of day.", 0 if pace < 1.2 else (5 if chg > 0 else -5), _lin(pace, 0, 2, 0, 100)),
        _mk("Move from yesterday's close", st(chg > 0.5, chg < -0.5), f"{chg:+.2f}% from yesterday's close of {pdc:,.2f}.", float(np.clip(chg * 3, -10, 10)), 50 + chg * 12)]
    blk = [f for f in (flags or []) if f.get("level") == "block"]
    if blk:
        checks.append(_mk("Warnings", "red", "; ".join(f["name"] for f in blk), -8, 10))
    counted = [x for x in checks if x["status"] != "grey"]
    g, a, r = (sum(1 for x in counted if x["status"] == s) for s in ("green", "amber", "red"))
    mean = float(np.mean([x["score"] for x in counted])) if counted else 0.0
    return dict(checks=checks, green=g, amber=a, red=r, mean=round(mean, 1), price=px, label="Intraday bullish." if mean >= 2 else "Intraday bearish." if mean <= -2 else "Intraday mixed.",
                conviction="High" if max(g, r) >= 5 and min(g, r) == 0 else "Medium" if max(g, r) >= 4 else "Low", vwap=vwap, orh=orh, orl=orl, pdh=pdh, pdl=pdl, chg=round(chg, 2), error=None)


# ----------------------------------------------------------------------------------------------------------------------------------
# Levels, ladder, calculator, volume profile, VWAPs
# ----------------------------------------------------------------------------------------------------------------------------------
def pivots_classic(H: float, L: float, C: float) -> dict:
    p = (H + L + C) / 3
    return {"R3": H + 2 * (p - L), "R2": p + (H - L), "R1": 2 * p - L, "Pivot": p, "S1": 2 * p - H, "S2": p - (H - L), "S3": L - 2 * (H - p)}


def swing_levels(d: pd.DataFrame, k: int = 5, max_each: int = 6) -> list:
    """Swing highs / lows (no higher high / lower low for k sessions each side), newest first: [(kind, date, price)]."""
    d = clean(d)
    h, l = d["High"].to_numpy(), d["Low"].to_numpy()
    out = []
    for i in range(k, len(d) - k):
        if h[i] == h[i - k:i + k + 1].max():
            out.append(("Swing high", d.index[i], float(h[i])))
        if l[i] == l[i - k:i + k + 1].min():
            out.append(("Swing low", d.index[i], float(l[i])))
    hs = sorted([x for x in out if x[0] == "Swing high"], key=lambda x: x[1], reverse=True)[:max_each]
    ls = sorted([x for x in out if x[0] == "Swing low"], key=lambda x: x[1], reverse=True)[:max_each]
    return hs + ls


def ladder(daily: pd.DataFrame, intra: pd.DataFrame | None = None) -> list:
    """Every known price level for one stock, highest first: [{label, price, kind, date}]."""
    d = clean(daily)
    last = d.iloc[-1]
    lv = [dict(label="Day high", price=float(last["High"]), kind="Previous day", date=d.index[-1]), dict(label="Day low", price=float(last["Low"]), kind="Previous day", date=d.index[-1]),
          dict(label="Close", price=float(last["Close"]), kind="Previous day", date=d.index[-1])]
    lv += [dict(label=k, price=float(v), kind="Pivots", date=d.index[-1]) for k, v in pivots_classic(float(last["High"]), float(last["Low"]), float(last["Close"])).items()]
    lv += [dict(label=f"{k}", price=p, kind="Swing levels", date=dt) for k, dt, p in swing_levels(d)]
    if intra is not None and len(intra):
        x = clean(intra)
        dts = pd.Index(x.index.date)
        t = x[dts == dts[-1]].iloc[:1]
        if len(t):
            lv += [dict(label="First 15-min high", price=float(t["High"].iloc[0]), kind="First 15 minutes", date=t.index[0]),
                   dict(label="First 15-min low", price=float(t["Low"].iloc[0]), kind="First 15 minutes", date=t.index[0])]
    return sorted(lv, key=lambda x: -x["price"])


def risk_calc(entry: float, stop: float, target: float | None = None, capital: float | None = None, risk_pct: float | None = None, risk_rs: float | None = None) -> dict:
    """Position size from entry / stop / risk.  Every input is the user's: nothing is suggested.  Charges and slippage are not included."""
    if not entry or not stop or entry <= 0 or stop <= 0 or entry == stop:
        return dict(ok=False, reason="Needs a valid entry and a different stop.")
    rps = abs(entry - stop)
    risk_amt = risk_rs if risk_rs else (capital * risk_pct / 100 if capital and risk_pct else None)
    out = dict(ok=True, long=stop < entry, risk_per_share=rps, risk_pct_move=rps / entry * 100)
    if risk_amt:
        qty = int(risk_amt // rps)
        if capital and qty * entry > capital:
            qty, out["capped"] = int(capital // entry), "Capped at the capital you entered"
        out.update(qty=qty, risk_amt=risk_amt, value=qty * entry, loss_if_stop=qty * rps)
    if target:
        good = target > entry if out["long"] else target < entry
        if good:
            out["rr"] = abs(target - entry) / rps
            if "qty" in out:
                out["gain_if_target"] = out["qty"] * abs(target - entry)
        else:
            out["rr_note"] = "Target is on the wrong side of the entry."
    return out


def volume_profile(d: pd.DataFrame, bins: int = 40):
    """(edges, volume per price bin, POC price) with each bar's volume spread over the range it traded."""
    d = clean(d)
    lo, hi = float(d["Low"].min()), float(d["High"].max())
    e = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for h_, l_, v_ in zip(d["High"].to_numpy(), d["Low"].to_numpy(), d["Volume"].to_numpy()):
        i0, i1 = min(int((l_ - lo) / (hi - lo + 1e-9) * bins), bins - 1), min(int((h_ - lo) / (hi - lo + 1e-9) * bins), bins - 1)
        vol[i0:i1 + 1] += v_ / (i1 - i0 + 1)
    return e, vol, float((e[np.argmax(vol)] + e[np.argmax(vol) + 1]) / 2)


def anchored_vwap(d: pd.DataFrame, anchor_pos: int) -> pd.Series:
    x = clean(d).iloc[anchor_pos:]
    tp = (x["High"] + x["Low"] + x["Close"]) / 3
    return (tp * x["Volume"]).cumsum() / x["Volume"].cumsum().replace(0, np.nan)


def session_vwap(d: pd.DataFrame) -> pd.Series:
    x = clean(d)
    tp = (x["High"] + x["Low"] + x["Close"]) / 3
    day = pd.Index(x.index.date)
    return (tp * x["Volume"]).groupby(day).cumsum() / x["Volume"].groupby(day).cumsum().replace(0, np.nan)


# ----------------------------------------------------------------------------------------------------------------------------------
# Breakout circle: yesterday's range versus where each stock is now
# ----------------------------------------------------------------------------------------------------------------------------------
def breakout_snapshot(intra: dict, upto: int | None = None) -> pd.DataFrame:
    """intra: {symbol: 15-minute bars}.  Session = latest date; reference = the session before it.  `upto` = number of bars of the session to use."""
    rows = []
    for s, d in intra.items():
        x = clean(d)
        dts = pd.Index(x.index.date)
        if len(x) < 10:
            continue
        today, prior = x[dts == dts[-1]], x[dts != dts[-1]]
        if len(today) < 2 or len(prior) < 5:
            continue
        pday = prior[pd.Index(prior.index.date) == prior.index.date[-1]]
        ph, pl = float(pday["High"].max()), float(pday["Low"].min())
        t = today if upto is None else today.iloc[:max(1, upto)]
        k = len(t)
        usual = np.mean([g["Volume"].iloc[:k].sum() for _, g in prior.groupby(pd.Index(prior.index.date)) if len(g) >= k] or [np.nan])
        px = float(t["Close"].iloc[-1])
        rows.append(dict(Symbol=s, Price=px, PrevHigh=ph, PrevLow=pl, Pos=(px - pl) / (ph - pl) if ph > pl else 0.5, HighSoFar=float(t["High"].max()), LowSoFar=float(t["Low"].min()),
                         VolX=float(t["Volume"].sum() / usual) if usual and np.isfinite(usual) and usual > 0 else float("nan"),
                         ChgPct=(px / float(pday["Close"].iloc[-1]) - 1) * 100, Time=t.index[-1]))
    df = pd.DataFrame(rows)
    if len(df):
        df["Crossed"] = (df["HighSoFar"] > df["PrevHigh"]) | (df["LowSoFar"] < df["PrevLow"])
        df["State"] = np.select([df["Price"] > df["PrevHigh"], df["Price"] < df["PrevLow"]], ["Above", "Below"], "Inside")
    return df


def breakout_daily(P: dict) -> pd.DataFrame:
    """Fallback without intraday bars: the last daily bar against the day before."""
    c, h, l, v = P["Close"], P["High"], P["Low"], P["Volume"]
    ph, pl = h.iloc[-2], l.iloc[-2]
    px = c.iloc[-1]
    df = pd.DataFrame({"Symbol": c.columns, "Price": px.values, "PrevHigh": ph.values, "PrevLow": pl.values, "HighSoFar": h.iloc[-1].values, "LowSoFar": l.iloc[-1].values,
                       "VolX": (v.iloc[-1] / v.iloc[-21:-1].mean()).values, "ChgPct": ((px / c.iloc[-2] - 1) * 100).values}).dropna(subset=["Price", "PrevHigh", "PrevLow"])
    df["Pos"] = (df["Price"] - df["PrevLow"]) / (df["PrevHigh"] - df["PrevLow"]).replace(0, np.nan)
    df["Crossed"] = (df["HighSoFar"] > df["PrevHigh"]) | (df["LowSoFar"] < df["PrevLow"])
    df["State"] = np.select([df["Price"] > df["PrevHigh"], df["Price"] < df["PrevLow"]], ["Above", "Below"], "Inside")
    df["Time"] = c.index[-1]
    return df.reset_index(drop=True)
