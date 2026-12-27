"""
mkt_ui.py - the "🧰 Market Tools" page of Trader Dashboard Pro.  Entry point: render().

Eleven tools on one page (pick one at the top):
  Money Flow · Follow the Money · Market Strength · Breakout Circle · Stock Verdict · Stock Radar · Levels · Risk Ladder · VCP · Order Blocks ·
  Confluence List (with the Screen Lab that back-tests the screens).
All maths is in mkt_engine.py (pure, unit-tested).  Data: Yahoo daily / 15-minute candles through the same loader as the Quant Screener
(live -> disk cache), NSE delivery / F&O files from the daily job when present.  Everything here is educational analytics, not advice.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
import streamlit as st

import data as D
import events as EV
import mkt_engine as E
import nse_data as N
import quant_screener as QS
from knowledge import STOCK_NAMES, master_symbols

STRETCH = QS.STRETCH
GREEN, RED, AMBER, BLUE, GREY, PURPLE = "#22c55e", "#ef4444", "#f59e0b", "#3b82f6", "#94a3b8", "#a78bfa"
SC = {"green": GREEN, "amber": AMBER, "red": RED, "grey": GREY}
TOOLS = ["💸 Money Flow", "🌊 Follow the Money", "📶 Market Strength", "⭕ Breakout Circle", "✅ Stock Verdict", "🕸️ Stock Radar", "📍 Levels",
         "🪜 Risk Ladder", "🌀 VCP", "🧱 Order Blocks", "🧩 Confluence List"]
KEEP = ["mt_tool", "mt_universe"]
NOTE = "Educational analytics, not investment advice. Estimates and screens can be wrong; every number is a measurement of the past."


# ======================================================================================================================
# Data
# ======================================================================================================================
def _persist_in():
    for k in KEEP:
        if k not in st.session_state and ("_keep_" + k) in st.session_state:
            st.session_state[k] = st.session_state["_keep_" + k]


def _persist_out():
    for k in KEEP:
        if k in st.session_state:
            st.session_state["_keep_" + k] = st.session_state[k]


def fno_list():
    try:
        lots = N.fno_lots()
    except Exception:
        lots = {}
    return sorted(lots) if len(lots) >= 100 else list(E.FNO_FALLBACK)


def universe(kind):
    base = set(fno_list())
    if not kind.startswith("F&O stocks"):
        base |= set(master_symbols()) | set(QS.N50) | set(QS.NXT)
    return tuple(sorted(base))


def stock_df(P, s):
    return pd.DataFrame({k: P[k][s] for k in E.OHLCV}).dropna(subset=["Close"])


@st.cache_data(ttl=900, show_spinner="Downloading two years of daily prices for the universe…")
def daily_bundle(syms):
    data, src, ts = QS.get_bulk(syms, "1d", "2y")
    if not data:
        return dict(ok=False, src=src)
    P = E.panels(data)
    if not len(P["Close"]) or P["Close"].shape[1] < 5:
        return dict(ok=False, src="too little data")
    bench, proxy = None, False
    try:
        d, _, _ = QS.fetch("^NSEI", "1d", "2y")
        bench = d["Close"] if len(d) > 100 else None
    except Exception:
        bench = None
    if bench is None:
        bench, proxy = (1 + P["Close"].pct_change().mean(axis=1).fillna(0)).cumprod() * 100, True
    return dict(ok=True, P=P, bench=bench, proxy=proxy, src=src, ts=ts, rs_last=E.rs_composite(P["Close"]).iloc[-1])


def get_daily(kind):
    B = daily_bundle(universe(kind))
    if not B.get("ok"):
        try:
            daily_bundle.clear()                       # a failed download is never kept
        except Exception:
            pass
    return B


@st.cache_data(ttl=300, show_spinner="Downloading 15-minute bars…")
def intra_bundle(syms):
    data, src, ts = QS.get_bulk(syms, "15m", "5d")
    n15 = None
    try:
        n15 = QS.fetch("^NSEI", "15m", "5d")[0]
    except Exception:
        pass
    return dict(ok=bool(data), data=data, src=src, ts=ts, nifty=n15)


@st.cache_data(ttl=600, show_spinner=False)
def deliv_raw():
    try:
        return N.delivery_table()
    except Exception:
        return pd.DataFrame()


def deliv_row(sym):
    t = deliv_raw()
    if t is None or not len(t) or "symbol" not in t:
        return None
    r = t[t["symbol"].astype(str).str.upper() == sym]
    return None if r.empty else dict(deliv_pct=float(r["deliv_pct"].iloc[0]), avg_deliv=float(r["avg_deliv"].iloc[0]))


def warn_flags(sym, hold=5):
    try:
        return EV.flags(sym, hold)
    except Exception:
        return []


def stock_daily(sym, B):
    if B.get("ok") and sym in B["P"]["Close"].columns:
        return stock_df(B["P"], sym)
    try:
        d, _, _ = QS.fetch(QS.yfs(sym), "1d", "2y")
        return E.day_index(E.clean(d)) if len(d) > 60 else None
    except Exception:
        return None


def single_bench():
    try:
        d, _, _ = QS.fetch("^NSEI", "1d", "2y")
        return d["Close"] if len(d) else None
    except Exception:
        return None


def pick_stock(key, default="RELIANCE"):
    names = sorted(set(E.FNO_FALLBACK) | set(master_symbols()))
    c1, c2 = st.columns(2)
    st.session_state.setdefault(key + "_sel", default if default in names else names[0])
    sel = c1.selectbox("Stock (type to search)", names, key=key + "_sel")
    typed = c2.text_input("…or type any NSE symbol", key=key + "_txt").strip().upper().replace(".NS", "")
    sym = typed or sel
    st.caption(STOCK_NAMES.get(sym, sym))
    return sym


def status_line(B, what="daily"):
    P = B["P"]["Close"]
    extra = " · benchmark = equal-weight proxy (Nifty download failed)" if B.get("proxy") else ""
    st.caption(f"Data: {B.get('src', '?')} · {P.shape[1]} stocks · latest {what} bar {P.index[-1]:%d %b %Y}{extra}")


def sector_chip(name, score, good):
    bg, fg = ("rgba(34,197,94,.18)", "#4ade80") if good else ("rgba(239,68,68,.18)", "#f87171")
    return f"<span style='background:{bg};color:{fg};padding:2px 9px;border-radius:12px;margin-right:5px;font-size:.85rem'>{name} {score:.0f}</span>"


def _go():
    import plotly.graph_objects as go
    return go


def _dark(fig, h=420):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="#0b0e14", plot_bgcolor="#0b0e14", margin=dict(l=10, r=10, t=30, b=10))
    return fig


# ======================================================================================================================
# 1. Money Flow
# ======================================================================================================================
def tool_money_flow(B):
    go = _go()
    win = st.radio("Window", ["1 day", "5 days", "1 month"], horizontal=True, key="mt_flow_win")
    days = {"1 day": 1, "5 days": 5, "1 month": 21}[win]
    ft = E.flow_table(B["P"], E.SECTOR_OF, days)
    s = E.flow_summary(ft)
    st.caption(f"Where turnover went over the last {win} (to {B['P']['Close'].index[-1]:%d %b %Y}). ESTIMATES: each candle's turnover is split into buying and selling by how far it closed "
               "from its open compared with its usual move. The exchange does not publish who bought.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Inflow est.", f"₹{s['inflow']:,.0f} cr")
    k2.metric("Outflow est.", f"₹{s['outflow']:,.0f} cr")
    k3.metric("Net flow est.", f"₹{s['net']:+,.0f} cr", "Net buying" if s["net"] > 0 else "Net selling", delta_color="normal")
    k4.metric("Breadth", f"{s['adv']} : {s['dec']}", help="Stocks up : stocks down over the window.")
    st.progress(min(1.0, max(0.0, s["in_share"] / 100)), text=f"{s['in_share']:.0f}% of the turnover looks like buying, {100 - s['in_share']:.0f}% like selling")
    sec = E.flow_sectors(ft)
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Sectors: money in and out**")
        sd = sec.sort_values("Net")
        fig = go.Figure([go.Bar(y=sd["Sector"], x=sd["Inflow"], orientation="h", name="Inflow", marker_color=GREEN),
                         go.Bar(y=sd["Sector"], x=-sd["Outflow"], orientation="h", name="Outflow", marker_color=RED)])
        fig.add_trace(go.Scatter(y=sd["Sector"], x=sd["Net"], mode="markers+text", name="Net", marker=dict(color="#e2e8f0", size=8, symbol="diamond"),
                                 text=[f"{v:+,.0f}" for v in sd["Net"]], textposition="middle right", textfont=dict(size=10)))
        fig.update_layout(barmode="relative", legend=dict(orientation="h", y=1.08), xaxis_title="₹ crore (estimated)")
        st.plotly_chart(_dark(fig, 520), config={"displaylogo": False}, **STRETCH)
    with right:
        st.markdown("**Fastest movers** (bubble = size of net flow; height = turnover vs usual)")
        pick = pd.concat([ft.nlargest(7, "Net cr"), ft.nsmallest(7, "Net cr")])
        fig2 = go.Figure(go.Scatter(x=pick["Chg %"], y=pick["Surge x"], mode="markers+text", text=pick["Symbol"], textposition="top center", textfont=dict(size=9),
                                    marker=dict(size=np.clip(np.sqrt(pick["Net cr"].abs()) * 3.2, 9, 60), color=[GREEN if v > 0 else RED for v in pick["Net cr"]], opacity=.75,
                                                line=dict(color="#fff", width=1)),
                                    hovertemplate="%{text}<br>Chg %{x:.2f}% · turnover %{y:.1f}x usual<extra></extra>"))
        fig2.update_layout(xaxis_title="Price change %", yaxis_title="Turnover vs usual (x)")
        st.plotly_chart(_dark(fig2, 520), config={"displaylogo": False}, **STRETCH)
    a, b = st.columns(2)
    cols = ["Symbol", "Sector", "Net cr", "Chg %", "Surge x"]
    a.markdown("**Biggest estimated inflows**")
    a.dataframe(ft.nlargest(8, "Net cr")[cols].round(2), hide_index=True, **STRETCH)
    b.markdown("**Biggest estimated outflows**")
    b.dataframe(ft.nsmallest(8, "Net cr")[cols].round(2), hide_index=True, **STRETCH)


# ======================================================================================================================
# 2. Follow the Money (Sankey: market -> sectors -> stocks)
# ======================================================================================================================
def tool_follow_money(B):
    go = _go()
    ft = E.flow_table(B["P"], E.SECTOR_OF, 1)
    s = E.flow_summary(ft)
    sec = E.flow_sectors(ft)
    st.caption(f"Last session ({B['P']['Close'].index[-1]:%d %b %Y}): market → sectors → the stocks that moved most. Green = estimated net buying, red = net selling. Estimates, for learning only.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Buy vs sell pressure", f"{s['buy_stocks']} : {s['sell_stocks']}", help="Stocks with estimated net inflow : net outflow.")
    k2.metric("Sectors in vs out", f"{int((sec['Net'] > 0).sum())} : {int((sec['Net'] < 0).sum())}")
    if len(sec):
        k3.metric("Top inflow sector", sec.iloc[0]["Sector"], f"₹{sec.iloc[0]['Net']:+,.0f} cr")
        k4.metric("Top outflow sector", sec.iloc[-1]["Sector"], f"₹{sec.iloc[-1]['Net']:+,.0f} cr")
    per = st.slider("Stocks shown per sector", 1, 3, 2, key="mt_fm_per")
    labels, colors, src, tgt, val, lcol, idx = ["NSE F&O market"], ["#6366f1"], [], [], [], [], {}
    for _, r in sec.iterrows():
        if abs(r["Net"]) <= 0:
            continue
        idx[r["Sector"]] = len(labels)
        labels.append(f"{r['Sector']}  {r['Net']:+,.0f} cr")
        colors.append(GREEN if r["Net"] >= 0 else RED)
        src.append(0); tgt.append(idx[r["Sector"]]); val.append(abs(float(r["Net"])))
        lcol.append("rgba(34,197,94,.35)" if r["Net"] >= 0 else "rgba(239,68,68,.35)")
    for sector, g in ft[ft["Sector"] != "-"].groupby("Sector"):
        if sector not in idx:
            continue
        sign = 1 if sec.set_index("Sector").loc[sector, "Net"] >= 0 else -1
        pick = g[np.sign(g["Net cr"]) == sign].reindex(g["Net cr"].abs().sort_values(ascending=False).index).dropna(subset=["Net cr"])
        pick = pick[np.sign(pick["Net cr"]) == sign].head(per)
        for _, r in pick.iterrows():
            labels.append(f"{r['Symbol']}  {r['Net cr']:+,.0f} cr")
            colors.append(GREEN if sign > 0 else RED)
            src.append(idx[sector]); tgt.append(len(labels) - 1); val.append(abs(float(r["Net cr"])))
            lcol.append("rgba(34,197,94,.3)" if sign > 0 else "rgba(239,68,68,.3)")
    fig = go.Figure(go.Sankey(arrangement="snap", node=dict(label=labels, color=colors, pad=12, thickness=16), link=dict(source=src, target=tgt, value=val, color=lcol)))
    st.plotly_chart(_dark(fig, 760), config={"displaylogo": False}, **STRETCH)
    st.caption("How to read: the width of a band is the estimated net rupee flow (₹ crore). Sectors are sorted by net flow; the stocks are the biggest contributors in the same direction.")


# ======================================================================================================================
# 3. Market Strength
# ======================================================================================================================
def tool_strength(B):
    go = _go()
    t = E.strength_table(B["P"], B["bench"], E.SECTOR_OF)
    n_b, n_c, n_r = (int((t["Bucket"] == x).sum()) for x in ("Bullish", "Choppy", "Bearish"))
    top, bot = t.iloc[0], t.iloc[-1]
    st.markdown(f"### <span style='color:{GREEN}'>{n_b}</span> stocks are strong and <span style='color:{RED}'>{n_r}</span> are weak.  "
                f"Strongest: **{top['Symbol']}**. Weakest: **{bot['Symbol']}**.", unsafe_allow_html=True)
    st.caption("Every stock gets a trend score 0-100 from price alone: above its 20 / 50 / 200-day average, 50-day above 200-day and rising, RSI and MACD, "
               "beating the Nifty over 3 months, and distance from the 52-week high. 70+ = bullish, 30 or less = bearish.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Bullish (70+)", n_b)
    c2.metric("Choppy", n_c)
    c3.metric("Bearish (30 or less)", n_r)
    srt = t.sort_values("Score").reset_index(drop=True)
    colr = srt["Bucket"].map({"Bullish": GREEN, "Choppy": "#cbd5e1", "Bearish": RED})
    fig = go.Figure(go.Scatter(x=srt.index // 3, y=srt.index % 3, mode="markers", marker=dict(size=11, color=colr, line=dict(color="#0b0e14", width=1)),
                               text=srt["Symbol"], customdata=srt[["Score", "Chg %"]].round(1), hovertemplate="%{text}<br>Score %{customdata[0]} · %{customdata[1]}%<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(_dark(fig, 190), config={"displaylogo": False}, **STRETCH)
    st.caption("← weakest · strongest →")
    sc = E.sector_scores(t)
    if len(sc) >= 6:
        lead, lag = sc.head(3), sc.tail(3).iloc[::-1]
        st.markdown("**Leading:** " + "".join(sector_chip(r.Sector, r.Score, True) for r in lead.itertuples()) +
                    "&nbsp;&nbsp; **Lagging:** " + "".join(sector_chip(r.Sector, r.Score, False) for r in lag.itertuples()), unsafe_allow_html=True)
    a, b = st.columns(2)
    a.markdown("**Strongest 10**")
    a.dataframe(t.head(10)[["Symbol", "Sector", "Score", "Chg %"]].round(2), hide_index=True, **STRETCH)
    b.markdown("**Weakest 10**")
    b.dataframe(t.tail(10).iloc[::-1][["Symbol", "Sector", "Score", "Chg %"]].round(2), hide_index=True, **STRETCH)
    with st.expander("All sectors and every stock"):
        st.dataframe(sc.round(1), hide_index=True, **STRETCH)
        st.dataframe(t.round(2), hide_index=True, **STRETCH)


# ======================================================================================================================
# 4. Breakout Circle
# ======================================================================================================================
def _circle_fig(df, title=""):
    go = _go()
    th = np.linspace(0, 2 * np.pi, 200)
    fig = go.Figure()
    up, dn = th <= np.pi, th >= np.pi
    fig.add_trace(go.Scatter(x=np.cos(th[up]), y=np.sin(th[up]), mode="lines", line=dict(color=GREEN, width=3), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=np.cos(th[dn]), y=np.sin(th[dn]), mode="lines", line=dict(color=RED, width=3), hoverinfo="skip", showlegend=False))
    pos = df["Pos"].fillna(0.5).to_numpy()
    rng = np.array([(zlib.crc32(str(s).encode()) % 1000) / 1000 for s in df["Symbol"]])
    r = np.where(df["State"] == "Above", 1 + np.minimum(0.5, (df["Price"] / df["PrevHigh"] - 1).clip(lower=0) * 25),
                 np.where(df["State"] == "Below", 1 + np.minimum(0.5, (df["PrevLow"] / df["Price"] - 1).clip(lower=0) * 25), np.abs(2 * pos - 1) * 0.9))
    upper = (df["State"] == "Above") | ((df["State"] == "Inside") & (pos >= 0.5))
    ang = np.where(upper, np.radians(15 + rng * 150), np.radians(195 + rng * 150))
    x, y = r * np.cos(ang), r * np.sin(ang)
    col = np.where(df["State"] == "Above", GREEN, np.where(df["State"] == "Below", RED, BLUE))
    heavy = (df["VolX"] >= 1.5).fillna(False).to_numpy()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=np.where(heavy, 13, 7), color=col, opacity=0.85, line=dict(color="#fff", width=np.where(heavy, 1.5, 0))),
                             text=df["Symbol"], customdata=df[["ChgPct", "VolX"]].round(2), showlegend=False,
                             hovertemplate="%{text}<br>%{customdata[0]}% on the day · volume %{customdata[1]}x usual<extra></extra>"))
    for i in np.where(heavy & (df["State"] != "Inside").to_numpy())[0][:14]:
        fig.add_annotation(x=x[i], y=y[i], text=f"<b>{df['Symbol'].iloc[i]}</b> {df['VolX'].iloc[i]:.1f}x", showarrow=True, arrowhead=0, ax=30 if x[i] >= 0 else -30, ay=-18 if y[i] >= 0 else 18,
                           font=dict(size=10, color="#fff"), bgcolor="rgba(15,23,42,.85)", bordercolor=col[i], borderwidth=1)
    fig.add_annotation(x=0, y=0.62, text="Yesterday's high", showarrow=False, font=dict(color=GREEN, size=11))
    fig.add_annotation(x=0, y=-0.62, text="Yesterday's low", showarrow=False, font=dict(color=RED, size=11))
    fig.add_annotation(x=0, y=0, text="Inside yesterday's range", showarrow=False, font=dict(color=GREY, size=11))
    fig.update_xaxes(visible=False, range=[-1.75, 1.75], scaleanchor="y")
    fig.update_yaxes(visible=False, range=[-1.7, 1.7])
    return _dark(fig, 700)


def tool_circle(kind, B):
    ib = intra_bundle(universe(kind))
    use_intra = bool(ib.get("ok")) and len(ib["data"]) >= 10
    if use_intra:
        sample = next(iter(ib["data"].values()))
        today = sample[pd.Index(sample.index.date) == sample.index.date[-1]]
        n = len(today)
        up_to = st.slider("Session time", 1, n, n, format="bar %d", key="mt_circle_t", help="Drag to replay the session bar by bar (15-minute bars).")
        st.caption(f"Session {today.index[-1]:%d %b %Y} · showing up to {today.index[up_to - 1]:%H:%M} · reference = the previous session's high and low")
        df = E.breakout_snapshot(ib["data"], up_to)
    else:
        st.info("15-minute bars are not available right now, so this shows the last daily bar against the day before (no time slider).")
        df = E.breakout_daily(B["P"])
    if df is None or not len(df):
        st.warning("Not enough data to draw the circle.")
        return
    above, below = int((df["State"] == "Above").sum()), int((df["State"] == "Below").sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Crossed the range", f"{int(df['Crossed'].sum())}", f"of {len(df)} stocks", delta_color="off")
    k2.metric("Outside now", f"{above + below}", f"{above} above · {below} below", delta_color="off")
    k3.metric("Heavy volume", int((df["VolX"] >= 1.5).sum()), "1.5x the usual or more", delta_color="off")
    st.plotly_chart(_circle_fig(df), config={"displaylogo": False}, **STRETCH)
    a, b = st.columns(2)
    cols = ["Symbol", "Price", "ChgPct", "VolX"]
    a.markdown(f"**{above} outside ABOVE yesterday's high**")
    a.dataframe(df[df["State"] == "Above"].sort_values("VolX", ascending=False)[cols].round(2), hide_index=True, **STRETCH)
    b.markdown(f"**{below} outside BELOW yesterday's low**")
    b.dataframe(df[df["State"] == "Below"].sort_values("VolX", ascending=False)[cols].round(2), hide_index=True, **STRETCH)
    st.caption("Inside the circle = still within yesterday's range (further from the centre = nearer an edge). Outside = it has broken the range; bigger dots = volume 1.5x the usual for this time. "
               "A break of yesterday's range is a trigger to look at the stock, not a signal by itself: check Stock Verdict and the trend first.")


# ======================================================================================================================
# 5. Stock Verdict  /  6. Stock Radar
# ======================================================================================================================
def get_verdict(sym, B, mode):
    if mode == "Swing":
        d = stock_daily(sym, B)
        if d is None or len(d) < 120:
            return None, "Not enough daily history for this symbol."
        bench = B.get("bench") if B.get("ok") else single_bench()
        v = E.verdict_swing(d, bench, B.get("rs_last"), deliv_row(sym), warn_flags(sym, 5))
        return v, None
    try:
        d15 = QS.fetch(QS.yfs(sym), "15m", "5d")[0]
        n15 = QS.fetch("^NSEI", "15m", "5d")[0]
    except Exception:
        return None, "15-minute data is not available for this symbol right now."
    v = E.verdict_intraday(d15, n15, None, warn_flags(sym, 1))
    return (None, v["error"]) if v.get("error") else (v, None)


def _checks_list(v):
    for c in v["checks"]:
        col = SC[c["status"]]
        st.markdown(f"<div style='padding:7px 0;border-bottom:1px solid rgba(148,163,184,.18)'><span style='color:{col};font-size:1.1rem'>●</span> "
                    f"<b>{c['name']}</b><br><span style='opacity:.85'>{c['text']}</span></div>", unsafe_allow_html=True)


def tool_verdict(B):
    sym = pick_stock("mt_v")
    mode = st.radio("View", ["Swing", "Intraday"], horizontal=True, key="mt_v_mode")
    v, err = get_verdict(sym, B, mode)
    if err:
        st.warning(err)
        return
    st.markdown(f"### {v['label']}")
    st.markdown(f"<span style='color:{GREEN}'>●</span> {v['green']} green &nbsp; <span style='color:{AMBER}'>●</span> {v['amber']} amber &nbsp; "
                f"<span style='color:{RED}'>●</span> {v['red']} red &nbsp;·&nbsp; conviction **{v['conviction']}** &nbsp;·&nbsp; average score **{v['mean']:+.1f}** (−10 to +10)", unsafe_allow_html=True)
    _checks_list(v)
    if mode == "Swing":
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("RSI (daily)", f"{v['rsi']:.0f}")
        m2.metric("Daily swing (ATR)", f"{v['atr_pct']:.1f}%", help="Average true range as % of price.")
        m3.metric("Room up", f"{v['room_up']:.1f}%", help="Distance to the nearest swing high above, else the 52-week high.")
        m4.metric("Room down", f"{v['room_down']:.1f}%", help="Distance to the 50-day average when price is above it.")
        st.caption(f"Close of {v['asof']:%d %b %Y}. Green supports strength, amber is neutral or a caution, red is weakness. Delivery is shown only when the daily NSE job has stored it.")
    else:
        st.caption(f"Latest 15-minute bar. VWAP {v['vwap']:,.2f} · opening range {v['orl']:,.2f}-{v['orh']:,.2f} · yesterday {v['pdl']:,.2f}-{v['pdh']:,.2f}.")
    st.caption("A verdict describes what the chart and volume show. It is not a buy / sell call: it never names an entry, stop or target. " + NOTE)


def tool_radar(B):
    go = _go()
    sym = pick_stock("mt_r")
    v, err = get_verdict(sym, B, "Swing")
    if err:
        st.warning(err)
        return
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"**Where is {sym} strong or weak?**  (centre 0 → edge 100; dashed ring = 50, neutral)")
        names = [c["name"] for c in v["checks"]]
        vals = [50 if c["status"] == "grey" else c["radar"] for c in v["checks"]]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[50] * (len(names) + 1), theta=names + names[:1], mode="lines", line=dict(color=GREY, dash="dash", width=1), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], fill="toself", fillcolor="rgba(59,130,246,.25)", line=dict(color=BLUE, width=2),
                                      marker=dict(size=8, color=[SC[c["status"]] for c in v["checks"]] + [SC[v["checks"][0]["status"]]]), showlegend=False,
                                      hovertemplate="%{theta}: %{r:.0f}<extra></extra>"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], showticklabels=False, gridcolor="#1e293b"), bgcolor="#0b0e14"))
        st.plotly_chart(_dark(fig, 470), config={"displaylogo": False}, **STRETCH)
        best, worst = max(v["checks"], key=lambda c: c["radar"]), min((c for c in v["checks"] if c["status"] != "grey"), key=lambda c: c["radar"])
        st.caption(f"Strongest: {best['name']} ({best['radar']:.0f}) · Weakest: {worst['name']} ({worst['radar']:.0f})")
    with c2:
        st.markdown("**How strong overall?**  (mean of all checks, −10 to +10)")
        g = go.Figure(go.Indicator(mode="gauge+number", value=v["mean"], gauge=dict(axis=dict(range=[-10, 10]), bar=dict(color="#e2e8f0"),
                                   steps=[dict(range=[-10, -3], color="rgba(239,68,68,.55)"), dict(range=[-3, 3], color="rgba(245,158,11,.5)"), dict(range=[3, 10], color="rgba(34,197,94,.55)")])))
        st.plotly_chart(_dark(g, 260), config={"displaylogo": False}, **STRETCH)
        st.markdown(f"**{v['label']}** {v['green']} green · {v['amber']} amber · {v['red']} red.")
        st.markdown("**Do the checks agree?**")
        st.markdown(f"### {v['conviction']}")
        top = max(v["green"], v["red"])
        st.progress(min(1.0, top / max(1, v["green"] + v["amber"] + v["red"])), text=f"{top} of {v['green'] + v['amber'] + v['red']} checks point the same way. Daily RSI {v['rsi']:.0f}.")
    st.markdown(f"**How far does it usually move?**  Daily swing ±{v['atr_pct']:.1f}% · a week ±{v['week_pct']:.1f}%")
    px = v["price"]
    fig2 = go.Figure()
    wk, dy = px * v["week_pct"] / 100, px * v["atr_pct"] / 100
    fig2.add_shape(type="rect", x0=px - wk, x1=px + wk, y0=0.15, y1=0.85, fillcolor="rgba(167,139,250,.18)", line_width=0)
    fig2.add_shape(type="rect", x0=px - dy, x1=px + dy, y0=0.3, y1=0.7, fillcolor="rgba(45,212,191,.28)", line_width=0)
    fig2.add_shape(type="line", x0=px, x1=px, y0=0.1, y1=0.9, line=dict(color="#fff", width=3))
    for lab, val, col in (("Support", v["support"], GREEN), ("Resistance", v["resistance"], RED)):
        if np.isfinite(val):
            fig2.add_shape(type="line", x0=val, x1=val, y0=0.1, y1=0.9, line=dict(color=col, width=2))
            fig2.add_annotation(x=val, y=0.02, text=f"{lab} {val:,.1f}", showarrow=False, font=dict(color=col, size=11))
    fig2.add_annotation(x=px, y=0.97, text=f"Price {px:,.1f}", showarrow=False, font=dict(size=12))
    fig2.update_yaxes(visible=False, range=[0, 1])
    fig2.update_xaxes(range=[px - wk * 1.35, px + wk * 1.35])
    st.plotly_chart(_dark(fig2, 170), config={"displaylogo": False}, **STRETCH)
    st.caption("Teal = a typical day, purple = a typical week (average true range). Support / resistance are the nearest swing low / high. Statistical ranges, not targets. " + NOTE)


# ======================================================================================================================
# 7. Levels
# ======================================================================================================================
def _naive(d):
    d = d.copy()
    idx = pd.DatetimeIndex(d.index)
    d.index = idx.tz_localize(None) if idx.tz is not None else idx
    return d


def tool_levels(B):
    go = _go()
    from plotly.subplots import make_subplots
    sym = pick_stock("mt_l", "SBIN")
    tf = st.radio("Timeframe", ["5m", "15m", "1h", "1D"], index=3, horizontal=True, key="mt_l_tf")
    if tf == "1D":
        d = stock_daily(sym, B)
        d = None if d is None else d.iloc[-170:]
    else:
        try:
            d = E.clean(QS.fetch(QS.yfs(sym), tf)[0])
            d = _naive(d.iloc[-{"5m": 300, "15m": 260, "1h": 200}[tf]:]) if len(d) > 30 else None
        except Exception:
            d = None
    if d is None or len(d) < 30:
        st.warning("Not enough candles for this symbol / timeframe right now.")
        return
    o1, o2, o3, o4 = st.columns(4)
    show_walls = o1.checkbox("Option walls", True, key="mt_l_w")
    show_vp = o2.checkbox("Volume profile", True, key="mt_l_vp")
    show_vwap = o3.checkbox("VWAP", True, key="mt_l_vwap")
    show_av = o4.checkbox("Anchored VWAP", True, key="mt_l_av")
    anchor = st.slider("Anchor candle for the anchored VWAP (default = the lowest low in view)", 0, len(d) - 1, int(np.argmin(d["Low"].to_numpy())), key=f"mt_l_anc_{sym}_{tf}")
    st.caption(f"Anchored from {d.index[anchor]:%d %b %Y %H:%M}" if tf != "1D" else f"Anchored from {d.index[anchor]:%d %b %Y}")
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.87, 0.13], horizontal_spacing=0.004)
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], increasing_line_color=GREEN, decreasing_line_color=RED, name=sym), 1, 1)
    if show_vwap:
        vw = E.session_vwap(d) if tf != "1D" else ((d["High"] + d["Low"] + d["Close"]) / 3 * d["Volume"]).rolling(20).sum() / d["Volume"].rolling(20).sum()
        fig.add_trace(go.Scatter(x=d.index, y=vw, mode="lines", line=dict(color="#f97316", width=1.6), name="VWAP" if tf != "1D" else "20-day VWAP"), 1, 1)
    av = E.anchored_vwap(d, anchor)
    if show_av and len(av):
        fig.add_trace(go.Scatter(x=av.index, y=av, mode="lines", line=dict(color="#facc15", width=2, dash="dash"), name="Anchored VWAP"), 1, 1)
    e, vol, poc = E.volume_profile(d, 40)
    if show_vp:
        mid = (e[:-1] + e[1:]) / 2
        fig.add_trace(go.Bar(x=vol, y=mid, orientation="h", marker_color=["#fbbf24" if abs(m - poc) < (e[1] - e[0]) else "rgba(167,139,250,.55)" for m in mid], name="Volume profile", showlegend=False,
                             hovertemplate="₹%{y:.1f}: %{x:,.0f} shares<extra></extra>"), 1, 2)
    wl = None
    try:
        wt = N.walls_table()
        if len(wt) and "symbol" in wt:
            r = wt[wt["symbol"].astype(str).str.upper() == sym]
            wl = None if r.empty else r.iloc[0]
    except Exception:
        wl = None
    if show_walls and wl is not None:
        for lab, val, col in (("Call wall (resistance)", wl["call_wall"], RED), ("Put wall (support)", wl["put_wall"], GREEN), ("Max pain", wl["max_pain"], PURPLE)):
            fig.add_hline(y=float(val), line=dict(color=col, dash="dot", width=1.5), annotation_text=f"{lab} {val:,.0f}", annotation_position="top left", row=1, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    if tf != "1D":
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")] if tf != "1h" else [dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.0], pattern="hour")], col=1)
    else:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], col=1)
    fig.update_layout(legend=dict(orientation="h", y=1.06), bargap=0)
    left, right = st.columns([3, 1])
    with left:
        st.plotly_chart(_dark(fig, 640), config={"displaylogo": False}, **STRETCH)
    with right:
        st.markdown("**Where do big orders wait?**")
        if wl is not None:
            st.markdown(f"Call wall **{wl['call_wall']:,.0f}** (most call OI: resistance) · Put wall **{wl['put_wall']:,.0f}** (most put OI: support) · Max pain **{wl['max_pain']:,.0f}** · PCR {wl['pcr']:.2f} · expiry {wl['expiry']}")
        else:
            st.caption("No stored option chain for this symbol. Walls exist for F&O stocks and indices once the daily NSE job has run.")
        st.markdown("**Average price paid since the anchor**")
        if len(av):
            st.markdown(f"### ₹{float(av.iloc[-1]):,.1f}")
            gap = (float(d['Close'].iloc[-1]) / float(av.iloc[-1]) - 1) * 100
            st.caption(f"Volume-weighted average since the anchor candle. Price is {abs(gap):.1f}% {'above' if gap >= 0 else 'below'} it. Move the slider to re-anchor.")
        st.markdown("**How much was taken home?**")
        dr = deliv_row(sym)
        if dr:
            st.markdown(f"### {dr['deliv_pct']:.1f}%")
            st.caption(f"Delivery in the last stored session against its average of {dr['avg_deliv']:.1f}%: " + ("above average = more shares bought to keep." if dr["deliv_pct"] > dr["avg_deliv"] else "at or below average."))
        else:
            st.caption("Delivery % needs the daily NSE job (data_store).")
        st.markdown(f"**Busiest price (volume POC):** ₹{poc:,.1f}")
    st.caption("A level is a price where something happened before. It does not say what comes next. VWAP is a session average (intraday) or a 20-day average (daily). " + NOTE)


# ======================================================================================================================
# 8. Risk Ladder
# ======================================================================================================================
KIND_COL = {"Previous day": BLUE, "Pivots": PURPLE, "First 15 minutes": AMBER, "Swing levels": "#14b8a6"}


def tool_ladder(B):
    go = _go()
    sym = pick_stock("mt_k", "SBIN")
    d = stock_daily(sym, B)
    if d is None or len(d) < 40:
        st.warning("Not enough daily history for this symbol.")
        return
    try:
        intra = QS.fetch(QS.yfs(sym), "15m", "5d")[0]
        intra = intra if len(intra) > 10 else None
    except Exception:
        intra = None
    lv = E.ladder(d, intra)
    last = float(d["Close"].iloc[-1])
    left, right = st.columns([3, 2])
    with right:
        st.markdown("**Your trade** (type your own numbers; nothing is suggested)")
        a, b, c = st.columns(3)
        entry = a.number_input("Entry price", min_value=0.0, value=0.0, step=0.5, key="mt_k_e")
        stop = b.number_input("Stop price", min_value=0.0, value=0.0, step=0.5, key="mt_k_s")
        target = c.number_input("Target (optional)", min_value=0.0, value=0.0, step=0.5, key="mt_k_t")
        a, b = st.columns(2)
        cap = a.number_input("Capital ₹", min_value=0.0, value=0.0, step=10000.0, key="mt_k_c")
        mode = b.radio("Risk on this trade", ["% of capital", "₹ amount"], horizontal=True, key="mt_k_m")
        rv = st.number_input("Risk %" if mode == "% of capital" else "Risk ₹", min_value=0.0, value=0.0, step=0.25, key="mt_k_r")
        res = None
        if entry and stop:
            res = E.risk_calc(entry, stop, target or None, cap or None, rv if (mode == "% of capital" and rv) else None, rv if (mode != "% of capital" and rv) else None)
        k1, k2 = st.columns(2)
        k3, k4 = st.columns(2)
        if res and res.get("ok"):
            k1.metric("Risk per share", f"₹{res['risk_per_share']:,.2f}", f"{res['risk_pct_move']:.1f}% of entry", delta_color="off")
            k2.metric("Quantity", f"{res['qty']:,}" if "qty" in res else "-", "needs capital + risk" if "qty" not in res else None, delta_color="off")
            k3.metric("Risk : reward", f"1 : {res['rr']:.2f}" if "rr" in res else "-", res.get("rr_note") if "rr" not in res else None, delta_color="off")
            k4.metric("If the stop is hit", f"-₹{res['loss_if_stop']:,.0f}" if "loss_if_stop" in res else "-", "before charges" if "loss_if_stop" in res else None, delta_color="off")
            if "qty" in res:
                st.caption(f"Position value ₹{res['value']:,.0f}" + (f" · profit at target ₹{res['gain_if_target']:,.0f}" if "gain_if_target" in res else "") + (f" · {res['capped']}" if "capped" in res else "") +
                           f" · a {'long' if res['long'] else 'short'} trade")
        elif res:
            st.warning(res["reason"])
        else:
            for k, lab in zip((k1, k2, k3, k4), ("Risk per share", "Quantity", "Risk : reward", "If the stop is hit")):
                k.metric(lab, "-")
    with left:
        fig = go.Figure()
        prices = [x["price"] for x in lv] + [v for v in (entry, stop, target) if v]
        span = max(prices) - min(prices)
        gap, prev, ys = span * 0.03, None, []
        for x in lv:
            y = x["price"] if prev is None else min(x["price"], prev - gap)
            ys.append(y)
            prev = y
        for x, y in zip(lv, ys):
            col = KIND_COL.get(x["kind"], GREY)
            fig.add_shape(type="line", x0=0.42, x1=0.62, y0=x["price"], y1=x["price"], line=dict(color=col, width=2.5))
            fig.add_shape(type="line", x0=0.38, x1=0.42, y0=y, y1=x["price"], line=dict(color=col, width=1))
            when = f", {x['date']:%d %b}" if x["kind"] == "Swing levels" else ""
            fig.add_annotation(x=0.38, y=y, text=f"{x['label']}{when}  <b>{x['price']:,.2f}</b>", showarrow=False, xanchor="right", font=dict(size=11, color=col))
        fig.add_shape(type="line", x0=0.3, x1=0.7, y0=last, y1=last, line=dict(color="#e2e8f0", width=1.5, dash="dash"))
        fig.add_annotation(x=0.7, y=last, text=f"Last close {last:,.2f}", showarrow=False, xanchor="left", font=dict(size=11, color="#e2e8f0"))
        for lab, val, col in (("Entry", entry, "#38bdf8"), ("Stop", stop, RED), ("Target", target, GREEN)):
            if val:
                fig.add_shape(type="line", x0=0.3, x1=0.78, y0=val, y1=val, line=dict(color=col, width=2.5))
                fig.add_annotation(x=0.78, y=val, text=f"<b>{lab} {val:,.2f}</b>", showarrow=False, xanchor="left", font=dict(size=12, color=col))
        for kind, col in KIND_COL.items():
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=col, width=4), name=kind))
        fig.update_xaxes(visible=False, range=[0, 1])
        pad = span * 0.04
        fig.update_yaxes(range=[min(prices + ys) - pad, max(prices) + pad], title="Price ₹")
        fig.update_layout(legend=dict(orientation="h", y=-0.04))
        st.plotly_chart(_dark(fig, 720), config={"displaylogo": False}, **STRETCH)
    with st.expander("How it is calculated and why"):
        st.markdown("**Risk per share** = distance from your entry to your stop. **Quantity** = the money you accept to lose ÷ that distance, never more than your capital can buy. "
                    "**Risk : reward** = distance to your target ÷ distance to your stop. Levels come from past prices only: the last session's high / low / close, classic pivots from those three prices, "
                    "swing highs / lows (a day whose high or low was not beaten in the 5 sessions either side) and the first 15 minutes when available. "
                    "Charges and slippage are not included. " + NOTE)


# ======================================================================================================================
# 9. VCP
# ======================================================================================================================
@st.cache_data(ttl=900, show_spinner="Scanning every stock for volatility contraction…")
def vcp_bundle(syms):
    B = daily_bundle(syms)
    rows = []
    if not B.get("ok"):
        return rows
    for s in B["P"]["Close"].columns:
        try:
            r = E.vcp_scan(stock_df(B["P"], s))
        except Exception:
            r = None
        if r:
            r["Symbol"] = s
            rows.append(r)
    return rows


def tool_vcp(kind, B):
    go = _go()
    rows = vcp_bundle(universe(kind))
    if not rows:
        st.warning("No stock has enough history for the scan.")
        return
    strong = [r for r in rows if r["strong"]]
    tight = [r for r in strong if r["tightening"]]
    quiet = [r for r in tight if r["tight"]]
    past = [r for r in tight if r["breakout"] is not None]
    st.caption("Volatility Contraction Pattern: a strong stock whose pullbacks keep getting smaller under one pivot (its last swing high) while volume dries up. "
               "The breakout above the pivot, not the shrinking, is what makes it actionable.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("In a strong uptrend", len(strong), f"of {len(rows)} stocks", delta_color="off")
    k2.metric("Tightening", len(tight), "falls getting smaller", delta_color="off")
    k3.metric("Tight and quiet", len(quiet), "last fall 6% or less, volume low", delta_color="off")
    k4.metric("Moved past the pivot", len(past), "in the last 10 sessions", delta_color="off")
    show = st.radio("Show", ["Moved past pivot", "Tight and quiet", "Tightening", "Strong uptrend, any contraction"], horizontal=True, key="mt_vcp_show")
    pool = {"Moved past pivot": past, "Tight and quiet": quiet, "Tightening": tight}.get(show, [r for r in strong if len(r["falls"]) >= 2])
    if not pool:
        st.info("None right now. VCP setups are rare, and an empty list is a valid answer.")
        return
    df = pd.DataFrame([{"Symbol": r["Symbol"], "Sector": E.SECTOR_OF.get(r["Symbol"], "-"), "Status": r["status"], "Falls": " → ".join(f"{f:g}%" for f in r["falls"]), "Pivot": round(r["pivot"], 2),
                        "Close": round(r["close"], 2), "Under pivot %": r["under_pivot"], "Volume vs 50d": r["vol_ratio"],
                        "Past pivot on": r["breakout"].strftime("%d %b") if r["breakout"] is not None else "-"} for r in pool]).sort_values("Under pivot %", key=lambda x: x.abs())
    st.dataframe(df, hide_index=True, **STRETCH)
    sel = st.selectbox("Draw this stock", df["Symbol"].tolist(), key="mt_vcp_sel")
    r = next(x for x in pool if x["Symbol"] == sel)
    d = stock_df(B["P"], sel)
    seg = d.loc[r["base_start"]:]
    pv = E.zigzag(seg["High"].to_numpy(), seg["Low"].to_numpy(), 0.035)
    view = d.iloc[-max(60, len(seg) + 15):]
    fig = go.Figure(go.Scatter(x=view.index, y=view["Close"], mode="lines", line=dict(color=BLUE, width=2), name="Close"))
    fig.add_hline(y=r["pivot"], line=dict(color=GREEN, width=1.5), annotation_text=f"The pivot {r['pivot']:,.1f}: last swing high", annotation_position="top left")
    highs = [p for p in pv if p[2] == "H"]
    lows = [p for p in pv if p[2] == "L"]
    fig.add_trace(go.Scatter(x=[seg.index[p[0]] for p in highs], y=[p[1] for p in highs], mode="markers", marker=dict(color=GREEN, size=8, symbol="triangle-down"), name="Swing highs"))
    for hh, ll, f in zip(highs, lows, r["falls"]):
        fig.add_trace(go.Scatter(x=[seg.index[ll[0]]], y=[ll[1]], mode="markers+text", marker=dict(color=RED, size=9), text=[f"−{f:g}%"], textposition="bottom center", showlegend=False))
        fig.add_shape(type="line", x0=seg.index[hh[0]], x1=seg.index[ll[0]], y0=hh[1], y1=ll[1], line=dict(color="rgba(148,163,184,.6)", dash="dot"))
    fig.update_layout(legend=dict(orientation="h", y=1.08), yaxis_title="Price ₹")
    st.plotly_chart(_dark(fig, 440), config={"displaylogo": False}, **STRETCH)
    st.caption(f"{sel}: falls {' → '.join(f'{f:g}%' for f in r['falls'])}. Closed {abs(r['under_pivot']):.1f}% {'under' if r['under_pivot'] >= 0 else 'above'} its pivot. Volume of the last 5 sessions is {r['vol_ratio']:.2f}x its 50-day average.")
    st.markdown("**Every candidate against its own pivot** (0% = the pivot; selected stock in bold blue)")
    fig2 = go.Figure()
    for x in tight[:80]:
        dd = stock_df(B["P"], x["Symbol"]).iloc[-100:]
        yy = (dd["Close"] / x["pivot"] - 1) * 100
        sel_ = x["Symbol"] == sel
        fig2.add_trace(go.Scatter(x=list(range(-len(dd) + 1, 1)), y=yy, mode="lines", line=dict(color=BLUE if sel_ else "rgba(34,197,94,.35)", width=3 if sel_ else 1), name=x["Symbol"], hovertemplate=f"{x['Symbol']} %{{y:.1f}}%<extra></extra>", showlegend=False))
    fig2.add_hline(y=0, line=dict(color=GREEN, width=1.5))
    fig2.update_layout(xaxis_title="Sessions ago", yaxis_title="% from pivot")
    st.plotly_chart(_dark(fig2, 380), config={"displaylogo": False}, **STRETCH)
    st.caption("Zig-zag swings need a 3.5% reversal. A pattern that looks right is still a setup, not a signal. " + NOTE)


# ======================================================================================================================
# 10. Order Blocks
# ======================================================================================================================
@st.cache_data(ttl=900, show_spinner="Scanning every stock for order blocks…")
def ob_bundle(syms):
    B = daily_bundle(syms)
    out = []
    if not B.get("ok"):
        return out
    for s in B["P"]["Close"].columns:
        d = stock_df(B["P"], s)
        try:
            blocks = E.find_order_blocks(d)
        except Exception:
            continue
        for side in ("bull", "bear"):
            r = E.ob_setup(d, side, blocks)
            if r:
                out.append(dict(Symbol=s, Sector=E.SECTOR_OF.get(s, "-"), **r))
    return out


def tool_ob(kind, B):
    go = _go()
    rows = ob_bundle(universe(kind))
    st.caption("An order block is the last opposite candle before a strong move (2x ATR or more within 3 days): the zone where big orders were likely placed. "
               "Held = price came back, touched the zone and defended it. Untested = price has not come back yet. Zones that were closed through are dropped.")
    nb, nr = sum(1 for r in rows if r["side"] == "bull"), sum(1 for r in rows if r["side"] == "bear")
    a, b, c = st.columns(3)
    side_lab = a.radio("Side", ["Bullish", "Bearish"], horizontal=True, key="mt_ob_side")
    b.metric("Bullish zones", nb)
    c.metric("Bearish zones", nr)
    side = "bull" if side_lab == "Bullish" else "bear"
    f1, f2, f3 = st.columns(3)
    secs = sorted({r["Sector"] for r in rows if r["Sector"] != "-"})
    sec = f1.selectbox("Sector", ["All sectors"] + secs, key="mt_ob_sec")
    minscore = f2.slider("Minimum setup score", 0, 100, 60, key="mt_ob_min")
    held_only = f3.checkbox("Held zones only", False, key="mt_ob_held")
    pool = [r for r in rows if r["side"] == side and r["score"] >= minscore and (sec == "All sectors" or r["Sector"] == sec) and (not held_only or r["status"] == "Held")]
    if not pool:
        st.info("No zone passes these filters.")
        return
    df = pd.DataFrame([{"Symbol": r["Symbol"], "Sector": r["Sector"], "Setup score": r["score"], "Zone": r["status"], "Zone range": f"{r['low']:,.2f} - {r['high']:,.2f}",
                        "Move (x ATR)": r["multiple"], "Checks agree": f"{r['n_checks']}/4", "Price": round(r["price"], 2), "Support": round(r["support"], 2) if np.isfinite(r["support"]) else None,
                        "Resistance": round(r["resistance"], 2) if np.isfinite(r["resistance"]) else None, "30 days": r["spark"]} for r in pool]).sort_values("Setup score", ascending=False)
    st.dataframe(df, hide_index=True, column_config={"Setup score": st.column_config.ProgressColumn("Setup score", min_value=0, max_value=100, format="%d"),
                                                      "30 days": st.column_config.LineChartColumn("30 days")}, **STRETCH)
    sel = st.selectbox("Draw this stock", df["Symbol"].tolist(), key="mt_ob_sel")
    r = next(x for x in pool if x["Symbol"] == sel)
    d = stock_df(B["P"], sel).iloc[-150:]
    fig = go.Figure(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], increasing_line_color=GREEN, decreasing_line_color=RED, name=sel))
    fig.add_shape(type="rect", x0=r["date"], x1=d.index[-1], y0=r["low"], y1=r["high"], fillcolor="rgba(34,197,94,.22)" if side == "bull" else "rgba(239,68,68,.22)", line=dict(width=0))
    for lab, val, col in (("Support", r["support"], GREEN), ("Resistance", r["resistance"], RED)):
        if np.isfinite(val):
            fig.add_hline(y=val, line=dict(color=col, dash="dot", width=1), annotation_text=f"{lab} {val:,.1f}", annotation_position="top left")
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(_dark(fig, 520), config={"displaylogo": False}, **STRETCH)
    names = ["close in the upper part of the day's range" if side == "bull" else "close in the lower part of the day's range", "volume at least normal on a move the right way",
             "price on the right side of the 20-day VWAP", "price on the right side of the 50-day average"]
    st.markdown("**Checks:** " + " · ".join(f"{'✅' if ok else '⬜'} {n}" for ok, n in zip(r["checks"], names)))
    st.caption(f"Zone formed {r['date']:%d %b %Y}, {r['multiple']}x ATR move, {r['age']} sessions old, status {r['status']}. Setup score = zone quality, size of the move, the 4 checks and how close price is to the zone. {NOTE}")


# ======================================================================================================================
# 11. Confluence List  (+ Screen Lab)
# ======================================================================================================================
@st.cache_data(ttl=900, show_spinner="Running the 8 screens on every stock and back-testing them…")
def screens_bundle(syms):
    B = daily_bundle(syms)
    if not B.get("ok"):
        return dict(ok=False)
    P, smap = B["P"], E.SECTOR_OF
    dv = deliv_raw()
    bull, bear = E.screens(P, B["bench"], smap, dv if dv is not None and len(dv) else None)
    rs = E.rs_rating(P["Close"])
    bull0, bear0 = E.screens(P, B["bench"], smap, None)               # price-only versions: what history can test
    return dict(ok=True, bull=E.confluence_latest(P, bull, "bull", rs, smap, 3), bear=E.confluence_latest(P, bear, "bear", rs, smap, 3),
                lab_bull=E.screen_lab(P, B["bench"], bull0), lab_bear=E.screen_lab(P, B["bench"], bear0, side="bear"), days=len(P["Close"]), stocks=P["Close"].shape[1],
                delivery=bool(dv is not None and len(dv)))


def _agree_table(df, n_screens):
    out = df.copy()
    if "Passed" in out:
        out["Passed"] = out["Passed"].apply(lambda x: " · ".join(x) if isinstance(x, (list, tuple)) else x)
    return out, {"Agree": st.column_config.ProgressColumn("Screens agree", min_value=0, max_value=n_screens, format=f"%d of {n_screens}")}


def _lab_block(lab, side_lab, sb):
    if lab is None or not len(lab):
        st.info("No back-test rows.")
        return
    lab = lab.copy()
    lab["Reading"] = lab.apply(E.lab_verdict, axis=1)
    ok = lab[(lab["Signals"] >= 100) & (lab["Edge vs baseline (pts)"] > 0)]
    if len(ok):
        b = ok.sort_values("Edge vs baseline (pts)", ascending=False).iloc[0]
        st.success(f"Best measured setting for {side_lab.lower()} signals: **{b['Screens']} screens, hold {b['Hold']}** → hit-rate {b['Hit-rate %']:.0f}% (all stock-days: {b['Baseline hit %']:.0f}%), "
                   f"average {b['Avg return %']:+.2f}% (all stock-days: {b['Baseline avg %']:+.2f}%) over {int(b['Signals'])} fresh signals. This is a PAST sample, not a promise.")
    else:
        st.warning(f"No setting shows a reliable edge for {side_lab.lower()} signals in this sample (needs 100+ signals and a better average than all stock-days). Treat these lists as a watchlist, not a trigger.")
    st.dataframe(lab, hide_index=True, **STRETCH)
    st.caption(f"Tested on {sb['stocks']} stocks over {sb['days']} sessions (first 260 used as warm-up). Entry = next session's open, exit = close after the hold, 0.2% costs deducted, only the first day a stock reaches the count is used. "
               "Baseline = every stock on every day. Today's stocks only (survivorship bias) and one market phase: results can differ a lot in another phase. Price-only screens are tested; the delivery adjustment applies to today only.")


def tool_confluence(kind, B):
    syms = universe(kind)
    c1, c2 = st.columns(2)
    view = c1.radio("View", ["Swing", "Intraday"], horizontal=True, key="mt_cf_view")
    side_lab = c2.radio("Direction", ["Bullish", "Bearish"], horizontal=True, key="mt_cf_side")
    side = "bull" if side_lab == "Bullish" else "bear"
    if view == "Swing":
        sb = screens_bundle(syms)
        if not sb.get("ok"):
            st.warning("Could not build the screens: daily data is not available.")
            return
        minagree = st.slider("Show stocks where at least this many of the 8 screens agree", 3, 8, 5, key="mt_cf_min")
        df = sb[side]
        df = df[df["Agree"] >= minagree] if len(df) else df
        nb, nr = (len(sb[x][sb[x]["Agree"] >= minagree]) if len(sb[x]) else 0 for x in ("bull", "bear"))
        k1, k2, k3 = st.columns(3)
        k1.metric("Bullish confluence", nb, f"{minagree}+ screens", delta_color="off")
        k2.metric("Bearish confluence", nr, f"{minagree}+ screens", delta_color="off")
        k3.metric("Stocks checked", sb["stocks"])
        names = E.SCREEN_BULL if side == "bull" else E.SCREEN_BEAR
        st.caption("Screens: " + " · ".join(names) + ". " + ("Delivery data is used for today's accumulation / distribution screen." if sb["delivery"] else
                   "No delivery file stored yet: that screen uses money-flow (CMF + OBV) only."))
        if not len(df):
            st.info("No stock has that many screens agreeing today. A short list (or none) is normal.")
        else:
            tbl, cfg = _agree_table(df.drop(columns=["Reading"]), 8)
            st.dataframe(tbl, hide_index=True, column_config=cfg, **STRETCH)
            with st.expander("Plain-English reading of the top 10"):
                for _, r in df.head(10).iterrows():
                    st.markdown(f"**{r['Symbol']}** ({r['Sector']}): {r['Reading']}")
        with st.expander("🧪 Screen Lab: how did these screens do in the past?", expanded=True):
            _lab_block(sb["lab_bull" if side == "bull" else "lab_bear"], side_lab, sb)
    else:
        ib = intra_bundle(syms)
        if not ib.get("ok"):
            st.warning("15-minute data is not available right now.")
            return
        bull, bear, feat = E.intraday_screens(ib["data"], ib["nifty"])
        sc = bull if side == "bull" else bear
        minagree = st.slider("Show stocks where at least this many of the 8 intraday screens agree", 3, 8, 6, key="mt_cf_imin")
        cnt = sc.sum(axis=1)
        rows = [dict(Symbol=s, Sector=E.SECTOR_OF.get(s, "-"), Close=round(float(feat.loc[s, "Close"]), 2), **{"Chg %": round(float(feat.loc[s, "Chg %"]), 2)}, Agree=int(cnt[s]),
                     **{"Vol pace x": round(float(feat.loc[s, "Vol pace"]), 1) if np.isfinite(feat.loc[s, "Vol pace"]) else None}, Passed=" · ".join(c for c in sc.columns if sc.loc[s, c]))
                for s in cnt[cnt >= minagree].sort_values(ascending=False).index]
        st.caption("Latest session on 15-minute bars. " + " · ".join(sc.columns) + ".")
        k1, k2 = st.columns(2)
        k1.metric("Bullish confluence", int((bull.sum(axis=1) >= minagree).sum()))
        k2.metric("Bearish confluence", int((bear.sum(axis=1) >= minagree).sum()))
        if not rows:
            st.info("No stock has that many intraday screens agreeing right now.")
        else:
            st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={"Agree": st.column_config.ProgressColumn("Screens agree", min_value=0, max_value=8, format="%d of 8")}, **STRETCH)
        st.warning("Intraday screens are NOT back-tested here (the Screen Lab covers the swing screens only). Use them to find stocks to look at, and confirm with Stock Verdict (Intraday) and your own stop.")
    st.caption(NOTE)


# ======================================================================================================================
# Page
# ======================================================================================================================
def render():
    _persist_in()
    st.markdown("## 🧰 Market Tools")
    st.caption("Eleven quick tools: where money is flowing, which stocks are strong, what sits at key levels, which setups are tightening or being agreed on by several screens, and how each one has behaved in the past.")
    st.session_state.setdefault("mt_tool", TOOLS[0])
    tool = st.radio("Tool", TOOLS, horizontal=True, key="mt_tool", label_visibility="collapsed")
    u1, u2 = st.columns([3, 1])
    st.session_state.setdefault("mt_universe", "F&O stocks")
    kind = u1.radio("Universe", ["F&O stocks", "F&O + every stock in this app"], horizontal=True, key="mt_universe")
    if u2.button("🔄 Refresh data", key="mt_refresh"):
        for fn in (daily_bundle, intra_bundle, vcp_bundle, ob_bundle, screens_bundle, deliv_raw):
            try:
                fn.clear()
            except Exception:
                pass
    _persist_out()
    needs_universe = TOOLS.index(tool) not in (4, 5, 6, 7)          # Verdict, Radar, Levels, Risk Ladder work on one stock
    B = get_daily(kind)
    if not B.get("ok"):
        if needs_universe:
            st.error(f"Could not download the universe ({B.get('src', 'no data')}). Check the internet / Yahoo and press Refresh data. Single-stock tools (Verdict, Radar, Levels, Risk Ladder) still work.")
            return
        B = dict(ok=False, bench=single_bench(), rs_last=None)
    else:
        status_line(B)
    if tool == TOOLS[0]:
        tool_money_flow(B)
    elif tool == TOOLS[1]:
        tool_follow_money(B)
    elif tool == TOOLS[2]:
        tool_strength(B)
    elif tool == TOOLS[3]:
        tool_circle(kind, B)
    elif tool == TOOLS[4]:
        tool_verdict(B)
    elif tool == TOOLS[5]:
        tool_radar(B)
    elif tool == TOOLS[6]:
        tool_levels(B)
    elif tool == TOOLS[7]:
        tool_ladder(B)
    elif tool == TOOLS[8]:
        tool_vcp(kind, B)
    elif tool == TOOLS[9]:
        tool_ob(kind, B)
    else:
        tool_confluence(kind, B)
