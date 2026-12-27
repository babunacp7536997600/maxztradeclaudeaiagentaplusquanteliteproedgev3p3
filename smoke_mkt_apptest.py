"""
Runs the Market Tools page with the REAL Streamlit runtime (AppTest) against a fake Yahoo (daily + 15-minute bulk downloads, single-symbol
history) and clicks through all 11 tools and their controls.  Fails on any exception or error shown in the app.
Run:  python tests/smoke_mkt_apptest.py
"""
import hashlib
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import pandas as pd
import yfinance as yf

import synth_mkt as S

VCP_SYM = "HDFCBANK"


def _seed(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 100000


class FakeTicker:
    def __init__(self, sym):
        self.sym, self.info = sym, {}

    def history(self, period="1y", interval="1d", auto_adjust=False, **kw):
        return _hist(self.sym, interval)


def _hist(sym, interval):
    if sym.startswith("ZZZ"):
        return pd.DataFrame()
    base = sym.replace(".NS", "")
    if interval in ("1d", "1wk", "1mo"):
        if sym.startswith("^"):
            return S.bench(seed=_seed(sym))
        return S.stock(_seed(sym), kind="vcp" if base == VCP_SYM else None, drift=0.0006 if _seed(sym) % 3 == 0 else 0.0001)
    return S.intraday(_seed(sym), days=8, trend=0.0008 if _seed(sym) % 2 else -0.0008, base=100 + _seed(sym) % 900)


def fake_download(tickers, period="1y", interval="1d", group_by="ticker", auto_adjust=False, threads=True, progress=False, **kw):
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    frames = {t: _hist(t, interval) for t in tickers if not t.startswith("ZZZ")}
    return pd.concat(frames, axis=1)


def install_fakes():
    import data as D
    import quant_screener as QS
    import requests
    yf.Ticker = FakeTicker
    yf.download = fake_download
    QS.CD = tempfile.mkdtemp(prefix="qs_mkt_")
    D._mf_search_raw = lambda q: []
    import nse_data as N
    N.delivery_table = lambda: pd.DataFrame([dict(symbol=x, deliv_pct=58.0, avg_deliv=42.0, ratio=1.38, chg_pct=1.2, read="Accumulation (high delivery on up-day)") for x in ("RELIANCE", "SBIN", "HDFCBANK", "TCS")])
    N.walls_table = lambda: pd.DataFrame([dict(symbol="SBIN", expiry="2026-12-31", call_wall=150.0, call_oi=1e6, put_wall=90.0, put_oi=9e5, max_pain=120.0, pcr=0.9)])

    def boom(*a, **k):
        raise requests.ConnectionError("offline test")
    requests.get = boom


def app():
    import os as _o
    import sys as _s
    _s.path.insert(0, _o.environ["MKT_ROOT"])
    _s.path.insert(0, _o.path.join(_o.environ["MKT_ROOT"], "tests"))
    import smoke_mkt_apptest as T
    T.install_fakes()
    import mkt_ui
    mkt_ui.render()


def main():
    from streamlit.testing.v1 import AppTest
    os.environ["MKT_ROOT"] = ROOT
    at = AppTest.from_function(app, default_timeout=240).run()
    errs = lambda: [e.value for e in at.exception]
    assert not errs(), errs()
    import mkt_ui
    done = []

    def go(tool, expect_charts=1, expect_tables=0):
        at.radio(key="mt_tool").set_value(tool).run()
        assert not errs(), (tool, errs())
        bad = [e.value for e in at.error]
        assert not bad, (tool, bad)
        ch, df = len(at.get("plotly_chart")), len(at.dataframe)
        assert ch >= expect_charts, (tool, "charts", ch)
        assert df >= expect_tables, (tool, "tables", df)
        done.append(tool)
        print(f"  ok: {tool:24s} charts={ch} tables={df} metrics={len(at.metric)}")

    T = mkt_ui.TOOLS
    go(T[0], 2, 2)                                   # Money Flow
    at.radio(key="mt_flow_win").set_value("5 days").run(); assert not errs(), errs()
    at.radio(key="mt_flow_win").set_value("1 month").run(); assert not errs(), errs()
    go(T[1], 1)                                      # Follow the Money
    at.slider(key="mt_fm_per").set_value(3).run(); assert not errs(), errs()
    go(T[2], 1, 4)                                   # Market Strength
    go(T[3], 1, 2)                                   # Breakout Circle (15m)
    at.slider(key="mt_circle_t").set_value(5).run(); assert not errs(), errs()
    go(T[4], 0)                                      # Stock Verdict
    assert len(at.markdown) > 8
    assert any("Delivery 58%" in m.value for m in at.markdown), "delivery check should use the stored delivery data"
    at.radio(key="mt_v_mode").set_value("Intraday").run(); assert not errs(), errs()
    assert not [w for w in at.warning], [w.value for w in at.warning]
    at.radio(key="mt_v_mode").set_value("Swing").run()
    at.text_input(key="mt_v_txt").set_value("ZZZNONE").run()
    assert any("Not enough daily history" in w.value for w in at.warning), "unknown symbol should give a friendly warning"
    at.text_input(key="mt_v_txt").set_value("").run()
    go(T[5], 3)                                      # Stock Radar
    go(T[6], 1)                                      # Levels
    assert any("Call wall" in m.value for m in at.markdown), "SBIN option walls should be shown"
    for tf in ("5m", "15m", "1h"):
        at.radio(key="mt_l_tf").set_value(tf).run(); assert not errs(), (tf, errs())
        assert len(at.get("plotly_chart")) >= 1, tf
    at.radio(key="mt_l_tf").set_value("1D").run()
    go(T[7], 1)                                      # Risk Ladder
    at.number_input(key="mt_k_e").set_value(500.0).run()
    at.number_input(key="mt_k_s").set_value(480.0).run()
    at.number_input(key="mt_k_t").set_value(560.0).run()
    at.number_input(key="mt_k_c").set_value(1000000.0).run()
    at.number_input(key="mt_k_r").set_value(1.0).run()
    assert not errs(), errs()
    vals = {m.label: m.value for m in at.metric}
    assert vals.get("Quantity") == "500", vals
    assert vals.get("Risk : reward") == "1 : 3.00", vals
    assert "10,000" in vals.get("If the stop is hit", ""), vals
    go(T[8], 0)                                      # VCP
    assert any(m.label == "In a strong uptrend" for m in at.metric)
    for opt in ("Tight and quiet", "Tightening", "Strong uptrend, any contraction", "Moved past pivot"):
        at.radio(key="mt_vcp_show").set_value(opt).run(); assert not errs(), (opt, errs())
    at.radio(key="mt_vcp_show").set_value("Tightening").run()
    assert VCP_SYM in list(at.dataframe[0].value["Symbol"]), "the designed VCP stock should be listed as tightening"
    at.radio(key="mt_vcp_show").set_value("Strong uptrend, any contraction").run()
    print("   vcp candidates table rows:", [len(d.value) for d in at.dataframe][:1], "| charts:", len(at.get("plotly_chart")))
    go(T[9], 0)                                      # Order Blocks
    at.slider(key="mt_ob_min").set_value(0).run(); assert not errs(), errs()
    print("   order-block rows:", [len(d.value) for d in at.dataframe][:1], "| charts:", len(at.get("plotly_chart")))
    for sd in ("Bearish", "Bullish"):
        at.radio(key="mt_ob_side").set_value(sd).run(); assert not errs(), (sd, errs())
    go(T[10], 0, 1)                                  # Confluence List
    at.slider(key="mt_cf_min").set_value(3).run(); assert not errs(), errs()
    print("   confluence rows:", [len(d.value) for d in at.dataframe][:2])
    at.radio(key="mt_cf_side").set_value("Bearish").run(); assert not errs(), errs()
    at.radio(key="mt_cf_view").set_value("Intraday").run(); assert not errs(), errs()
    at.slider(key="mt_cf_imin").set_value(3).run(); assert not errs(), errs()
    at.radio(key="mt_cf_side").set_value("Bullish").run(); assert not errs(), errs()
    at.radio(key="mt_universe").set_value("F&O + every stock in this app").run(); assert not errs(), errs()
    print(f"\nALL MARKET TOOLS UI CHECKS PASSED ({len(done)} tools)")


if __name__ == "__main__":
    main()
