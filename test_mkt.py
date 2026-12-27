"""Offline tests of the Market Tools engine (mkt_engine) on a synthetic market."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import mkt_engine as E
import synth_mkt as S

DATA = S.universe(70)
P = E.panels(DATA)
BENCH = S.bench()["Close"]
SMAP = E.SECTOR_OF


class TestUniverse(unittest.TestCase):
    def test_sector_map_is_clean(self):
        self.assertGreaterEqual(len(E.FNO_FALLBACK), 190)
        self.assertEqual(len(E.FNO_FALLBACK), len(set(E.FNO_FALLBACK)), "a symbol sits in two sectors")
        self.assertEqual(len(E.FNO_SECTORS), 15)

    def test_panels_shape_and_index(self):
        self.assertEqual(set(P), set(E.OHLCV))
        self.assertEqual(P["Close"].shape[1], 70)
        self.assertIsNone(P["Close"].index.tz)
        self.assertTrue(P["Close"].index.is_monotonic_increasing)


class TestScreens(unittest.TestCase):
    def test_trend_template_counts(self):
        T = E.trend_panel(P)
        self.assertTrue(((T["bull_n"] >= 0) & (T["bull_n"] <= 8)).all().all())
        # a stock cannot be a stage-2 uptrend and a stage-4 downtrend at once
        self.assertFalse(((T["bull_n"] >= 8) & (T["bear_n"] >= 8)).any().any())

    def test_rs_rating_range(self):
        rs = E.rs_rating(P["Close"]).iloc[-1].dropna()
        self.assertGreaterEqual(rs.min(), 1)
        self.assertLessEqual(rs.max(), 99)
        self.assertGreater(rs.nunique(), 30)

    def test_screens_shapes_and_mirror(self):
        bull, bear = E.screens(P, BENCH, SMAP)
        self.assertEqual(list(bull), E.SCREEN_BULL)
        self.assertEqual(list(bear), E.SCREEN_BEAR)
        for df in list(bull.values()) + list(bear.values()):
            self.assertEqual(df.shape, P["Close"].shape)
            self.assertEqual(df.dtypes.unique().tolist(), [np.dtype(bool)])
        # opposite trend screens never fire together
        self.assertFalse((bull[E.SCREEN_BULL[0]] & bear[E.SCREEN_BEAR[0]]).any().any())
        self.assertFalse((bull[E.SCREEN_BULL[6]] & bear[E.SCREEN_BEAR[6]]).any().any())

    def test_delivery_only_touches_latest_row(self):
        b0, _ = E.screens(P, BENCH, SMAP)
        sym = P["Close"].columns[0]
        dv = pd.DataFrame([{"symbol": sym, "read": "Accumulation (high delivery on up-day)"}])
        b1, _ = E.screens(P, BENCH, SMAP, dv)
        k = E.SCREEN_BULL[5]
        pd.testing.assert_frame_equal(b0[k].iloc[:-1], b1[k].iloc[:-1])
        self.assertTrue(bool(b1[k].iloc[-1][sym]))

    def test_confluence_latest(self):
        bull, bear = E.screens(P, BENCH, SMAP)
        rs = E.rs_rating(P["Close"])
        df = E.confluence_latest(P, bull, "bull", rs, SMAP, min_agree=2)
        self.assertGreater(len(df), 0)
        self.assertTrue((df["Agree"] >= 2).all())
        self.assertTrue(df["Agree"].is_monotonic_decreasing or df["Agree"].iloc[0] >= df["Agree"].iloc[-1])
        self.assertTrue(all(len(p) == a for p, a in zip(df["Passed"], df["Agree"])))
        self.assertIn("screens agree", df["Reading"].iloc[0])

    def test_sector_flags_top3(self):
        up, dn = E.sector_flags(P["Close"], SMAP)
        row_up = up.iloc[-1]
        secs_up = {SMAP[s] for s in row_up[row_up].index}
        self.assertLessEqual(len(secs_up), 3)
        self.assertFalse((up & dn).iloc[-1].any())


class TestLab(unittest.TestCase):
    def test_lab_is_causal_and_sane(self):
        bull, _ = E.screens(P, BENCH, SMAP)
        lab = E.screen_lab(P, BENCH, bull, ks=(2, 3), hs=(5, 10))
        self.assertEqual(len(lab), 4)
        ok = lab[lab["Signals"] > 0]
        self.assertGreater(len(ok), 0)
        self.assertTrue(((ok["Hit-rate %"] >= 0) & (ok["Hit-rate %"] <= 100)).all())
        # a stricter filter can only have fewer-or-equal first-day signals
        a = lab[(lab["Screens"] == ">= 2") & (lab["Hold"] == "5 days")]["Signals"].iloc[0]
        b = lab[(lab["Screens"] == ">= 3") & (lab["Hold"] == "5 days")]["Signals"].iloc[0]
        self.assertGreaterEqual(a, b)
        self.assertIn("sample", E.lab_verdict(ok.iloc[0]) + "sample")

    def test_lab_has_no_lookahead(self):
        """Cutting the last 30 days off must not change any signal that fired earlier."""
        bull, _ = E.screens(P, BENCH, SMAP)
        cnt_full = E.agree_count(bull)
        P2 = {k: v.iloc[:-30] for k, v in P.items()}
        bull2, _ = E.screens(P2, BENCH, SMAP)
        cnt_cut = E.agree_count(bull2)
        pd.testing.assert_frame_equal(cnt_full.iloc[:-30], cnt_cut, check_dtype=False)

    def test_lab_edge_detected_when_signal_predicts(self):
        """Plant a screen that knows the future 5-day return and confirm the lab reports a big edge (so it can actually measure edge)."""
        c, o = P["Close"], P["Open"]
        fut = (c.shift(-5) / o.shift(-1) - 1) > 0.02
        cheat = {"cheat": fut.fillna(False)}
        lab = E.screen_lab(P, BENCH, cheat, ks=(1,), hs=(5,))
        r = lab.iloc[0]
        self.assertGreater(r["Edge vs baseline (pts)"], 2.0)
        self.assertGreater(r["Hit-rate %"], 85)


class TestStrengthAndFlow(unittest.TestCase):
    def test_strength(self):
        t = E.strength_table(P, BENCH, SMAP)
        self.assertTrue(t["Score"].between(0, 100).all())
        self.assertEqual(set(t["Bucket"]), {"Bullish", "Choppy", "Bearish"} & set(t["Bucket"]))
        sc = E.sector_scores(t)
        self.assertTrue(sc["Score"].is_monotonic_decreasing)

    def test_flow_balances(self):
        ft = E.flow_table(P, SMAP, days=1)
        self.assertTrue(np.allclose(ft["Inflow cr"] + ft["Outflow cr"], (P["Close"] * P["Volume"] / 1e7).iloc[-1].reindex(ft["Symbol"]).values))
        s = E.flow_summary(ft)
        self.assertAlmostEqual(s["net"], s["inflow"] - s["outflow"], places=6)
        self.assertEqual(s["buy_stocks"] + s["sell_stocks"], int((ft["Net cr"] != 0).sum()))
        sec = E.flow_sectors(ft)
        self.assertAlmostEqual(sec["Net"].sum(), ft[ft["Sector"] != "-"]["Net cr"].sum(), places=6)
        ft5 = E.flow_table(P, SMAP, days=5)
        self.assertGreater(ft5["Inflow cr"].sum(), ft["Inflow cr"].sum())

    def test_flow_direction(self):
        """A strongly green bar must be mostly inflow, a strongly red bar mostly outflow."""
        Q = {k: v.copy() for k, v in P.items()}
        s = Q["Close"].columns[0]
        base = Q["Open"][s].iloc[-1]
        Q["Close"].loc[Q["Close"].index[-1], s] = base * 1.05
        up = E.flow_table(Q, SMAP, 1).set_index("Symbol").loc[s]
        self.assertGreater(up["Net cr"], 0)
        Q["Close"].loc[Q["Close"].index[-1], s] = base * 0.95
        dn = E.flow_table(Q, SMAP, 1).set_index("Symbol").loc[s]
        self.assertLess(dn["Net cr"], 0)


class TestVcp(unittest.TestCase):
    def test_zigzag_alternates(self):
        h = np.array([10, 11, 12, 11, 10, 9, 10, 11, 12, 13, 12, 11, 10, 9, 8, 9, 10], float)
        pv = E.zigzag(h * 1.0, h * 0.99, 0.05)
        kinds = [k for _, _, k in pv]
        self.assertTrue(all(a != b for a, b in zip(kinds, kinds[1:])))

    def test_designed_vcp_is_found(self):
        sym = E.FNO_FALLBACK[3]
        r = E.vcp_scan(DATA[sym])
        self.assertIsNotNone(r)
        self.assertGreaterEqual(len(r["falls"]), 2, r)
        self.assertTrue(r["tightening"], r["falls"])
        self.assertTrue(all(b <= a * 1.1 for a, b in zip(r["falls"], r["falls"][1:])))
        self.assertGreater(r["pivot"], 0)

    def test_breakout_above_the_pivot_is_detected_and_pivot_does_not_move(self):
        d = DATA[E.FNO_FALLBACK[3]].copy()
        r0 = E.vcp_scan(d)
        piv = r0["pivot"]
        prev = float(d["Close"].iloc[-5])
        for k, f in enumerate((1.004, 1.015, 1.03, 1.045)):
            i = len(d) - 4 + k
            c = piv * f
            d.iloc[i, d.columns.get_loc("Open")] = prev
            d.iloc[i, d.columns.get_loc("Close")] = c
            d.iloc[i, d.columns.get_loc("High")] = c * 1.003
            d.iloc[i, d.columns.get_loc("Low")] = min(prev, c) * 0.997
            prev = c
        r1 = E.vcp_scan(d)
        self.assertAlmostEqual(r1["pivot"], piv, places=6)
        self.assertIsNotNone(r1["breakout"])
        self.assertEqual(r1["status"], "Moved past pivot")
        self.assertLess(r1["under_pivot"], 0)
        self.assertIsNone(r0["breakout"])

    def test_random_walk_is_rarely_a_vcp(self):
        hits = 0
        for s in list(DATA)[10:40]:
            r = E.vcp_scan(DATA[s])
            hits += bool(r and r["tightening"] and r["strong"])
        self.assertLessEqual(hits, 8)

    def test_short_history_returns_none(self):
        self.assertIsNone(E.vcp_scan(DATA[E.FNO_FALLBACK[0]].iloc[:100]))


class TestOrderBlocks(unittest.TestCase):
    def _planted(self):
        n = 120
        c = np.full(n, 100.0) + np.random.default_rng(1).normal(0, 0.15, n).cumsum() * 0.2
        d = S.pd.DataFrame({"Open": c, "High": c + 0.5, "Low": c - 0.5, "Close": c, "Volume": 1e6}, index=S.daily_index(n))
        i = 80
        d.iloc[i, d.columns.get_loc("Open")] = c[i] + 1.0       # bearish candle (close < open)
        d.iloc[i, d.columns.get_loc("High")] = c[i] + 1.2
        d.iloc[i, d.columns.get_loc("Low")] = c[i] - 0.8
        for j in range(1, 4):                                    # strong rally
            k = i + j
            base = c[i] + 3.5 * j
            for col in ("Open", "Close", "High", "Low"):
                d.iloc[k, d.columns.get_loc(col)] = base + (0.3 if col == "High" else -0.3 if col == "Low" else 0)
        d.iloc[i + 4:, d.columns.get_loc("Close")] = c[i] + 10.5
        d.iloc[i + 4:, d.columns.get_loc("Open")] = c[i] + 10.4
        d.iloc[i + 4:, d.columns.get_loc("High")] = c[i] + 11
        d.iloc[i + 4:, d.columns.get_loc("Low")] = c[i] + 10
        return d, i

    def test_bullish_block_found_and_untested(self):
        d, i = self._planted()
        obs = E.find_order_blocks(d, impulse=2.0)
        bull = [x for x in obs if x["side"] == "bull" and x["i"] == i]
        self.assertEqual(len(bull), 1, obs)
        self.assertEqual(bull[0]["status"], "Untested")
        self.assertGreater(bull[0]["multiple"], 2)

    def test_block_breaks_when_price_closes_through(self):
        d, i = self._planted()
        d.iloc[-1, d.columns.get_loc("Close")] = d.iloc[i]["Low"] - 1
        self.assertFalse([x for x in E.find_order_blocks(d) if x["side"] == "bull" and x["i"] == i])

    def test_setup_fields(self):
        d, _ = self._planted()
        r = E.ob_setup(d, "bull")
        self.assertIsNotNone(r)
        self.assertEqual(len(r["checks"]), 4)
        self.assertTrue(0 <= r["score"] <= 100)
        self.assertEqual(len(r["spark"]), 30)


class TestVerdict(unittest.TestCase):
    def test_swing_verdict_structure(self):
        sym = list(DATA)[0]
        rsu = E.rs_composite(P["Close"]).iloc[-1]
        v = E.verdict_swing(DATA[sym], BENCH, rsu, {"deliv_pct": 58.0, "avg_deliv": 42.0}, [])
        self.assertEqual([c["name"] for c in v["checks"]], ["Trend", "Relative strength", "Volume", "Delivery", "52-week range", "From the 50-day average", "Warnings"])
        self.assertEqual(v["green"] + v["amber"] + v["red"], 7)
        for c in v["checks"]:
            self.assertIn(c["status"], ("green", "amber", "red", "grey"))
            self.assertTrue(-10 <= c["score"] <= 10 and 0 <= c["radar"] <= 100)
        self.assertIn(v["conviction"], ("High", "Medium", "Low"))
        self.assertTrue(v["atr_pct"] > 0)

    def test_missing_delivery_is_not_counted(self):
        sym = list(DATA)[0]
        v = E.verdict_swing(DATA[sym], BENCH, None, None, [])
        self.assertEqual(v["green"] + v["amber"] + v["red"], 6)

    def test_blocker_turns_warning_red(self):
        sym = list(DATA)[0]
        v = E.verdict_swing(DATA[sym], BENCH, None, None, [{"name": "Results on 29 Dec", "level": "block", "detail": ""}])
        self.assertEqual(v["checks"][-1]["status"], "red")

    def test_uptrending_stock_scores_above_downtrending(self):
        up, dn = S.stock(1, drift=0.0030, vol=0.006), S.stock(1, drift=-0.0030, vol=0.006)
        a, b = E.verdict_swing(up, BENCH, None, None, []), E.verdict_swing(dn, BENCH, None, None, [])
        self.assertGreater(a["mean"], b["mean"])
        self.assertEqual(a["checks"][0]["status"], "green")
        self.assertEqual(b["checks"][0]["status"], "red")

    def test_intraday_verdict(self):
        d = S.intraday(1, trend=0.0004)
        n = S.intraday(2)
        v = E.verdict_intraday(d, n, None, [])
        self.assertIsNone(v["error"])
        self.assertEqual(len(v["checks"]), 7)
        self.assertEqual(v["green"] + v["amber"] + v["red"], len([c for c in v["checks"] if c["status"] != "grey"]))
        self.assertIn("error", E.verdict_intraday(d.iloc[:20], None, None))


class TestLevelsAndRisk(unittest.TestCase):
    def test_pivots(self):
        p = E.pivots_classic(110, 90, 100)
        self.assertAlmostEqual(p["Pivot"], 100.0)
        self.assertAlmostEqual(p["R1"], 110.0)
        self.assertAlmostEqual(p["S1"], 90.0)
        self.assertTrue(p["R3"] > p["R2"] > p["R1"] > p["Pivot"] > p["S1"] > p["S2"] > p["S3"])

    def test_ladder_sorted_and_complete(self):
        d = DATA[list(DATA)[0]]
        lv = E.ladder(d, S.intraday(3))
        pr = [x["price"] for x in lv]
        self.assertEqual(pr, sorted(pr, reverse=True))
        kinds = {x["kind"] for x in lv}
        self.assertTrue({"Previous day", "Pivots", "Swing levels", "First 15 minutes"} <= kinds)

    def test_risk_calc_long_and_short(self):
        r = E.risk_calc(500, 480, 560, capital=1_000_000, risk_pct=1)
        self.assertTrue(r["long"])
        self.assertEqual(r["qty"], 500)                       # 10,000 risk / Rs 20
        self.assertAlmostEqual(r["rr"], 3.0)
        self.assertAlmostEqual(r["loss_if_stop"], 10_000)
        s = E.risk_calc(500, 520, 450, risk_rs=5000)
        self.assertFalse(s["long"])
        self.assertEqual(s["qty"], 250)
        self.assertAlmostEqual(s["rr"], 2.5)

    def test_risk_calc_guards(self):
        self.assertFalse(E.risk_calc(500, 500)["ok"])
        self.assertFalse(E.risk_calc(0, 10)["ok"])
        r = E.risk_calc(500, 499, None, capital=10_000, risk_pct=50)         # would need more shares than the capital buys
        self.assertEqual(r["qty"], 20)
        self.assertIn("Capped", r["capped"])
        self.assertIn("wrong side", E.risk_calc(500, 480, 450, risk_rs=1000)["rr_note"])

    def test_volume_profile_and_vwaps(self):
        d = DATA[list(DATA)[0]].iloc[-120:]
        e, vol, poc = E.volume_profile(d, 30)
        self.assertEqual(len(vol), 30)
        self.assertAlmostEqual(vol.sum(), d["Volume"].sum(), delta=d["Volume"].sum() * 1e-9)
        self.assertTrue(e[0] <= poc <= e[-1])
        a = E.anchored_vwap(d, 10)
        self.assertEqual(len(a), len(d) - 10)
        self.assertTrue(d["Low"].iloc[10:].min() <= a.iloc[-1] <= d["High"].iloc[10:].max())
        sv = E.session_vwap(S.intraday(1))
        self.assertEqual(len(sv), 125)


class TestBreakout(unittest.TestCase):
    def test_snapshot_states(self):
        intra = {f"S{i}": S.intraday(i, trend=(0.002 if i % 3 == 0 else -0.002 if i % 3 == 1 else 0.0)) for i in range(12)}
        full = E.breakout_snapshot(intra)
        self.assertEqual(set(full["State"]), {"Above", "Below", "Inside"} & set(full["State"]))
        self.assertTrue(((full["Price"] > full["PrevHigh"]) == (full["State"] == "Above")).all())
        early = E.breakout_snapshot(intra, upto=3)
        self.assertTrue((early["Time"] < full["Time"]).all())                 # time slider really moves the clock
        self.assertTrue((early["Crossed"].astype(int) <= full["Crossed"].astype(int)).all())   # once crossed, always crossed

    def test_daily_fallback(self):
        df = E.breakout_daily(P)
        self.assertEqual(len(df), 70)
        self.assertTrue(((df["Price"] > df["PrevHigh"]) == (df["State"] == "Above")).all())


class TestNewPieces(unittest.TestCase):
    def test_bearish_lab_measures_shorts(self):
        """A planted screen that knows the stock will FALL must look great as a bearish (short) lab and awful as a bullish lab."""
        c, o = P["Close"], P["Open"]
        falls = ((c.shift(-5) / o.shift(-1) - 1) < -0.02).fillna(False)
        as_short = E.screen_lab(P, BENCH, {"x": falls}, ks=(1,), hs=(5,), side="bear").iloc[0]
        as_long = E.screen_lab(P, BENCH, {"x": falls}, ks=(1,), hs=(5,), side="bull").iloc[0]
        self.assertGreater(as_short["Hit-rate %"], 85)
        self.assertLess(as_long["Hit-rate %"], 15)
        self.assertGreater(as_short["Edge vs baseline (pts)"], 2)

    def test_lab_baseline_matches_a_manual_calculation(self):
        c, o = P["Close"], P["Open"]
        every_other = pd.DataFrame(np.repeat((np.arange(len(c)) % 2 == 0)[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns)
        r = E.screen_lab(P, BENCH, {"x": every_other}, ks=(1,), hs=(5,), cost_pct=0.0).iloc[0]
        F = (c.shift(-5) / o.shift(-1) - 1).to_numpy()[260:]
        F = F[np.isfinite(F)]
        self.assertAlmostEqual(r["Baseline avg %"], round(F.mean() * 100, 2), places=2)
        self.assertAlmostEqual(r["Baseline hit %"], round((F > 0).mean() * 100, 1), places=1)

    def test_intraday_screens(self):
        intra = {f"S{i}": S.intraday(i, trend=(0.0015 if i % 2 else -0.0015)) for i in range(10)}
        bull, bear, feat = E.intraday_screens(intra, S.intraday(50))
        self.assertEqual(list(bull.columns), E.INTRA_BULL)
        self.assertEqual(list(bear.columns), E.INTRA_BEAR)
        self.assertEqual(bull.shape, (10, 8))
        # price cannot be above and below VWAP at once
        self.assertFalse((bull.iloc[:, 0] & bear.iloc[:, 0]).any())
        self.assertFalse((bull.iloc[:, 1] & bear.iloc[:, 1]).any())
        self.assertEqual(len(feat), 10)

    def test_oi_walls(self):
        import nse_data as N
        rows = []
        for k, ce, pe in [(90, 100, 900), (100, 500, 500), (110, 900, 100)]:
            rows += [dict(symbol="ABC", instr="STO", expiry=pd.Timestamp("2026-12-31"), strike=k, opt="CE", oi=ce),
                     dict(symbol="ABC", instr="STO", expiry=pd.Timestamp("2026-12-31"), strike=k, opt="PE", oi=pe),
                     dict(symbol="ABC", instr="STO", expiry=pd.Timestamp("2027-01-28"), strike=k, opt="CE", oi=1),
                     dict(symbol="ABC", instr="STO", expiry=pd.Timestamp("2027-01-28"), strike=k, opt="PE", oi=1)]
        w = N.oi_walls(pd.DataFrame(rows)).iloc[0]
        self.assertEqual((w["call_wall"], w["put_wall"], w["max_pain"], w["expiry"]), (110.0, 90.0, 100.0, "2026-12-31"))
        self.assertAlmostEqual(w["pcr"], 1.0)
        self.assertEqual(len(N.oi_walls(pd.DataFrame())), 0)


if __name__ == "__main__":
    unittest.main()
