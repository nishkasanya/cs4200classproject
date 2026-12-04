"""Run: python3 -m unittest discover -s tests -v   (no network, no API key needed)"""
import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from picker import data, features as F, split as S, llm as L, portfolio as P, pipeline as PL, market as M
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture   # TEST-ONLY synthetic data so tests run offline; the app has no synthetic mode

D = Path(tempfile.mkdtemp())
fixture.demo(D / 'p.csv', D / 'n.csv')
PRICES, NEWS = data.load_prices(D / 'p.csv'), data.load_news(D / 'n.csv')
FEAT = F.build(PRICES)
VAL, TEST = '2022-11-16', '2023-11-01'


class Leakage(unittest.TestCase):
    def test_features_ignore_the_future(self):
        cut = pd.Timestamp('2023-06-01'); ch = PRICES.copy()
        ch.loc[ch.date >= cut, 'close'] *= 3; ch.loc[ch.date >= cut, 'volume'] *= 2
        a, b = FEAT, F.build(ch)
        pd.testing.assert_frame_equal(a.loc[a.date <= cut, F.FEATURES].reset_index(drop=True), b.loc[b.date <= cut, F.FEATURES].reset_index(drop=True))

    def test_split_boundaries_purged(self):
        tr, va, te = S.split3(FEAT, VAL, TEST)
        self.assertTrue((tr.label_end < pd.Timestamp(VAL)).all())
        self.assertTrue((va.label_end < pd.Timestamp(TEST)).all())
        self.assertTrue(tr.date.max() < va.date.min() and va.date.max() < te.date.min())

    def test_label_is_continuous_forward_return(self):
        g = FEAT[FEAT.symbol == 'ALFA'].reset_index(drop=True); i = 100
        self.assertAlmostEqual(g.fwd_return[i], g.close[i + 20] / g.close[i] - 1)

    def test_normalizer_uses_train_only(self):
        tr, va, te = S.split3(FEAT, VAL, TEST); n = S.Normalizer(tr)
        z = n.transform(tr)
        self.assertLess(np.abs(z.mean(0)).max(), 1e-9); self.assertTrue(np.allclose(z.std(0), 1))
        self.assertGreater(np.abs(n.transform(te).mean(0)).max(), 1e-3)   # test is NOT re-centred


class LLMParsing(unittest.TestCase):
    def test_good_and_clamped(self):
        self.assertEqual(L.parse_sentiment('{"score": 0.4, "reason": "earnings beat"}'), (0.4, 'earnings beat'))
        self.assertEqual(L.parse_sentiment('Sure!\n```json\n{"score": 7, "reason": "x"}\n```')[0], 1.0)

    def test_malformed(self):
        for bad in ['no json', '{"score": "high", "reason": "x"}', '{"score": 0.1}', '{"score": true, "reason": "x"}']:
            with self.assertRaises((ValueError, KeyError)): L.parse_sentiment(bad)

    def test_retry_then_fallback(self):
        calls = []
        orig = L.generate
        L.generate = lambda *a, **k: (calls.append(1), 'garbage')[1]
        try: r = L.score_stock('X', ['X beats earnings'], 'local')
        finally: L.generate = orig
        self.assertEqual(len(calls), 2); self.assertTrue(r['source'].startswith('offline')); self.assertGreater(r['score'], 0)

    def test_local_success_and_no_headlines(self):
        orig = L.generate; L.generate = lambda *a, **k: '{"score": -0.5, "reason": "lawsuit"}'
        try: r = L.score_stock('X', ['h'], 'local')
        finally: L.generate = orig
        self.assertEqual((r['score'], r['source']), (-0.5, 'local'))
        self.assertEqual(L.score_stock('X', [], 'local')['source'], 'none')

    def test_headlines_never_after_as_of(self):
        as_of = pd.Timestamp('2023-01-31')
        for s in ['ALFA', 'BRAV']:
            n = NEWS[(NEWS.symbol == s) & (NEWS.date <= as_of) & (NEWS.date > as_of - pd.Timedelta(days=30))].headline.tolist()
            self.assertEqual(L.recent_headlines(NEWS, s, as_of, 30, limit=999), n)

    def test_prompt_has_no_prices_and_number_check(self):
        self.assertNotIn('$', L.sentiment_prompt('ALFA', ['ALFA beats earnings']))
        self.assertEqual(L.unsupported_numbers('Cost $1,234.50 and 9 shares', 'cost $1,234.50 ... 9 shares'), [])
        self.assertEqual(L.unsupported_numbers('Gain of 12.5%', 'gain 3.1%'), ['12.5'])


class Portfolio(unittest.TestCase):
    def setUp(self):
        self.p = pd.DataFrame(dict(symbol=list('ABCDE'), close=[10.0, 20.0, 33.33, 50.0, 7.25], pred=[.05, .02, .01, -.01, .03], sent=[0, 1, -1, .5, .2]))

    def test_weight_changes_ranking(self):
        a = P.rank(self.p, 0).symbol.tolist(); b = P.rank(self.p, 5).symbol.tolist()
        self.assertEqual(a[0], 'A'); self.assertEqual(b[0], 'B')

    def test_rank_only_scores_candidates(self):
        p = self.p.copy(); p['cand'] = [True, True, True, False, False]; p.loc[~p.cand, 'sent'] = np.nan
        r = P.rank(p, 1.0)
        self.assertEqual(set(r.symbol[:3]), {'A', 'B', 'C'}); self.assertTrue(r.final[3:].isna().all()); self.assertTrue(r.final[:3].notna().all())

    def test_allocation_whole_shares_within_budget(self):
        g = P.allocate(self.p.head(3), 1000)
        self.assertTrue((g.shares == g.shares.astype(int)).all()); self.assertLessEqual(g.cost.sum(), 1000)

    def test_plan_round_trip_and_fee_accounting(self):
        prices = dict(zip(self.p.symbol, self.p.close))
        r = P.plan(P.rank(self.p, .5).head(3), prices, {}, 2000.0, 5.0)
        self.assertEqual(r['status'], 'optimal')
        final = r['result'].final.holdings
        want = {x.symbol: int(x.shares) for x in r['goal'].itertuples()}
        for s, h in zip([st.symbol for st in r['problem'].stocks], final): self.assertEqual(h, want.get(s, 0))
        self.assertGreaterEqual(r['trades'][-1].cash_after, 0)

    def test_tiny_cash_does_not_crash(self):
        r = P.plan(P.rank(self.p, .5).head(3), dict(zip(self.p.symbol, self.p.close)), {}, 30.0, 5.0)
        self.assertIn(r['status'], ('optimal', 'impossible', 'limit'))


class EndToEnd(unittest.TestCase):
    cfg = dict(val_start=VAL, test_start=TEST, epochs=6, trees=20)

    def test_llm_off_run(self):
        o = PL.run(PRICES, NEWS, PL.Config(backend='offline', **self.cfg))
        self.assertEqual(o['explain']['source'], 'offline'); self.assertEqual(o['plan']['status'], 'optimal')
        self.assertEqual(len(o['compare']), 4); self.assertEqual(len(o['net'].history), 6)

    def _mocked(self, backend):
        orig = L.call_local_batch, L.resolve_backend, L.load_local
        L.call_local_batch = lambda prompts, system='', max_tokens=0: ['{"score": 0.3, "reason": "mock"}' if 'Headlines about' in p
                                                                       else 'Picked stocks. Fees were wrong 999.' for p in prompts]
        L.resolve_backend = lambda be: (be, '')      # pretend the local model loaded
        L.load_local = lambda name=None: (None, None, 'mock model')
        try: return PL.run(PRICES, NEWS, PL.Config(backend=backend, **self.cfg))
        finally: L.call_local_batch, L.resolve_backend, L.load_local = orig

    def test_mocked_local_run(self):
        o = self._mocked('local')
        self.assertIn('999', o['explain']['unsupported'])
        self.assertEqual(o['llm_mode'], 'local'); self.assertEqual(o['explain']['source'], 'local')
        r = o['ranked']; self.assertTrue(r[r.cand].source.isin(['local', 'none']).all()); self.assertTrue((r[~r.cand].source == 'not scored').all())

    def test_shortlist_and_live_events(self):
        ev = []
        o = PL.run(PRICES, NEWS, PL.Config(backend='offline', **self.cfg), emit=lambda s, p: ev.append(s))
        self.assertEqual(int(o['ranked'].cand.sum()), 10)                    # max(2*5, 8) of 12 stocks
        self.assertLess(ev.index('predicted'), ev.index('sent_progress'))   # predictions shown before news is read
        self.assertEqual(ev.count('sent_progress'), 10)
        self.assertTrue(set(o['plan']['goal'].symbol) <= set(o['ranked'][o['ranked'].cand].symbol))

    def test_results_are_emitted_stage_by_stage(self):
        ev = []
        PL.run(PRICES, NEWS, PL.Config(backend='offline', **self.cfg), emit=lambda s, p: ev.append(s))
        order = [ev.index(k) for k in ('predicted', 'ranked', 'plan', 'explain_start', 'explain')]
        self.assertEqual(order, sorted(order))          # portfolio + trades are shown before the explanation is written

    def test_batched_scoring_retry_and_fallback(self):
        calls = []
        orig = L.call_local_batch
        L.call_local_batch = lambda prompts, system='', max_tokens=0: (calls.append(len(prompts)), ['garbage'] * len(prompts))[1]
        try: out = L.score_all(['ALFA', 'BRAV', 'CEDR', 'DELT', 'ECHO'], NEWS, NEWS.date.max(), 400, 'local', chunk=4)
        finally: L.call_local_batch = orig
        self.assertEqual(calls, [4, 1, 4, 1])               # chunks of 4, then ONE batched retry of the failures
        self.assertTrue(all(r['source'].startswith('offline (local failed') for r in out.values()))

    def test_cancel_during_scoring(self):
        import threading
        ev = threading.Event(); ev.set()
        with self.assertRaises(InterruptedError): L.score_all(['ALFA'], NEWS, NEWS.date.max(), 400, 'local', cancel=ev)

    def test_local_unavailable_degrades_to_offline(self):
        orig = L.load_local
        def boom(name=None): raise L.LLMError('no torch')
        L.load_local = boom
        try: o = PL.run(PRICES, NEWS, PL.Config(backend='local', **self.cfg))
        finally: L.load_local = orig
        self.assertEqual(o['llm_mode'], 'offline'); self.assertIn('no torch', o['llm_note'])

    def test_bad_settings_rejected(self):
        for kw in (dict(lr=0), dict(layers='a,b'), dict(cash=-1), dict(top_n=0), dict(fee=0.123)):
            with self.assertRaises(ValueError): PL.validate(PL.Config(**{**self.cfg, **kw}))


class Market(unittest.TestCase):
    def test_parse_news_both_layouts(self):
        old = [dict(title='Old layout headline', providerPublishTime=1736942400)]
        new = [dict(content=dict(title='New layout headline', pubDate='2025-01-15T14:30:00Z')), dict(content=dict(title='', pubDate='2025-01-15T14:30:00Z')), dict(foo=1)]
        a, b = M.parse_news(old, 'AAPL'), M.parse_news(new, 'AAPL')
        self.assertEqual((a[0][1], a[0][2]), ('AAPL', 'Old layout headline')); self.assertEqual(a[0][0], pd.Timestamp('2025-01-15'))
        self.assertEqual(len(b), 1); self.assertEqual(b[0][0], pd.Timestamp('2025-01-15'))

    def test_parse_tickers(self):
        self.assertEqual(M.parse_tickers('aapl, msft;AAPL\nnvda'), ['AAPL', 'MSFT', 'NVDA'])

    def test_download_with_fake_yfinance(self):
        import types
        idx = pd.bdate_range('2021-01-01', periods=600, tz='America/New_York')
        class T:
            def __init__(s, sym): s.sym = sym
            def history(s, start, auto_adjust):
                if s.sym == 'BAD': return pd.DataFrame(columns=['Close', 'Volume'])
                return pd.DataFrame(dict(Close=np.linspace(50, 80, 600) + 0.123456, Volume=np.full(600, 1e6)), index=idx)
            def get_news(s, count): return [dict(content=dict(title=f'{s.sym} beats earnings', pubDate='2023-05-01T10:00:00Z'))]
        sys.modules['yfinance'] = types.SimpleNamespace(Ticker=T)
        try:
            out = Path(tempfile.mkdtemp())
            pp, npth, rep = M.download(['AAA', 'BBB', 'BAD'], 2, out, pause=0)
        finally: del sys.modules['yfinance']
        self.assertEqual(rep['ok'], ['AAA', 'BBB']); self.assertTrue(rep['failed'][0].startswith('BAD'))
        p, n = data.load_prices(pp), data.load_news(npth)       # the app's own loaders accept the files
        self.assertEqual(p.symbol.nunique(), 2); self.assertEqual(len(n), 2)
        self.assertTrue((p.close == p.close.round(2)).all())

    def test_empty_news_is_allowed(self):
        f = Path(tempfile.mkdtemp()) / 'n.csv'; f.write_text('date,symbol,headline\n')
        n = data.load_news(f); self.assertTrue(n.empty)
        o = PL.run(PRICES, n, PL.Config(**EndToEnd.cfg))
        r = o['ranked']; self.assertTrue((r[r.cand].source == 'none').all())

    def test_grace_window_catches_weekend_headlines(self):
        last = PRICES.date.max()
        extra = pd.DataFrame([(last + pd.Timedelta(days=2), 'ALFA', 'Alfa Corp wins large contract')], columns=['date', 'symbol', 'headline'])
        o = PL.run(PRICES, pd.concat([NEWS[NEWS.date < last - pd.Timedelta(days=60)], extra]), PL.Config(**EndToEnd.cfg))
        self.assertEqual(int(o['ranked'].set_index('symbol').loc['ALFA', 'n_head']), 1)


if __name__ == '__main__':
    unittest.main()
