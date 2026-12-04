"""Ranking, whole-share allocation and the fee-aware loop around the Assignment 1 planner."""
import numpy as np
import pandas as pd
from trade_planner.engine import build_problem, search, ValidationError


def zscore(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def rank(preds, weight):
    """preds: DataFrame[symbol, close, pred, sent, (cand)]. Candidates (the shortlist that was scored for sentiment)
    get final = z(pred) + weight * z(sent), z-scored among candidates. Non-candidates are listed after them, by pred."""
    r = preds.copy()
    if 'cand' not in r:
        r['cand'] = True
    r['z_pred'] = np.nan; r['z_sent'] = np.nan; r['final'] = np.nan
    m = r.cand.astype(bool)
    r.loc[m, 'z_pred'] = zscore(r.loc[m, 'pred'])
    r.loc[m, 'z_sent'] = zscore(r.loc[m, 'sent'])
    r.loc[m, 'final'] = r.loc[m, 'z_pred'] + weight * r.loc[m, 'z_sent']
    top = r[m].sort_values(['final', 'symbol'], ascending=[False, True])
    rest = r[~m].sort_values(['pred', 'symbol'], ascending=[False, True])
    return pd.concat([top, rest]).reset_index(drop=True)


def allocate(picks, budget):
    """Equal-dollar whole shares at the (cent-rounded) close. Returns copy with shares/cost."""
    g = picks.copy()
    g['shares'] = np.floor((budget / len(g)) / g.close).astype(int)
    g['cost'] = (g.shares * g.close).round(2)
    return g


def parse_holdings(text, prices):
    """'AAA:10, BBB:5' -> {symbol: qty}; symbols must have a price on the ranking date."""
    out = {}
    for part in [p for p in text.replace(';', ',').split(',') if p.strip()]:
        try:
            sym, q = part.split(':')
            sym, q = sym.strip().upper(), int(q)
        except ValueError:
            raise ValueError("Holdings look like 'ALFA:10, BRAV:5'.")
        if q < 0:
            raise ValueError('Holdings must be nonnegative.')
        if sym not in prices:
            raise ValueError(f'No price for held symbol {sym} on the ranking date.')
        if q:
            out[sym] = q
    return out


def plan(picks, prices, holdings, cash, fee, tolerance=0, max_states=100_000, max_attempts=8, on_attempt=None):
    """Allocate -> plan with the Assignment 1 A* search. If the plan is infeasible (fees!) or the search
    limit is hit, shrink the budget and retry.  Returns dict(goal, trades, status, message, attempts, budget)."""
    fee_c = int(round(fee * 100))
    wealth = cash + sum(q * prices[s] for s, q in holdings.items())
    reserve = min(fee * len(picks) * 2, wealth * 0.25)   # initial guess: ~two trades per pick, never most of the money
    last = None
    for attempt in range(1, max_attempts + 1):
        budget = wealth - reserve
        if budget <= 0:
            break
        goal = allocate(picks, budget)
        cur_rows = [dict(symbol=s, quantity=q, price=f'{prices[s]:.2f}') for s, q in holdings.items()]
        goal_rows = [dict(symbol=r.symbol, quantity=int(r.shares), price=f'{r.close:.2f}') for r in goal.itertuples()]
        try:
            problem = build_problem(cur_rows, goal_rows, f'{cash:.2f}', f'{fee:.2f}', str(tolerance))
        except ValidationError as e:
            raise ValueError(str(e))
        res = search(problem, 'A*', max_states=max_states)
        last = dict(goal=goal, result=res, budget=budget, attempts=attempt, trades=res.trades, status=res.status,
                    message=res.message, problem=problem)
        if on_attempt:
            on_attempt(attempt, res.status)
        if res.status == 'optimal':
            return last
        reserve += max(fee * len(picks), wealth * 0.01)   # leave more room for fees / cheaper to reach
        if reserve >= wealth: break
    if last is None:
        raise ValueError('Cash is too small to cover the fee reserve.')
    return last


def facts(as_of, weight, ranked, picks_goal, plan_res, fee, cash):
    """Structured facts for the explanation. EVERY number the LLM may quote comes from here."""
    trades = [dict(side=t.side, symbol=t.stock.symbol, shares=t.shares, cash_after=t.cash_after / 100)
              for t in plan_res['trades']]
    final_cash = trades[-1]['cash_after'] if trades else cash
    picks = []
    for r in picks_goal.itertuples():
        row = ranked[ranked.symbol == r.symbol].iloc[0]
        picks.append(dict(symbol=r.symbol, price=float(r.close), pred=float(row.pred), sent=float(row.sent),
                          reason=row.reason, shares=int(r.shares), cost=float(r.cost)))
    return dict(as_of=f'{as_of:%Y-%m-%d}', weight=weight, picks=picks, trades=trades, status=plan_res['status'],
                total_fee=len(trades) * fee, fee=fee, cash_after=final_cash, cash=cash)


def facts_text(f):
    lines = [f"Snapshot date: {f['as_of']}. Sentiment weight: {f['weight']}.", 'Picked stocks:']
    for p in f['picks']:
        lines.append(f"- {p['symbol']}: predicted 20-session return {p['pred']:+.1%}, sentiment {p['sent']:+.2f} "
                     f"({p['reason']}), price ${p['price']:,.2f}, goal {p['shares']} shares costing ${p['cost']:,.2f}")
    lines.append(f"Planner status: {f['status']}.")
    if f['trades']:
        agg = {}
        for t in f['trades']:
            k = (t['side'], t['symbol']); n, sh = agg.get(k, (0, 0)); agg[k] = (n + 1, sh + t['shares'])
        lines.append(f"Trade plan: {len(f['trades'])} trades, fee ${f['fee']:,.2f} each, total fees ${f['total_fee']:,.2f}. Totals by stock:")
        for (side, sym), (n, sh) in agg.items():
            lines.append(f"- {side} {sh} {sym} ({n} trades)")
        lines.append(f"Cash after all trades: ${f['cash_after']:,.2f}.")
    return '\n'.join(lines)
