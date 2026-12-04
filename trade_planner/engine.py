"""Pure, GUI-independent search engine. All money is integer cents."""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from collections import deque
from heapq import heappop, heappush
from itertools import count
from threading import Event
from time import perf_counter
import re

LOTS = (100, 10, 1)


class ValidationError(ValueError):
    pass


def money(value, label="Amount") -> int:
    try:
        amount = Decimal(str(value).strip())
        if not amount.is_finite() or amount < 0:
            raise ValueError()
        numerator, denominator = amount.as_integer_ratio()
        cents, remainder = divmod(numerator * 100, denominator)
        if remainder:
            raise ValueError()
        return cents
    except (InvalidOperation, ValueError, OverflowError):
        raise ValidationError(f"{label} must be nonnegative, with at most two decimal places.") from None


def quantity(value, label="Quantity") -> int:
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise ValidationError(f"{label} must be a nonnegative whole number.")
    try:
        return int(text)
    except ValueError:
        raise ValidationError(f"{label} is too large.") from None


def symbol(value) -> str:
    result = str(value).strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", result):
        raise ValidationError("Symbols must be 1–15 letters, numbers, dots or hyphens.")
    return result


@dataclass(frozen=True)
class Stock:
    symbol: str
    price: int
    sell_only: bool = False


@dataclass(frozen=True)
class State:
    holdings: tuple[int, ...]
    cash: int


@dataclass(frozen=True)
class Goal:
    lower: tuple[int, ...]
    upper: tuple[int, ...]

    def accepts(self, state: State) -> bool:
        return all(lo <= q <= hi for q, lo, hi in zip(state.holdings, self.lower, self.upper))


@dataclass(frozen=True)
class Problem:
    stocks: tuple[Stock, ...]
    start: State
    goal: Goal
    fee: int = 500

    def __post_init__(self):
        n = len(self.stocks)
        if any(len(v) != n for v in (self.start.holdings, self.goal.lower, self.goal.upper)):
            raise ValidationError("Portfolio dimensions must agree.")
        amounts = (self.start.cash, self.fee, *self.start.holdings, *self.goal.lower, *self.goal.upper)
        if any(type(x) is not int or x < 0 for x in amounts):
            raise ValidationError("Cash, fees and quantities must be nonnegative integers (money in cents).")
        if any(type(s.price) is not int or s.price <= 0 for s in self.stocks):
            raise ValidationError("Stock prices must be positive integer cents.")
        if len({s.symbol for s in self.stocks}) != n:
            raise ValidationError("Stock symbols must be unique.")
        if any(lo > hi for lo, hi in zip(self.goal.lower, self.goal.upper)):
            raise ValidationError("Invalid goal range.")


def build_problem(current, goals, cash="0", fee="5", tolerance="0") -> Problem:
    """Rows are mappings; goal prices for existing stocks must agree if supplied."""
    try:
        tol = Decimal(str(tolerance))
        if not tol.is_finite() or not 0 <= tol <= 100:
            raise ValueError()
    except (InvalidOperation, ValueError):
        raise ValidationError("Tolerance must be a percentage between 0 and 100.") from None
    stocks, owned, targets = {}, {}, {}
    for row in current:
        name = symbol(row.get("symbol", ""))
        if name in stocks:
            raise ValidationError(f"Duplicate current stock: {name}.")
        price = money(row.get("price", ""), f"{name} price")
        if price <= 0:
            raise ValidationError(f"{name} price must be greater than zero.")
        stocks[name] = Stock(name, price, bool(row.get("sell_only", False)))
        owned[name] = quantity(row.get("quantity", ""), f"{name} quantity")
    for row in goals:
        name = symbol(row.get("symbol", ""))
        if name in targets:
            raise ValidationError(f"Duplicate goal stock: {name}.")
        targets[name] = quantity(row.get("quantity", ""), f"{name} target")
        price_text = str(row.get("price", "")).strip()
        if name in stocks:
            if price_text and money(price_text, f"{name} price") != stocks[name].price:
                raise ValidationError(f"{name} has one fixed price; use {stocks[name].price / 100:.2f}.")
        else:
            price = money(price_text, f"New stock {name} price")
            if price <= 0:
                raise ValidationError(f"New stock {name} needs a positive price.")
            stocks[name] = Stock(name, price)
    names = tuple(sorted(stocks))
    # Exact rational arithmetic avoids floating-point and Decimal-context rounding.
    numerator, denominator = tol.as_integer_ratio()
    denominator *= 100
    lower = tuple((targets.get(s, 0) * (denominator - numerator) + denominator - 1) // denominator for s in names)
    upper = tuple(targets.get(s, 0) * (denominator + numerator) // denominator for s in names)
    return Problem(tuple(stocks[s] for s in names), State(tuple(owned.get(s, 0) for s in names), money(cash, "Cash")), Goal(lower, upper), money(fee, "Fee"))


def coin_distance(distance: int, sell_only=False) -> int:
    """Minimum relaxed trades for a displacement using signed 1/10/100 lots.

    Quotient/remainder reduction: a remainder can be made directly or by
    rounding up to the next denomination and trading back the difference.
    Sell-only uses unsigned decimal decomposition instead.
    """
    distance = abs(distance)
    hundreds, remainder = divmod(distance, 100)
    if sell_only:
        tens, ones = divmod(remainder, 10)
        return hundreds + tens + ones

    def tens_cost(n):
        tens, ones = divmod(abs(n), 10)
        return min(tens + ones, tens + 1 + 10 - ones)

    return min(hundreds + tens_cost(remainder), hundreds + 1 + tens_cost(100 - remainder))


def interval_distance(low: int, high: int, sell_only=False) -> int:
    """Minimum coin distance over a nonnegative interval in <=100 checks.

    For a fixed residue mod 100 the cost increases by one per extra 100.
    Thus only the smallest distance in each residue class can minimize cost.
    """
    return min(coin_distance(d, sell_only) for d in range(low, min(high, low + 99) + 1))


def heuristic(problem: Problem, holdings: tuple[int, ...]) -> int:
    total = 0
    for stock, q, lo, hi in zip(problem.stocks, holdings, problem.goal.lower, problem.goal.upper):
        if q < lo:
            total += interval_distance(lo - q, hi - q)
        elif q > hi:
            total += interval_distance(q - hi, q - lo, stock.sell_only)
    return total


@dataclass(frozen=True)
class Trade:
    side: str
    stock: Stock
    shares: int
    fee: int
    cash_after: int

    @property
    def value(self):
        return self.stock.price * self.shares


@dataclass(frozen=True)
class Node:
    state: State
    depth: int
    parent: Node | None = None
    trade: Trade | None = None


@dataclass
class Result:
    status: str
    algorithm: str
    trades: list[Trade]
    final: State | None
    explored: int
    generated: int
    max_frontier: int
    seconds: float
    message: str


def successors(problem: Problem, state: State):
    for i, stock in enumerate(problem.stocks):
        for lot in LOTS:
            for side, delta in (("SELL", -lot), ("BUY", lot)):
                if delta > 0 and stock.sell_only:
                    continue
                cash = state.cash - delta * stock.price - problem.fee
                if cash < 0 or state.holdings[i] + delta < 0:
                    continue
                holdings = list(state.holdings)
                holdings[i] += delta
                yield State(tuple(holdings), cash), Trade(side, stock, lot, problem.fee, cash)


def search(problem: Problem, algorithm="A*", *, cancel: Event | None = None,
           max_states=250_000, progress=None) -> Result:
    """Optimal BFS/A*. A resource stop is 'limit', NEVER 'impossible'.

    At fixed holdings, fewer trades means at least as much cash. That state
    dominates every deeper visit, so holdings alone key the best-depth map.
    """
    if algorithm not in ("BFS", "A*"):
        raise ValidationError("Choose BFS or A*.")
    started = perf_counter()
    explored, generated, maximum = 0, 1, 1

    def finish(status, message, node=None):
        plan = []
        cursor = node
        while cursor and cursor.trade:
            plan.append(cursor.trade)
            cursor = cursor.parent
        return Result(status, algorithm, list(reversed(plan)), node.state if node else None,
                      explored, generated, maximum, perf_counter() - started, message)

    root = Node(problem.start, 0)
    if problem.goal.accepts(root.state):
        return finish("optimal", "The starting portfolio already satisfies the goal.", root)
    if any(s.sell_only and q < lo for s, q, lo in zip(problem.stocks, root.state.holdings, problem.goal.lower)):
        return finish("impossible", "A sell-only stock would need to be purchased.")
    minimum_value = sum(s.price * lo for s, lo in zip(problem.stocks, problem.goal.lower))

    def viable(state, h):
        wealth = state.cash + sum(q * s.price for q, s in zip(state.holdings, problem.stocks))
        return wealth >= minimum_value + h * problem.fee and all(
            not s.sell_only or q >= lo for s, q, lo in zip(problem.stocks, state.holdings, problem.goal.lower))

    initial_h = heuristic(problem, root.state.holdings)
    if not viable(root.state, initial_h):
        return finish("impossible", "Initial wealth cannot cover the goal holdings and the minimum required fees.")
    queue = deque([root])
    serial = count()
    heap = [(initial_h, initial_h, next(serial), root)]
    best = {root.state.holdings: 0}
    while queue if algorithm == "BFS" else heap:
        if cancel and cancel.is_set():
            return finish("cancelled", "Search cancelled. No conclusion about feasibility was made.")
        node = queue.popleft() if algorithm == "BFS" else heappop(heap)[3]
        if best[node.state.holdings] != node.depth:
            continue
        if problem.goal.accepts(node.state):
            return finish("optimal", "Optimal plan found. Every intermediate balance is nonnegative.", node)
        if max_states is not None and explored >= max_states:
            return finish("limit", "Search limit reached; feasibility and optimality are unresolved. Try A*, a smaller example, or a higher limit.")
        explored += 1
        for state, trade in successors(problem, node.state):
            depth = node.depth + 1
            if best.get(state.holdings, depth + 1) <= depth:
                continue
            h = heuristic(problem, state.holdings)
            if not viable(state, h):
                continue
            if max_states is not None and len(best) >= max_states:
                return finish("limit", "State memory limit reached; feasibility and optimality are unresolved. Try A* or raise the limit.")
            best[state.holdings] = depth
            child = Node(state, depth, node, trade)
            if algorithm == "BFS":
                queue.append(child)
            else:
                heappush(heap, (depth + h, h, next(serial), child))
            generated += 1
        maximum = max(maximum, len(queue) if algorithm == "BFS" else len(heap))
        if progress and explored % 500 == 0:
            progress(explored, maximum)
    return finish("impossible", "All reachable, non-dominated states were exhausted. No legal plan exists.")
