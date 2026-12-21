"""Linear-programming bounds on hidden transfer amounts.

For one connected component of owners:
  variables  x[e, a] >= 0   hidden amount of transfer e in asset a (asset is hidden too)
             s[o, a] >= 0   unknown starting balance of owner o in asset a (only if initial_slack)
  for every owner o, asset a and every debit event k of o (in time order):
      s[o,a] + known_in(<=k) + sum x_in(<=k) - known_out(<=k) - sum x_out(<=k) >= 0
For each (e, a) we minimise and maximise x[e,a]. A transfer's amount is revealed when only one
asset can be non-zero and its min equals its max.

Speed-ups:
  * asset reachability: with zero starting balances, transfer e can only carry assets the sender
    could hold at that moment (deposited, or received from someone who could hold them), so x[e,a]
    is created only for those assets;
  * one HiGHS model per component, re-solved with a new objective each time (warm start) instead
    of rebuilding the problem for every LP. Falls back to scipy if highspy is missing.
"""
import math
import os
import time

import numpy as np
from scipy.sparse import csc_matrix

try:
    import highspy
except ImportError:  # pragma: no cover
    highspy = None

TOL = 1e-7  # relative tolerance in scaled units


def reachable_assets(events: list[dict], owners: set[str]) -> tuple[dict[int, set[str]], set[tuple[str, str]]]:
    """Assets each transfer's sender could hold (zero start), plus 'model gaps'.

    A model gap is an (owner, asset) the owner withdraws publicly although, as far as the data
    shows, it never deposited or received it. The model cannot explain that withdrawal, so that
    pair is given an unknown starting balance (conservative: it only removes information).
    """
    gaps: set[tuple[str, str]] = set()
    holding: dict[str, set[str]] = {}
    for e in events:  # pass 1: find gaps
        if e["kind"] == "in" and e["owner"] in owners:
            holding.setdefault(e["owner"], set()).add(e["asset"])
        elif e["kind"] == "out" and e["owner"] in owners:
            if e["asset"] not in holding.get(e["owner"], set()):
                gaps.add((e["owner"], e["asset"]))
                holding.setdefault(e["owner"], set()).add(e["asset"])
        elif e["kind"] == "transfer" and e["sender"] in owners:
            holding.setdefault(e["recipient"], set()).update(holding.get(e["sender"], set()))
    holding = {}
    for o, a in gaps:  # pass 2: a gap means the asset was held from the start
        holding.setdefault(o, set()).add(a)
    out: dict[int, set[str]] = {}
    for e in events:
        if e["kind"] == "in" and e["owner"] in owners:
            holding.setdefault(e["owner"], set()).add(e["asset"])
        elif e["kind"] == "transfer" and e["sender"] in owners:
            can = set(holding.get(e["sender"], set()))
            out[e["edge"]] = can
            holding.setdefault(e["recipient"], set()).update(can)
    return out, gaps


class _Solver:
    """Min/max of single variables over {A x = b, x >= 0}, re-solving one HiGHS model."""

    def __init__(self, A: csc_matrix, b: np.ndarray, n: int):
        self.n = n
        self.A, self.b = A, b
        self.h = None
        if highspy is not None:
            h = highspy.Highs()
            h.setOptionValue("output_flag", False)
            lp = highspy.HighsLp()
            lp.num_col_ = n
            lp.num_row_ = A.shape[0]
            lp.col_cost_ = np.zeros(n)
            lp.col_lower_ = np.zeros(n)
            lp.col_upper_ = np.full(n, highspy.kHighsInf)
            lp.row_lower_ = b
            lp.row_upper_ = b
            lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
            lp.a_matrix_.start_ = A.indptr
            lp.a_matrix_.index_ = A.indices
            lp.a_matrix_.value_ = A.data
            h.passModel(lp)
            self.h = h
            self.cur = None

    def bound(self, j: int, maximize: bool) -> tuple[str, float]:
        if self.h is not None:
            h = self.h
            if self.cur is not None:
                h.changeColCost(self.cur, 0.0)
            h.changeColCost(j, 1.0)
            self.cur = j
            h.changeObjectiveSense(highspy.ObjSense.kMaximize if maximize else highspy.ObjSense.kMinimize)
            h.run()
            st = h.getModelStatus()
            if st == highspy.HighsModelStatus.kOptimal:
                return "ok", h.getInfo().objective_function_value
            if st in (highspy.HighsModelStatus.kUnbounded, highspy.HighsModelStatus.kUnboundedOrInfeasible):
                return "unbounded", math.inf
            if st == highspy.HighsModelStatus.kInfeasible:
                return "infeasible", math.nan
            return "error", math.nan
        from scipy.optimize import linprog
        c = np.zeros(self.n)
        c[j] = -1.0 if maximize else 1.0
        r = linprog(c, A_eq=self.A, b_eq=self.b, bounds=[(0, None)] * self.n, method="highs")
        if r.status == 0:
            return "ok", -r.fun if maximize else r.fun
        if r.status == 3:
            return "unbounded", math.inf
        if r.status == 2:
            return "infeasible", math.nan
        return "error", math.nan


def solve_component(owners: set[str], events: list[dict], initial_slack: bool = True) -> list[dict]:
    comp_events = [
        e for e in events
        if (e["kind"] == "transfer" and e["sender"] in owners)
        or (e["kind"] in ("in", "out") and e["owner"] in owners)
    ]
    edges = [e for e in comp_events if e["kind"] == "transfer"]
    assets = sorted({e["asset"] for e in comp_events if e["kind"] in ("in", "out")})
    if not edges:
        return []
    if not assets:  # no public anchor at all: nothing can be bounded
        return [_result(e, {}, "no_public_flows") for e in edges]

    if initial_slack:
        edge_assets = {e["edge"]: set(assets) for e in edges}
        gaps = {(o, a) for o in owners for a in assets}
    else:
        edge_assets, gaps = reachable_assets(comp_events, owners)

    # Scale each asset so its largest public amount is ~1 (numerical conditioning).
    scale = {a: max(e["amount"] for e in comp_events if e["kind"] in ("in", "out") and e["asset"] == a)
             for a in assets}

    # Group events per owner once, so building rows is linear in the event count.
    per_owner: dict[str, list[dict]] = {o: [] for o in owners}
    for e in comp_events:
        if e["kind"] == "transfer":
            per_owner[e["sender"]].append(e)
            if e["recipient"] in per_owner and e["recipient"] != e["sender"]:
                per_owner[e["recipient"]].append(e)
        else:
            per_owner[e["owner"]].append(e)

    edges_by_asset: dict[str, list[int]] = {a: [] for a in assets}
    for e in edges:
        for a in edge_assets.get(e["edge"], ()):
            edges_by_asset[a].append(e["edge"])

    def build(a: str, slack_owners: set[str]):
        """One independent LP block per asset (constraints never mix assets).

        Balance-chain form, linear in the number of events: for each owner, a balance variable
        b_k >= 0 after every debit k, with
            b_k - b_{k-1} - sum x_in(segment) + sum x_out(segment) = known_in(segment) - known_out(segment)
        where b_0 is the unknown starting balance s >= 0 (only for slack owners) or 0.
        """
        va: dict[tuple, int] = {("x", ed): i for i, ed in enumerate(edges_by_asset[a])}
        rows, cols, vals, rhs = [], [], [], []

        def new_var(key):
            va[key] = len(va)
            return va[key]

        for o, evs in per_owner.items():
            prev = new_var(("s", o)) if o in slack_owners else None
            coef: dict[int, float] = {}
            known = 0.0
            k = 0
            for e in evs:
                kind = e["kind"]
                debit = False
                if kind == "in":
                    if e["asset"] != a:
                        continue
                    known += e["amount"] / scale[a]
                elif kind == "out":
                    if e["asset"] != a:
                        continue
                    known -= e["amount"] / scale[a]
                    debit = True
                else:
                    j = va.get(("x", e["edge"]))
                    if j is None:
                        continue
                    if e["sender"] == o:
                        coef[j] = coef.get(j, 0.0) + 1.0
                        debit = True
                    else:
                        coef[j] = coef.get(j, 0.0) - 1.0
                if debit:
                    bk = new_var(("b", o, k))
                    k += 1
                    r = len(rhs)
                    rows.append(r); cols.append(bk); vals.append(1.0)
                    if prev is not None:
                        rows.append(r); cols.append(prev); vals.append(-1.0)
                    for j, v in coef.items():
                        if v:
                            rows.append(r); cols.append(j); vals.append(v)
                    rhs.append(known)
                    prev, coef, known = bk, {}, 0.0
        A = csc_matrix((vals, (rows, cols)), shape=(len(rhs), len(va)))
        return va, _Solver(A, np.array(rhs, dtype=float), len(va))

    debug = bool(os.environ.get("SIA_DEBUG"))
    t0 = time.time()
    blocks: dict[str, tuple] = {}
    relaxed: set[str] = set()
    for a in assets:
        if not edges_by_asset[a]:
            continue
        tb = time.time()
        slack_owners = {o for (o, aa) in gaps if aa == a}
        va, solver = build(a, slack_owners)
        if debug:
            print(f"      start check {a[:10]} vars={len(va)} build={time.time() - tb:.2f}s", flush=True)
        st, _ = solver.bound(0, maximize=False)  # feasibility check
        if st == "infeasible":  # data and model disagree somewhere in this asset: drop its anchors
            va, solver = build(a, set(owners))
            relaxed.add(a)
        blocks[a] = (va, solver)
        if debug and time.time() - tb > 0.5:
            print(f"      slow block {a[:10]}: vars={len(va)} {time.time() - tb:.1f}s relaxed={a in relaxed}", flush=True)
        if debug and len(blocks) % 25 == 0:
            print(f"    built {len(blocks)} asset blocks, {time.time() - t0:.1f}s", flush=True)
    if debug:
        print(f"    blocks ready: {len(blocks)} ({len(relaxed)} relaxed), {time.time() - t0:.1f}s", flush=True)

    # Check the most common assets first. As soon as two assets are possible for a transfer, neither
    # its asset nor its amount can be revealed, so the remaining assets need not be solved.
    # (Lower bounds are then known only for the assets that were checked: a conservative undercount.)
    order = sorted(blocks, key=lambda a: -len(edges_by_asset[a]))
    rank = {a: i for i, a in enumerate(order)}
    results = []
    for e in edges:
        per_asset = {}
        status = "ok"
        any_relaxed = False
        possible = 0
        truncated = False
        for a in sorted(edge_assets.get(e["edge"], ()), key=lambda x: rank.get(x, 1 << 30)):
            va, solver = blocks[a]
            j = va[("x", e["edge"])]
            if initial_slack:
                st_hi, mx = "unbounded", math.inf  # unseen starting balance: no upper bound exists
            else:
                st_hi, mx = solver.bound(j, maximize=True)
            if st_hi in ("infeasible", "error"):
                status = st_hi
                break
            any_relaxed |= a in relaxed
            if math.isfinite(mx) and mx <= TOL * max(1.0, mx):
                per_asset[a] = (0.0, 0.0)
                continue
            st_lo, mn = solver.bound(j, maximize=False)
            if st_lo in ("infeasible", "error"):
                status = st_lo
                break
            per_asset[a] = (max(mn, 0.0) * scale[a], mx * scale[a] if math.isfinite(mx) else math.inf)
            possible += 1
            if possible >= 2:
                truncated = True
                break
        r = _result(e, per_asset, status)
        r["relaxed"] = any_relaxed
        r["truncated"] = truncated
        r["sender_gap"] = any((e["sender"], a) in gaps for a in assets)
        results.append(r)
        if debug and len(results) % 250 == 0:
            print(f"    solved {len(results)}/{len(edges)} transfers, {time.time() - t0:.1f}s", flush=True)
    return results


def _result(e: dict, per_asset: dict, status: str) -> dict:
    possible = {a: v for a, v in per_asset.items()
                if v[1] > TOL * max(1.0, abs(v[1]) if math.isfinite(v[1]) else 1.0)}
    out = {
        "edge": e["edge"], "signature": e.get("signature"), "sender": e["sender"], "recipient": e["recipient"],
        "slot": e["order"][0], "status": status, "n_assets_possible": len(possible),
        "asset": None, "min": None, "max": None,
        "asset_revealed": False, "amount_revealed": False, "zero_value": False, "rel_width": None,
        "min_positive": False, "min_asset": None, "min_value": None,
    }
    if status != "ok":
        return out
    pos_min = {a: v[0] for a, v in per_asset.items() if v[0] > TOL * max(1.0, v[0])}
    if pos_min:
        a = max(pos_min, key=pos_min.get)
        out.update(min_positive=True, min_asset=a, min_value=pos_min[a])
    if not possible:
        out.update(zero_value=True, asset_revealed=True, amount_revealed=True, rel_width=0.0)
        return out
    if len(possible) == 1:
        (a, (mn, mx)), = possible.items()
        out.update(asset=a, min=mn, max=mx, asset_revealed=True)
        if math.isfinite(mx):
            width = (mx - mn) / mx if mx > 0 else 0.0
            out["rel_width"] = width
            out["amount_revealed"] = width <= 1e-6 and mn > 0
    return out
