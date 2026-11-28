#!/usr/bin/env python3
"""Routing and impact analysis for the shared JSONL scenario format.

SELF-CONTAINED, LOCAL-ONLY, STDLIB-ONLY.  OR-Tools is intentionally not used
(it is not installed here and no install/cloud service is assumed), so this
component depends only on the Python 3.8+ standard library.

NO OPTIMALITY CLAIM: no exact solver is used.  Every plan below is a feasible
construction produced by a transparent greedy heuristic, NOT a proven optimum
or minimum.  The word "optimal" is deliberately avoided in the output.

Input format (JSONL, one scenario per line)
-------------------------------------------
{
  "id": "optional-scenario-id",
  "edges":    [{"id": "e1", "u": "A", "v": "B", "minutes": 12}, ...],
  "orders":   [{"id": "O1", "node": "B", "earliest": 480, "deadline": 600}, ...],
  "vehicles": [{"id": "V1", "start": "A", "end": "C", "start_minute": 480}, ...]
}
The same three arrays may instead be nested under a "scenario" key (the shared
dataset format); `id` and inline ground truth still come from the top level.
Roads are UNDIRECTED: (u, v, minutes) may be travelled both ways.  Parallel
edges collapse to the smallest travel time.  All times are minutes from
midnight (integers).  Waiting before an order's "earliest" is allowed.

Edits (target = ground truth, prediction = forecast; same shape)
---------------------------------------------------------------
{
  "closed_edges": ["e1", ...],                  # edges removed from the graph
  "deadline_updates": {"O1": 590, ...}          # NEW deadline (minutes from midnight)
}
Target edits may be inline in the scenario row under "target", "target_edits",
"ground_truth" or "truth", or supplied via --target JSONL rows
{id, edits|target|target_edits|prediction}.  Predictions are {id, prediction};
`prediction` may be an object or a JSON string (plain, fenced or embedded).
With no target, ground truth is the unmodified scenario (identity edit).

What the CLI reports
--------------------
1. "planned route": a baseline plan built on the UNMODIFIED scenario.
2. For every matched prediction row {id, prediction}: a plan built under the
   PREDICTED edits, evaluated against GROUND TRUTH.  Evaluation re-computes
   every leg on the truth graph and re-checks windows with truth deadlines,
   explicitly reporting:
     - disconnected_legs : legs with no path in the truth graph,
     - missed_windows    : service start after the deadline,
     - unreached_orders  : orders after a disconnected leg,
     - unserved_orders   : orders the heuristic could not insert at all,
     - coverage          : every order is served, unserved or unreached.
   Every order is served, unserved-with-reason, or unreached -- never silently
   dropped.  "status" is always present: "feasible" or "infeasible".
The baseline plan is also evaluated under ground truth, for impact comparison.

Heuristic (deterministic, transparent)
--------------------------------------
Orders are processed by (deadline, earliest, id).  For each order we try every
(vehicle, insertion position) and keep the feasible insertion with the
smallest total route travel time, tie-broken by (vehicle id, position).
Feasible = all legs connected and all service starts within time windows.
If no insertion is feasible, the order goes to "unserved" with a reason and
the plan status is "infeasible".  Shortest paths use Dijkstra.

Usage
-----
    python3 src/routing.py SCENARIO.jsonl [--predictions PRED.jsonl]
                           [--target TARGET.jsonl] [--json] [--out FILE]
Use "-" as SCENARIO.jsonl (or --predictions / --target) to read stdin.
Exit code 0 on success, 2 on input/usage error.  Infeasible plans are a normal
analytical result and do NOT change the exit code.
"""

import argparse
import heapq
import json
import re
import sys

HEURISTIC_NOTE = (
    "deterministic greedy cheapest-insertion heuristic; "
    "feasible construction, NOT a proven optimum"
)

INLINE_TRUTH_KEYS = ("target", "target_edits", "ground_truth", "truth")


# --------------------------------------------------------------------------
# Normalization / validation
# --------------------------------------------------------------------------
def _as_int(value, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s must be an integer, got %r" % (what, value))
    return value


def _as_str(value, what):
    if not isinstance(value, str):
        raise ValueError("%s must be a string, got %r" % (what, value))
    return value


def normalize_scenario(raw):
    if not isinstance(raw, dict):
        raise ValueError("scenario row must be a JSON object")
    source = raw
    if isinstance(raw.get("scenario"), dict):
        source = raw["scenario"]
    edges = []
    for i, e in enumerate(source.get("edges", []) or []):
        if not isinstance(e, dict):
            raise ValueError("edges[%d] must be an object" % i)
        minutes = _as_int(e.get("minutes"), "edges[%d].minutes" % i)
        if minutes < 0:
            raise ValueError("edges[%d].minutes must be >= 0" % i)
        edges.append({
            "id": _as_str(e.get("id"), "edges[%d].id" % i),
            "u": _as_str(e.get("u"), "edges[%d].u" % i),
            "v": _as_str(e.get("v"), "edges[%d].v" % i),
            "minutes": minutes,
        })
    orders = []
    for i, o in enumerate(source.get("orders", []) or []):
        if not isinstance(o, dict):
            raise ValueError("orders[%d] must be an object" % i)
        orders.append({
            "id": _as_str(o.get("id"), "orders[%d].id" % i),
            "node": _as_str(o.get("node"), "orders[%d].node" % i),
            "earliest": _as_int(o.get("earliest"), "orders[%d].earliest" % i),
            "deadline": _as_int(o.get("deadline"), "orders[%d].deadline" % i),
        })
    vehicles = []
    for i, v in enumerate(source.get("vehicles", []) or []):
        if not isinstance(v, dict):
            raise ValueError("vehicles[%d] must be an object" % i)
        vehicles.append({
            "id": _as_str(v.get("id"), "vehicles[%d].id" % i),
            "start": _as_str(v.get("start"), "vehicles[%d].start" % i),
            "end": _as_str(v.get("end"), "vehicles[%d].end" % i),
            "start_minute": _as_int(v.get("start_minute"), "vehicles[%d].start_minute" % i),
        })
    inline_truth = None
    for key in INLINE_TRUTH_KEYS:
        if key in raw:
            inline_truth = raw[key]
            break
    return {
        "id": raw.get("id"),
        "edges": edges,
        "orders": orders,
        "vehicles": vehicles,
        "inline_truth": inline_truth,
    }


def coerce_edits_object(value):
    """Accept a dict or a (possibly fenced/embedded) JSON string."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        candidates = [text]
        fenced = re.match(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", text, re.S | re.I)
        if fenced:
            candidates.append(fenced.group(1).strip())
        start = text.find("{")
        if start >= 0:
            depth = 0
            in_string = False
            escaped = False
            for i in range(start, len(text)):
                ch = text[i]
                if in_string:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_string = False
                    continue
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[start:i + 1])
                        break
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return parsed
        raise ValueError("edits string does not contain a JSON object")
    raise ValueError("edits must be a JSON object or a JSON string")


def normalize_edits(raw):
    if raw is None:
        raw = {}
    raw = coerce_edits_object(raw)
    closed = []
    for i, x in enumerate(raw.get("closed_edges", []) or []):
        closed.append(_as_str(x, "closed_edges[%d]" % i))
    updates = {}
    src = raw.get("deadline_updates", {}) or {}
    if not isinstance(src, dict):
        raise ValueError("deadline_updates must be an object")
    for k, v in src.items():
        updates[_as_str(k, "deadline_updates key")] = _as_int(
            v, "deadline_updates[%s]" % k
        )
    return {"closed_edges": closed, "deadline_updates": updates}


# --------------------------------------------------------------------------
# Undirected graph + Dijkstra
# --------------------------------------------------------------------------
class Graph(object):
    def __init__(self, edges, closed_edges):
        closed = set(closed_edges)
        self.adj = {}
        for e in edges:
            if e["id"] in closed:
                continue
            u, v, w = e["u"], e["v"], e["minutes"]
            self._add(u, v, w)
            self._add(v, u, w)
        self._cache = {}

    def _add(self, a, b, w):
        bucket = self.adj.setdefault(a, {})
        if b not in bucket or w < bucket[b]:
            bucket[b] = w

    def shortest(self, a, b):
        if a == b:
            return 0
        if a not in self.adj or b not in self.adj:
            return None
        if a not in self._cache:
            self._cache[a] = self._dijkstra(a)
        return self._cache[a].get(b)

    def _dijkstra(self, src):
        dist = {src: 0}
        pq = [(0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d != dist.get(u):
                continue
            for v, w in self.adj.get(u, {}).items():
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist


def effective_orders(scenario, edits):
    updates = edits["deadline_updates"]
    known = set(o["id"] for o in scenario["orders"])
    ignored = sorted(k for k in updates if k not in known)
    out = []
    for o in scenario["orders"]:
        item = dict(o)
        item["deadline"] = updates.get(o["id"], o["deadline"])
        out.append(item)
    return out, ignored


def make_points(vehicle, order_ids, orders_map):
    points = [{"kind": "start", "node": vehicle["start"], "id": None}]
    for oid in order_ids:
        o = orders_map[oid]
        points.append({
            "kind": "order",
            "node": o["node"],
            "id": oid,
            "earliest": o["earliest"],
            "deadline": o["deadline"],
        })
    points.append({"kind": "end", "node": vehicle["end"], "id": None})
    return points


def timeline(points, graph, start_minute):
    legs = []
    stops = []
    missed = []
    disconnected = []
    unreached = []
    t = start_minute
    stops.append({
        "kind": "start", "node": points[0]["node"], "id": None,
        "arrival": t, "service_start": t, "wait": 0, "within_window": None,
    })
    cur = points[0]["node"]
    i = 1
    while i < len(points):
        nxt = points[i]
        w = graph.shortest(cur, nxt["node"])
        if w is None:
            disconnected.append({"from": cur, "to": nxt["node"]})
            legs.append({
                "from": cur, "to": nxt["node"],
                "minutes": None, "status": "disconnected",
            })
            for j in range(i, len(points)):
                if points[j]["kind"] == "order":
                    unreached.append(points[j]["id"])
            break
        depart = t
        arrive = t + w
        wait = 0
        service = arrive
        within = None
        if nxt["kind"] == "order":
            if arrive < nxt["earliest"]:
                wait = nxt["earliest"] - arrive
                service = nxt["earliest"]
            within = service <= nxt["deadline"]
            if not within:
                missed.append({
                    "order_id": nxt["id"],
                    "arrival": arrive,
                    "service_start": service,
                    "earliest": nxt["earliest"],
                    "deadline": nxt["deadline"],
                })
            t = service
        else:
            t = arrive
        legs.append({
            "from": cur, "to": nxt["node"], "minutes": w,
            "status": "ok", "depart": depart, "arrive": arrive,
        })
        stop = {
            "kind": nxt["kind"], "node": nxt["node"], "id": nxt.get("id"),
            "arrival": arrive, "service_start": service, "wait": wait,
            "within_window": within,
        }
        if nxt["kind"] == "order":
            stop["earliest"] = nxt["earliest"]
            stop["deadline"] = nxt["deadline"]
        stops.append(stop)
        cur = nxt["node"]
        i += 1
    total = sum(l["minutes"] for l in legs if l["minutes"] is not None)
    return {
        "legs": legs,
        "stops": stops,
        "unreached_orders": unreached,
        "disconnected_legs": disconnected,
        "missed_windows": missed,
        "total_travel_minutes": total,
        "finish_minute": None if disconnected else t,
        "feasible": not disconnected and not missed and not unreached,
        "note": HEURISTIC_NOTE,
    }


# --------------------------------------------------------------------------
# Planner and evaluator
# --------------------------------------------------------------------------
def plan_routes(scenario, edits):
    graph = Graph(scenario["edges"], edits["closed_edges"])
    orders, ignored = effective_orders(scenario, edits)
    orders_map = dict((o["id"], o) for o in orders)
    vehicles = sorted(scenario["vehicles"], key=lambda v: v["id"])
    sequences = dict((v["id"], []) for v in vehicles)
    unserved = []
    order_list = sorted(orders, key=lambda o: (o["deadline"], o["earliest"], o["id"]))
    for o in order_list:
        best = None
        for v in vehicles:
            current = sequences[v["id"]]
            for pos in range(len(current) + 1):
                candidate = current[:pos] + [o["id"]] + current[pos:]
                points = make_points(v, candidate, orders_map)
                tl = timeline(points, graph, v["start_minute"])
                if not tl["feasible"]:
                    continue
                key = (tl["total_travel_minutes"], v["id"], pos)
                if best is None or key < best[0]:
                    best = (key, v["id"], candidate)
        if best is None:
            unserved.append({
                "id": o["id"], "node": o["node"],
                "earliest": o["earliest"], "deadline": o["deadline"],
                "reason": (
                    "no feasible (vehicle, position) insertion: "
                    "disconnected leg or missed time window"
                ),
            })
        else:
            sequences[best[1]] = best[2]
    routes = []
    for v in vehicles:
        points = make_points(v, sequences[v["id"]], orders_map)
        routes.append({
            "vehicle_id": v["id"],
            "start": v["start"],
            "end": v["end"],
            "start_minute": v["start_minute"],
            "orders": list(sequences[v["id"]]),
            "timeline": timeline(points, graph, v["start_minute"]),
        })
    return {
        "status": "infeasible" if unserved else "feasible",
        "heuristic": HEURISTIC_NOTE,
        "routes": routes,
        "unserved": unserved,
        "ignored_deadline_updates": ignored,
        "edits": edits,
    }


def evaluate_plan(plan, scenario, truth_edits):
    graph = Graph(scenario["edges"], truth_edits["closed_edges"])
    orders, ignored = effective_orders(scenario, truth_edits)
    orders_map = dict((o["id"], o) for o in orders)
    all_ids = set(o["id"] for o in orders)
    vehicles_by_id = dict((v["id"], v) for v in scenario["vehicles"])
    routes = []
    disconnected = []
    missed = []
    unreached = []
    served = set()
    for r in plan["routes"]:
        v = vehicles_by_id.get(r["vehicle_id"])
        if v is None:
            routes.append({
                "vehicle_id": r["vehicle_id"],
                "error": "vehicle referenced by plan is not in the scenario",
            })
            continue
        points = make_points(v, r["orders"], orders_map)
        tl = timeline(points, graph, v["start_minute"])
        for oid in r["orders"]:
            if oid not in tl["unreached_orders"]:
                served.add(oid)
        for d in tl["disconnected_legs"]:
            disconnected.append(dict([("vehicle_id", v["id"])] + list(d.items())))
        for m in tl["missed_windows"]:
            missed.append(dict([("vehicle_id", v["id"])] + list(m.items())))
        for u in tl["unreached_orders"]:
            unreached.append({"vehicle_id": v["id"], "order_id": u})
        routes.append({
            "vehicle_id": v["id"],
            "orders": list(r["orders"]),
            "timeline": tl,
        })
    unserved = list(plan["unserved"])
    unserved_ids = set(u["id"] for u in unserved)
    unreached_ids = set(u["order_id"] for u in unreached)
    accounted = served | unserved_ids | unreached_ids
    coverage_issue = None
    if served & unserved_ids or served & unreached_ids or unserved_ids & unreached_ids:
        coverage_issue = "an order is accounted for in more than one category"
    if accounted != all_ids:
        coverage_issue = (
            "orders missing from all categories: %s; all=%s" % (
                sorted(all_ids - accounted), sorted(all_ids)
            )
        )
    bad = bool(disconnected or missed or unreached or unserved or coverage_issue)
    return {
        "status": "infeasible" if bad else "feasible",
        "routes": routes,
        "disconnected_legs": disconnected,
        "missed_windows": missed,
        "unreached_orders": unreached,
        "unserved_orders": unserved,
        "orders_total": len(all_ids),
        "orders_served": len(served),
        "orders_unreached": len(unreached_ids),
        "coverage_issue": coverage_issue,
        "ignored_deadline_updates": ignored,
        "truth_edits": truth_edits,
        "note": HEURISTIC_NOTE,
    }


# --------------------------------------------------------------------------
# JSONL I/O and keying
# --------------------------------------------------------------------------
def read_jsonl(path):
    stream = sys.stdin if path == "-" else open(path, "r", encoding="utf-8")
    try:
        for i, line in enumerate(stream):
            line = line.strip()
            if not line:
                continue
            yield i, json.loads(line)
    finally:
        if stream is not sys.stdin:
            stream.close()


def key_of(idx, obj):
    value = obj.get("id") if isinstance(obj, dict) else None
    return str(value) if value is not None else str(idx)


def edits_from_prediction_row(row):
    if "prediction" in row:
        raw = row.get("prediction")
        return normalize_edits({} if raw is None else raw)
    return normalize_edits(dict((k, v) for k, v in row.items() if k != "id"))


def edits_from_target_row(row):
    for key in ("edits", "target", "target_edits", "prediction"):
        if key in row:
            raw = row.get(key)
            return normalize_edits({} if raw is None else raw)
    return normalize_edits(dict((k, v) for k, v in row.items() if k != "id"))


def build_report(idx, raw, predictions, targets):
    sid = key_of(idx, raw)
    scenario = normalize_scenario(raw)
    if scenario["inline_truth"] is not None:
        truth = normalize_edits(scenario["inline_truth"])
    elif sid in targets:
        truth = targets[sid]
    else:
        truth = normalize_edits({})
    baseline_plan = plan_routes(scenario, normalize_edits({}))
    baseline_eval = evaluate_plan(baseline_plan, scenario, truth)
    prediction_reports = []
    for pidx, prow in predictions:
        pid = key_of(pidx, prow)
        if pid != sid:
            continue
        prediction_error = None
        try:
            pedits = edits_from_prediction_row(prow)
        except ValueError as exc:
            pedits = normalize_edits({})
            prediction_error = "invalid prediction: %s" % exc
        pplan = plan_routes(scenario, pedits)
        peval = evaluate_plan(pplan, scenario, truth)
        prediction_reports.append({
            "id": pid,
            "prediction": pedits,
            "prediction_error": prediction_error,
            "plan": pplan,
            "evaluation_under_truth": peval,
        })
    return {
        "scenario_id": sid,
        "line": idx,
        "baseline_plan": baseline_plan,
        "baseline_under_truth": baseline_eval,
        "predictions": prediction_reports,
    }


# --------------------------------------------------------------------------
# Human-readable formatting
# --------------------------------------------------------------------------
def format_plan_text(plan):
    out = []
    for r in plan["routes"]:
        tl = r["timeline"]
        pieces = [r["start"]]
        for leg in tl["legs"]:
            if leg["minutes"] is None:
                pieces.append("-[DISCONNECTED]->" + leg["to"])
            else:
                pieces.append("-[%d]->%s" % (leg["minutes"], leg["to"]))
        desc = "".join(pieces)
        stops = dict(
            (s.get("id"), s) for s in tl["stops"] if s["kind"] == "order"
        )
        win = []
        for oid in r["orders"]:
            s = stops.get(oid)
            if s is None:
                win.append("%s:unreached" % oid)
            else:
                mark = "ok" if s["within_window"] else "MISSED"
                win.append("%s@%d[%d,%d]%s" % (
                    oid, s["arrival"], s["earliest"], s["deadline"], mark
                ))
        extra = ""
        if tl["unreached_orders"]:
            extra += " unreached=%s" % tl["unreached_orders"]
        if tl["missed_windows"]:
            extra += " missed=%s" % [m["order_id"] for m in tl["missed_windows"]]
        if tl["disconnected_legs"]:
            extra += " disconnected_legs=%d" % len(tl["disconnected_legs"])
        out.append("  %s: %s; feasible=%s; orders[%s]%s" % (
            r["vehicle_id"], desc, tl["feasible"], ", ".join(win), extra
        ))
    for u in plan["unserved"]:
        out.append("  UNSERVED %s@%s window[%d,%d]: %s" % (
            u["id"], u["node"], u["earliest"], u["deadline"], u["reason"]
        ))
    if not plan["routes"] and not plan["unserved"]:
        out.append("  (no vehicles and no orders)")
    return out


def format_eval_text(ev):
    out = ["  status=%s; orders_served=%d/%d; orders_unreached=%d" % (
        ev["status"], ev["orders_served"], ev["orders_total"],
        ev.get("orders_unreached", 0)
    )]
    for d in ev["disconnected_legs"]:
        out.append("  disconnected_leg: %s %s->%s" % (
            d["vehicle_id"], d["from"], d["to"]
        ))
    for m in ev["missed_windows"]:
        out.append("  missed_window: %s %s service_start=%d > deadline=%d (arrival=%d)" % (
            m["vehicle_id"], m["order_id"], m["service_start"],
            m["deadline"], m["arrival"]
        ))
    if ev["unreached_orders"]:
        out.append("  unreached_orders=%s" % ev["unreached_orders"])
    if ev["unserved_orders"]:
        out.append("  unserved_orders=%s" % [
            u["id"] for u in ev["unserved_orders"]
        ])
    if ev["coverage_issue"]:
        out.append("  coverage_issue=%s" % ev["coverage_issue"])
    if ev["status"] == "feasible":
        out.append("  no disconnected legs, no missed windows, all orders covered")
    return out


def format_report_text(report):
    lines = []
    sid = report["scenario_id"]
    lines.append(
        "=== Scenario line %d%s ===" % (
            report["line"], " (id=%s)" % sid if sid is not None else ""
        )
    )
    bp = report["baseline_plan"]
    lines.append("Baseline planned route [%s]: %s" % (bp["status"], bp["heuristic"]))
    lines.extend(format_plan_text(bp))
    be = report["baseline_under_truth"]
    lines.append("Baseline plan under ground truth [%s]:" % be["status"])
    lines.extend(format_eval_text(be))
    preds = report["predictions"]
    if not preds:
        lines.append("Predictions: none matched this scenario")
    for p in preds:
        lines.append("Prediction id=%s closed_edges=%s deadline_updates=%s%s" % (
            p["id"], p["prediction"]["closed_edges"],
            p["prediction"]["deadline_updates"],
            " ERROR=%s" % p.get("prediction_error") if p.get("prediction_error") else ""
        ))
        pp = p["plan"]
        lines.append("  Predicted plan [%s]:" % pp["status"])
        lines.extend("  " + x for x in format_plan_text(pp))
        ev = p["evaluation_under_truth"]
        lines.append("  Under ground truth [%s]:" % ev["status"])
        lines.extend("  " + x for x in format_eval_text(ev))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Routing + impact analysis. Heuristic (not a proven optimum): "
            "builds a baseline route plan and evaluates prediction-derived "
            "plans under ground truth. Prints explicit feasible/infeasible "
            "status; never silently drops orders."
        )
    )
    parser.add_argument("scenario", help="scenario JSONL file, or - for stdin")
    parser.add_argument("--predictions", help="optional predictions JSONL {id,prediction}")
    parser.add_argument("--target", help="optional ground-truth edits JSONL {id,edits}")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--out", help="write output to this file instead of stdout")
    args = parser.parse_args(argv)

    try:
        predictions = (
            list(read_jsonl(args.predictions)) if args.predictions else []
        )
        targets = {}
        if args.target:
            for idx, row in read_jsonl(args.target):
                if not isinstance(row, dict):
                    raise ValueError("target row %d must be an object" % idx)
                targets[key_of(idx, row)] = edits_from_target_row(row)
        matched = set()
        reports = []
        for idx, raw in read_jsonl(args.scenario):
            report = build_report(idx, raw, predictions, targets)
            reports.append(report)
            for p in report["predictions"]:
                matched.add(p["id"])
        unmatched = []
        for pidx, prow in predictions:
            pid = key_of(pidx, prow)
            scenario_ids = set(r["scenario_id"] for r in reports)
            if pid not in scenario_ids:
                unmatched.append(pid)
        if args.json:
            text = json.dumps(
                {
                    "heuristic": HEURISTIC_NOTE,
                    "reports": reports,
                    "unmatched_prediction_ids": sorted(set(unmatched)),
                },
                indent=2,
                sort_keys=True,
            )
        else:
            blocks = [format_report_text(r) for r in reports]
            if unmatched:
                blocks.append(
                    "Unmatched prediction ids (no scenario row): %s"
                    % sorted(set(unmatched))
                )
            if not blocks:
                blocks.append("No scenario rows read.")
            text = "\n\n".join(blocks)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        else:
            sys.stdout.write(text + "\n")
        return 0
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        sys.stderr.write("routing.py: error: %s\n" % exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
