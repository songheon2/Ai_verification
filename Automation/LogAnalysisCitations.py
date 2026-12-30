"""Resolve report citations against the evidence sent for this analysis."""
import json
from math import fsum, isfinite
import re

from Automation.LogAnalysisIndex import LOG_FILES
from Automation.LogAnalysisScope import neuron_of


_BASE = r"(?:run|compare):(?:" + "|".join(map(re.escape, LOG_FILES)) + r"):[1-9]\d{0,9}"
_REFERENCE = re.compile(r"\[(" + _BASE + r")(?:#([1-9]\d{0,2}))?\]")
_EVIDENCE = re.compile(r'"(?:evidence|example_evidence)"\s*:\s*"(' + _BASE + r')"')
_BRANCH_PREFIX = f"run:{LOG_FILES[1]}:"
_NEURON = re.compile(r"\bL(\d+)\s*:?\s*N(\d+)\b", re.I)
_MODEL_NEURON = re.compile(r"^([zh])(\d+)_(\d+)(?:_|$)")


def _tree_location(record):
    layer, neuron = neuron_of(record)
    round_id, depth = record.get("round_index"), record.get("depth")
    phase = {"+": "활성", "-": "비활성"}.get(record.get("phase"))
    if None in (layer, neuron, round_id, depth, phase):
        return {}
    split = record.get("split_number")
    location = f"R{round_id}의 L{layer} N{neuron} 탐색 트리 · 깊이 {depth}"
    if type(split) is int:
        location += f" · Split #{split}"
    return {"label": location, "round": round_id, "layer": layer, "neuron": neuron,
            "depth": depth, "split": split, "phase": phase}


def _restore_tree_citations(result):
    """Attach locations to older saved links using branch starts from their audit."""
    targets = [target for choices in result.get("citation_targets", {}).values() for target in choices
               if target.get("topic") == "tree" and target.get("branchId") and "phase" not in target]
    if not targets:
        return
    branches = {}
    for entry in result.get("queries", []):
        for row in entry.get("response", {}).get("records", []):
            record = row.get("data", {})
            if record.get("event") == "branch_start" and record.get("branch_id"):
                branches[record["branch_id"]] = record
    for target in targets:
        target.update(_tree_location(branches.get(target["branchId"], {})))


def _latest_initial_updates(records, end_line, round_id):
    updates = {}
    for line, record in records:
        if line >= end_line or record.get("round_index") != round_id or record.get("source") != "initial":
            continue
        if record.get("kind") == "bounds":
            break
        if record.get("kind") == "bound_updates":
            for item, change in reversed(list(enumerate(record.get("changes") or [], 1))):
                if isinstance(change, dict) and change.get("variable"):
                    updates.setdefault(change["variable"], (line, change.get("source_item", item), change))
    return updates


def _initial_range_target(record, line, item, updates):
    round_id = record.get("round_index")
    if record.get("kind") != "bounds" or record.get("source") != "initial" or type(round_id) is not int:
        return None
    ranges = [(i, value) for i, value in enumerate(record.get("ranges") or [], 1)
              if isinstance(value, dict) and (item is None or value.get("source_item", i) == item)]
    if len(ranges) != 1:
        return None
    i, value = ranges[0]
    layer, neuron = neuron_of(value)
    variable = value.get("variable")
    if layer is None or neuron is None or not variable:
        return None
    target = {"topic": "mechanisms", "label": f"R{round_id}의 L{layer} N{neuron} 초기 경계 유도",
              "round": round_id, "layer": layer, "neuron": neuron, "role": "z", "variable": variable,
              "line": line, "item": value.get("source_item", i), "before": value.get("before"),
              "after": value.get("after"), "initialRange": True}
    change = updates.get(variable)
    if change and change[2].get("after") == target["after"]:
        target.update(line=change[0], item=change[1], observedAt=change[2].get("observed_at"))
        target.pop("initialRange")
    return target


def _split_location(record):
    split_id = record.get("split_id")
    layer, neuron = neuron_of(record)
    phase = {"+": "시작", "-": "종료"}.get(record.get("event"))
    number = record.get("split_number")
    if type(number) is not int and isinstance(split_id, str):
        match = re.fullmatch(r"(?:[0-9a-f]{32}|trace)-(\d+)", split_id)
        number = int(match[1]) if match else None
    return {"topic": "relu", "label": "ReLU 분기 이력", "splitId": split_id, "split": number,
            "layer": layer, "neuron": neuron, "phase": phase, "observedAt": record.get("timestamp")}


def _finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def _solver_detail(record, witness, mentioned_neurons):
    context = witness.get("witness_context") or {}
    inputs, outputs = context.get("inputs") or {}, context.get("outputs") or {}
    event = record.get("event")
    if event == "solver_end" and record.get("status") == "SAT":
        model = record.get("model") or {}
        values, neurons = {}, {}
        for name, expression in inputs.items():
            coeffs, constant = expression.get("coeffs") or {}, expression.get("constant", 0)
            if _finite_number(constant) and all(_finite_number(c) and _finite_number(model.get(var)) for var, c in coeffs.items()):
                try:
                    value = fsum(c * model[var] for var, c in coeffs.items()) + constant
                except (OverflowError, ValueError):
                    continue
                if _finite_number(value):
                    values[name] = value
        for name, var in outputs.items():
            if _finite_number(model.get(var)):
                values[name] = model[var]
        if mentioned_neurons:
            for var, value in model.items():
                match = _MODEL_NEURON.match(var)
                if match and _finite_number(value):
                    key = f"L{int(match[2])}:N{int(match[3])}"
                    if key in mentioned_neurons:
                        neurons.setdefault(key, {})[match[1]] = value
        if values or neurons:
            return {"label": "반례 후보 값", "values": values, "neurons": neurons}
    if event == "theory_result" and record.get("inequalities"):
        aliases = {var: (name, 1, 0) for name, var in outputs.items()}
        for name, expression in inputs.items():
            coeffs = expression.get("coeffs") or {}
            constant = expression.get("constant", 0)
            if len(coeffs) == 1 and _finite_number(constant):
                var, coefficient = next(iter(coeffs.items()))
                if _finite_number(coefficient) and coefficient:
                    aliases[var] = (name, coefficient, constant)
        conditions = []
        for inequality in record["inequalities"]:
            coeffs, lower = inequality.get("coeffs") or {}, inequality.get("lower")
            if len(coeffs) != 1 or not _finite_number(lower):
                continue
            var, coefficient = next(iter(coeffs.items()))
            if var in aliases and _finite_number(coefficient) and coefficient:
                name, scale, offset = aliases[var]
                bound = scale * (lower / coefficient) + offset
                condition = [name, ">=" if (coefficient > 0) == (scale > 0) else "<=", bound]
                if _finite_number(bound) and condition not in conditions:
                    conditions.append(condition)
        if conditions:
            return {"label": "입출력 선형 제약", "conditions": conditions}
    return {}


def _mentioned_neurons(report):
    return {f"L{int(layer)}:N{int(neuron)}" for layer, neuron in _NEURON.findall(report)
            if len(layer) <= 9 and len(neuron) <= 9}


def restore_saved_citations(result):
    _restore_tree_citations(result)
    targets = result.setdefault("citation_targets", {})
    report = result.get("analysis", "")
    refs = _REFERENCE.findall(report)
    if not refs:
        return
    records, initial = {}, {}
    for entry in result.get("queries", []):
        response = entry.get("response")
        for row in response.get("records", []) if isinstance(response, dict) else ():
            reference, record = row.get("evidence", ""), row.get("data", {})
            if reference.startswith(_BRANCH_PREFIX) and record.get("source") == "initial":
                if (line := reference.removeprefix(_BRANCH_PREFIX)).isdigit():
                    initial[int(line)] = record
            if reference.startswith((f"run:{LOG_FILES[0]}:", f"run:{LOG_FILES[2]}:")):
                records[reference] = record
    candidates = sorted(initial.items(), reverse=True)
    witness = next((record for record in records.values() if record.get("event") == "solver_end"), {})
    mentioned = _mentioned_neurons(report)
    for base, suffix in dict.fromkeys(refs):
        item = int(suffix) if suffix else None
        key = base + (f"#{item}" if item else "")
        if not item and base in records:
            for target in targets.get(base, []):
                if target.get("topic") == "dpll":
                    target.update(_solver_detail(records[base], witness, mentioned))
                elif target.get("topic") == "relu":
                    target.update(_split_location(records[base]))
        if key in targets or not base.startswith(_BRANCH_PREFIX):
            continue
        line = int(base.removeprefix(_BRANCH_PREFIX))
        record = initial.get(line)
        if not record or record.get("kind") != "bounds":
            continue
        updates = _latest_initial_updates(candidates, line, record.get("round_index"))
        if target := _initial_range_target(record, line, item, updates):
            targets[key] = [target]


def cited_records(report, context, audit):
    if not (references := list(_REFERENCE.finditer(report))):
        return []
    # Only run evidence and read-only tool results count. Questions and past answers do not.
    supplied = set(_EVIDENCE.findall(json.dumps(context.get("runs", []))))
    if context.get("truncated"):
        supplied.update(_EVIDENCE.findall(context.get("preview", "")))
    for entry in audit:
        response = entry["response"]
        supplied.update(_EVIDENCE.findall(json.dumps(response)))
        if isinstance(response, dict) and response.get("truncated"):
            supplied.update(_EVIDENCE.findall(response.get("preview", "")))
    return list(dict.fromkeys((base, int(item) if item else None)
                              for base, item in (match.groups() for match in references)
                              if base in supplied))


def navigation_targets(index, citations, report=""):
    targets = {}
    if not citations:
        return targets
    lines_by_file = {}
    for reference, item in citations:
        run_id, file, line = reference.split(":")
        if run_id == "run":
            lines_by_file.setdefault(file, {}).setdefault(int(line), []).append((reference, item))
    witness, mentioned = {}, _mentioned_neurons(report)
    if LOG_FILES[0] in lines_by_file:
        row = index.db.execute("SELECT raw FROM events WHERE file=? AND event='solver_end' ORDER BY line DESC LIMIT 1",
                               (LOG_FILES[0],)).fetchone()
        if row:
            witness = json.loads(row[0])
    for file, lines in lines_by_file.items():
        marks = ",".join("?" for _ in lines)
        for line, raw in index.db.execute(f"SELECT line,raw FROM events WHERE file=? AND line IN ({marks})",
                                          (file, *lines)):
            record = json.loads(raw)
            event, kind = record.get("event"), record.get("kind")
            round_id = record.get("round_index", record.get("round"))
            branch_id = record.get("branch_id")
            if kind == "bounds" and record.get("source") == "initial":
                prior = index.db.execute(
                    "SELECT line,raw FROM events WHERE file=? AND round=? AND line<? AND event='relu_mechanism' "
                    "AND kind IN ('bounds','bound_updates') AND json_extract(raw,'$.source')='initial' ORDER BY line DESC",
                    (file, round_id, line),
                )
                updates = _latest_initial_updates(((i, json.loads(row)) for i, row in prior), line, round_id)
                for reference, item in lines[line]:
                    if target := _initial_range_target(record, line, item, updates):
                        targets[reference + (f"#{item}" if item else "")] = [target]
                continue
            for reference, item in lines[line]:
                target = {"round": round_id, "line": line, "result": record.get("result", record.get("status")),
                          "seconds": record.get("duration_seconds")}
                if event in ("branch_start", "branch_end") and branch_id:
                    start = record
                    if event == "branch_end":
                        row = index.db.execute("SELECT raw FROM events WHERE file=? AND branch_id=? AND event='branch_start' LIMIT 1",
                                               (file, branch_id)).fetchone()
                        start = json.loads(row[0]) if row else {}
                    location = _tree_location(start)
                    if not location:
                        continue
                    target.update(topic="tree", branchId=branch_id, **location)
                elif event == "relu_stable" or kind == "bound_updates":
                    changes = record.get("records" if event == "relu_stable" else "changes") or []
                    selected = [(i, change) for i, change in enumerate(changes, 1)
                                if isinstance(change, dict) and (item is None or i == item)]
                    if len(selected) != 1 or type(round_id) is not int:
                        continue
                    i, change = selected[0]
                    layer, neuron = neuron_of(change)
                    if layer is None or neuron is None or not change.get("variable"):
                        continue
                    targets[reference + (f"#{item}" if item else "")] = [{
                        **target, "topic": "mechanisms", "label": f"R{round_id}의 L{layer} N{neuron} 경계 유도",
                        "layer": layer, "neuron": neuron,
                        "stable": event == "relu_stable", "item": change.get("source_item", i),
                        "variable": change["variable"], "role": change.get("role"), "observedAt": change.get("observed_at"),
                        "before": change.get("before"), "after": change.get("after"),
                    }]
                    continue
                elif file == LOG_FILES[0]:
                    simplex = isinstance(event, str) and event.startswith("simplex_")
                    target.update(topic="simplex" if simplex else "dpll", label="Simplex · LP" if simplex else "DPLL · Theory")
                    target["call"] = record.get("call_number")
                    target["callId"] = record.get("call_id")
                    if not simplex:
                        target.update(_solver_detail(record, witness, mentioned))
                elif file == LOG_FILES[2]:
                    target.update(_split_location(record))
                else:
                    continue
                if item is None:
                    targets[reference] = [target]
    return targets
