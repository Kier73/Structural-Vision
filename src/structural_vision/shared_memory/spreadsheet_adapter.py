"""Spreadsheet / Tabular grid adapter with formula DAG & exact Fraction recalculation.

Preserves native `(sheet, row, col, a1)` coordinates, formula dependency DAG
edges (`depends_on`, `depended_by`), row/column geometry (`in_row`, `in_col`,
`adjacent_row`, `adjacent_col`), exact rational recalculation (`fractions.Fraction`)
via a real recursive-descent parser (ZERO `eval()`), cycle detection (`conflict`),
and exact claimed-vs-recalculated residual verification.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from .adapter_base import AdapterBundle, clamp, make_obs_id
from .types import (
    PredictiveResidualRecord,
    ReusableAbstraction,
    SharedMemoryError,
    SourceLinkedObservation,
    StructuralNode,
    StructuralRelationship,
    UncertaintyRecord,
    sha256_payload,
)

_CELL_REF_RE = re.compile(r"^(?:([A-Za-z_][A-Za-z0-9_]*)!)?\$?([A-Za-z]{1,3})\$?(\d+)$")
_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<NUMBER>\d+(?:\.\d+)?)"
    r"|(?P<RANGE>(?:[A-Za-z_][A-Za-z0-9_]*!)?\$?[A-Za-z]{1,3}\$?\d+:\$?[A-Za-z]{1,3}\$?\d+)"
    r"|(?P<CELL>(?:[A-Za-z_][A-Za-z0-9_]*!)?\$?[A-Za-z]{1,3}\$?\d+)(?!\s*\()"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<OP><=|>=|<>|[+\-*/^(),=<>])"
    r")"
)


def col_letters_to_index(letters: str) -> int:
    """Convert Excel column letters ('A' -> 1, 'Z' -> 26, 'AA' -> 27)."""
    total = 0
    for ch in letters.upper():
        if not ("A" <= ch <= "Z"):
            raise SharedMemoryError(f"invalid column letters {letters!r}")
        total = total * 26 + (ord(ch) - ord("A") + 1)
    return total


def index_to_col_letters(col: int) -> str:
    """Convert 1-based column index to A1 column letters."""
    if col < 1:
        raise SharedMemoryError("column index must be >= 1")
    chars: list[str] = []
    n = col
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def parse_a1(a1: str) -> tuple[int, int]:
    """Parse 'B3' -> (row=3, col=2)."""
    m = _CELL_REF_RE.match(a1.strip())
    if not m:
        raise SharedMemoryError(f"invalid A1 coordinate {a1!r}")
    return int(m.group(3)), col_letters_to_index(m.group(2))


def format_a1(row: int, col: int) -> str:
    if row < 1 or col < 1:
        raise SharedMemoryError("row and col must be >= 1")
    return f"{index_to_col_letters(col)}{row}"


def expand_range(range_expr: str) -> list[str]:
    """Expand 'A1:B3' (optionally prefixed with Sheet1!) into canonical A1 addresses."""
    sheet_prefix = ""
    body = range_expr
    if "!" in range_expr:
        sheet_prefix, body = range_expr.split("!", 1)
        sheet_prefix = f"{sheet_prefix}!"
    start_ref, end_ref = body.split(":", 1)
    r0, c0 = parse_a1(start_ref)
    r1, c1 = parse_a1(end_ref)
    r_lo, r_hi = min(r0, r1), max(r0, r1)
    c_lo, c_hi = min(c0, c1), max(c0, c1)
    if (r_hi - r_lo + 1) * (c_hi - c_lo + 1) > 10_000:
        raise SharedMemoryError(f"formula range {range_expr!r} exceeds 10,000 cells")
    out: list[str] = []
    for r in range(r_lo, r_hi + 1):
        for c in range(c_lo, c_hi + 1):
            out.append(f"{sheet_prefix}{format_a1(r, c)}")
    return out


class FormulaSyntaxError(SharedMemoryError):
    """Invalid spreadsheet formula syntax or unsupported operation."""


def tokenize_formula(formula: str) -> list[tuple[str, str]]:
    """Tokenize a spreadsheet formula starting with '='."""
    expr = formula.strip().removeprefix("=")
    pos = 0
    tokens: list[tuple[str, str]] = []
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise FormulaSyntaxError(f"unexpected character in formula at {pos}: {expr[pos:]!r}")
        kind = m.lastgroup
        assert kind is not None
        val = m.group(kind)
        if kind in {"CELL", "RANGE"}:
            val = val.replace("$", "")
            if "!" in val:
                sheet, rest = val.split("!", 1)
                val = f"{sheet}!{rest.upper()}"
            else:
                val = val.upper()
        elif kind == "IDENT":
            val = val.upper()
        tokens.append((kind, val))
        pos = m.end()
    return tokens


def extract_formula_dependencies(formula: str) -> tuple[str, ...]:
    """Return deduplicated, ordered canonical A1 cell references in `formula`."""
    tokens = tokenize_formula(formula)
    seen: set[str] = set()
    deps: list[str] = []
    for kind, val in tokens:
        if kind == "CELL":
            bare = val.split("!", 1)[-1]
            if bare not in seen:
                seen.add(bare)
                deps.append(bare)
        elif kind == "RANGE":
            for ref in expand_range(val):
                bare = ref.split("!", 1)[-1]
                if bare not in seen:
                    seen.add(bare)
                    deps.append(bare)
    return tuple(deps)


class _ExactFormulaEvaluator:
    """Recursive-descent exact `Fraction` evaluator for spreadsheet formulas."""

    def __init__(self, tokens: list[tuple[str, str]], lookup: Mapping[str, Fraction]) -> None:
        self.tokens = tokens
        self.lookup = lookup
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected_kind: str | None = None, expected_val: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise FormulaSyntaxError("unexpected end of formula")
        if expected_kind is not None and tok[0] != expected_kind:
            raise FormulaSyntaxError(f"expected {expected_kind}, got {tok}")
        if expected_val is not None and tok[1] != expected_val:
            raise FormulaSyntaxError(f"expected {expected_val!r}, got {tok[1]!r}")
        self.pos += 1
        return tok

    def evaluate(self) -> Fraction:
        result = self._parse_comparison()
        if self._peek() is not None:
            raise FormulaSyntaxError(f"trailing token {self._peek()}")
        return result

    def _parse_comparison(self) -> Fraction:
        left = self._parse_add_sub()
        tok = self._peek()
        if tok and tok[0] == "OP" and tok[1] in {"=", "<>", "<", "<=", ">", ">="}:
            op = self._consume("OP")[1]
            right = self._parse_add_sub()
            cond = (
                (left == right) if op == "=" else
                (left != right) if op == "<>" else
                (left < right) if op == "<" else
                (left <= right) if op == "<=" else
                (left > right) if op == ">" else
                (left >= right)
            )
            return Fraction(1 if cond else 0)
        return left

    def _parse_add_sub(self) -> Fraction:
        left = self._parse_mul_div()
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in {"+", "-"}:
            op = self._consume("OP")[1]
            right = self._parse_mul_div()
            left = left + right if op == "+" else left - right
        return left

    def _parse_mul_div(self) -> Fraction:
        left = self._parse_power()
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in {"*", "/"}:
            op = self._consume("OP")[1]
            right = self._parse_power()
            if op == "*":
                left = left * right
            else:
                if right == 0:
                    raise FormulaSyntaxError("division by zero in spreadsheet formula")
                left = left / right
        return left

    def _parse_power(self) -> Fraction:
        base = self._parse_unary()
        tok = self._peek()
        if tok and tok[0] == "OP" and tok[1] == "^":
            self._consume("OP", "^")
            exp = self._parse_unary()
            if exp.denominator != 1 or abs(exp.numerator) > 20:
                raise FormulaSyntaxError("only integer exponents in [-20, 20] are supported exactly")
            return base ** exp.numerator
        return base

    def _parse_unary(self) -> Fraction:
        tok = self._peek()
        if tok and tok[0] == "OP" and tok[1] in {"+", "-"}:
            op = self._consume("OP")[1]
            val = self._parse_unary()
            return -val if op == "-" else val
        return self._parse_primary()

    def _parse_arg_values(self) -> list[Fraction]:
        """Parse function argument list, expanding cell ranges into flat Fraction lists."""
        values: list[Fraction] = []
        tok = self._peek()
        if tok and tok == ("OP", ")"):
            return values
        while True:
            cur = self._peek()
            if cur and cur[0] == "RANGE":
                rng = self._consume("RANGE")[1]
                for ref in expand_range(rng):
                    bare = ref.split("!", 1)[-1]
                    if bare not in self.lookup:
                        raise FormulaSyntaxError(f"missing cell value for {bare}")
                    values.append(self.lookup[bare])
            else:
                values.append(self._parse_comparison())
            nxt = self._peek()
            if nxt and nxt == ("OP", ","):
                self._consume("OP", ",")
                continue
            break
        return values

    def _parse_primary(self) -> Fraction:
        tok = self._peek()
        if tok is None:
            raise FormulaSyntaxError("unexpected end of formula")
        kind, val = tok
        if kind == "NUMBER":
            self._consume("NUMBER")
            return Fraction(val)
        if kind == "CELL":
            self._consume("CELL")
            bare = val.split("!", 1)[-1]
            if bare not in self.lookup:
                raise FormulaSyntaxError(f"unreferenced or missing numeric cell {bare}")
            return self.lookup[bare]
        if kind == "OP" and val == "(":
            self._consume("OP", "(")
            inner = self._parse_comparison()
            self._consume("OP", ")")
            return inner
        if kind == "IDENT":
            fn_name = self._consume("IDENT")[1]
            self._consume("OP", "(")
            if fn_name == "IF":
                cond = self._parse_comparison()
                self._consume("OP", ",")
                then_val = self._parse_comparison()
                self._consume("OP", ",")
                else_val = self._parse_comparison()
                self._consume("OP", ")")
                return then_val if cond != 0 else else_val
            args = self._parse_arg_values()
            self._consume("OP", ")")
            if fn_name == "SUM":
                return sum(args, Fraction(0))
            if fn_name in {"AVG", "AVERAGE"}:
                if not args:
                    raise FormulaSyntaxError(f"{fn_name} requires at least one argument")
                return sum(args, Fraction(0)) / len(args)
            if fn_name == "MIN":
                if not args:
                    raise FormulaSyntaxError("MIN requires at least one argument")
                return min(args)
            if fn_name == "MAX":
                if not args:
                    raise FormulaSyntaxError("MAX requires at least one argument")
                return max(args)
            if fn_name == "COUNT":
                return Fraction(len(args))
            if fn_name == "ABS":
                if len(args) != 1:
                    raise FormulaSyntaxError("ABS requires exactly 1 argument")
                return abs(args[0])
            raise FormulaSyntaxError(f"unsupported spreadsheet function {fn_name!r}")
        raise FormulaSyntaxError(f"unexpected token {tok}")


def evaluate_formula_exact(formula: str, cell_values: Mapping[str, Fraction]) -> Fraction:
    """Evaluate a spreadsheet formula exactly in Q (fractions.Fraction)."""
    tokens = tokenize_formula(formula)
    return _ExactFormulaEvaluator(tokens, cell_values).evaluate()


def _to_fraction_or_none(value: Any) -> Fraction | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return Fraction(str(value))
    if isinstance(value, str):
        s = value.strip()
        if not s or s.startswith("="):
            return None
        try:
            return Fraction(s)
        except ValueError:
            return None
    return None


class SpreadsheetGridAdapter:
    """Geometry-preserving spreadsheet adapter with formula DAG & exact recalculation."""

    modality = "spreadsheet"

    @staticmethod
    def normalize_sheet_input(data: Any) -> dict[str, Any]:
        """Normalize dict/grid/CSV spreadsheet inputs into canonical `{sheet, cells}` form.

        Accepted forms:
        1. `{"sheet": "Sheet1", "cells": {"A1": value_or_dict, ...}}`
           where each cell value can be a scalar, a formula string `"=SUM(A1:A3)"`,
           or a dict `{"formula": "=...", "claimed": 42, "value": ...}`.
        2. 2D list of rows `[[header1, header2], [10, "=A2*2"], ...]`.
        3. CSV string.
        """
        sheet_name = "Sheet1"
        cells: dict[str, dict[str, Any]] = {}

        if isinstance(data, str):
            reader = csv.reader(io.StringIO(data, newline=""))
            rows = list(reader)
            data = rows

        if isinstance(data, Mapping):
            sheet_name = str(data.get("sheet", "Sheet1"))
            raw_cells = data.get("cells")
            if isinstance(raw_cells, Mapping):
                for raw_a1, spec in raw_cells.items():
                    a1 = str(raw_a1).strip().upper()
                    r, c = parse_a1(a1)
                    if isinstance(spec, Mapping):
                        formula = spec.get("formula")
                        val = spec.get("value")
                        claimed = spec.get("claimed", spec.get("cached"))
                        if isinstance(val, str) and val.strip().startswith("=") and formula is None:
                            formula = val.strip()
                            val = None
                        cells[a1] = {
                            "row": r,
                            "col": c,
                            "a1": a1,
                            "formula": str(formula).strip() if formula is not None else None,
                            "value": val,
                            "claimed": claimed,
                        }
                    elif isinstance(spec, str) and spec.strip().startswith("="):
                        cells[a1] = {
                            "row": r,
                            "col": c,
                            "a1": a1,
                            "formula": spec.strip(),
                            "value": None,
                            "claimed": None,
                        }
                    else:
                        cells[a1] = {
                            "row": r,
                            "col": c,
                            "a1": a1,
                            "formula": None,
                            "value": spec,
                            "claimed": None,
                        }
            elif isinstance(data.get("rows"), Sequence):
                data = data["rows"]
            else:
                raise SharedMemoryError("spreadsheet mapping must provide 'cells' or 'rows'")

        if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            for r_idx, row in enumerate(data, start=1):
                for c_idx, cell_val in enumerate(row, start=1):
                    a1 = format_a1(r_idx, c_idx)
                    if isinstance(cell_val, str) and cell_val.strip().startswith("="):
                        cells[a1] = {
                            "row": r_idx,
                            "col": c_idx,
                            "a1": a1,
                            "formula": cell_val.strip(),
                            "value": None,
                            "claimed": None,
                        }
                    else:
                        cells[a1] = {
                            "row": r_idx,
                            "col": c_idx,
                            "a1": a1,
                            "formula": None,
                            "value": cell_val,
                            "claimed": None,
                        }

        max_row = max((int(c["row"]) for c in cells.values()), default=0)
        max_col = max((int(c["col"]) for c in cells.values()), default=0)
        return {
            "sheet": sheet_name,
            "row_count": max_row,
            "col_count": max_col,
            "cells": cells,
        }

    @classmethod
    def extract_coarse_skeleton(cls, data: Any) -> dict[str, Any]:
        """Extract headers, dimensions, and formula dependency graph without raw data values."""
        norm = cls.normalize_sheet_input(data)
        cells = norm["cells"]
        headers: dict[str, Any] = {}
        formula_skeleton: dict[str, dict[str, Any]] = {}
        data_rows: set[int] = set()
        for a1, info in sorted(cells.items()):
            r = int(info["row"])
            if r == 1 and info["formula"] is None:
                headers[a1] = info["value"]
            if info["formula"] is not None:
                deps = list(extract_formula_dependencies(info["formula"]))
                formula_skeleton[a1] = {
                    "row": r,
                    "col": int(info["col"]),
                    "formula": info["formula"],
                    "dependencies": deps,
                    "claimed": info["claimed"],
                }
            elif r > 1:
                data_rows.add(r)

        # Partition non-header rows into compact row blocks (size 2 rows per block)
        sorted_rows = sorted(data_rows)
        blocks: list[dict[str, Any]] = []
        for idx in range(0, len(sorted_rows), 2):
            chunk = sorted_rows[idx : idx + 2]
            block_cells = sorted(
                a1 for a1, info in cells.items() if int(info["row"]) in chunk
            )
            blocks.append(
                {
                    "block_id": f"rows_{chunk[0]}_{chunk[-1]}",
                    "row_start": chunk[0],
                    "row_end": chunk[-1],
                    "cell_addresses": block_cells,
                }
            )

        return {
            "sheet": norm["sheet"],
            "row_count": norm["row_count"],
            "col_count": norm["col_count"],
            "headers": headers,
            "formulas": formula_skeleton,
            "row_blocks": blocks,
        }

    @staticmethod
    def _detect_cycles_and_toposort(
        dep_graph: Mapping[str, tuple[str, ...]],
    ) -> tuple[list[str], set[str]]:
        """3-color DFS returning topological order (deps first) and cyclic nodes."""
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        order: list[str] = []
        cycles: set[str] = set()
        path_stack: list[str] = []

        def dfs(node: str) -> None:
            st = state.get(node, 0)
            if st == 2:
                return
            if st == 1:
                if node in path_stack:
                    idx = path_stack.index(node)
                    cycles.update(path_stack[idx:])
                cycles.add(node)
                return
            state[node] = 1
            path_stack.append(node)
            for dep in dep_graph.get(node, ()):
                if dep in dep_graph:
                    dfs(dep)
                    if dep in cycles:
                        cycles.add(node)
            path_stack.pop()
            state[node] = 2
            order.append(node)

        for node in sorted(dep_graph):
            dfs(node)
        return order, cycles

    def coarse_observe(
        self,
        source_uri: str,
        skeleton: Mapping[str, Any],
        *,
        source_revision: str,
        revision: int,
    ) -> AdapterBundle:
        """Register sheet schema, formula dependency DAG, and unexamined row blocks."""
        sheet = str(skeleton["sheet"])
        row_count = int(skeleton["row_count"])
        col_count = int(skeleton["col_count"])
        formulas: Mapping[str, Mapping[str, Any]] = skeleton.get("formulas", {})
        headers: Mapping[str, Any] = skeleton.get("headers", {})
        row_blocks: Sequence[Mapping[str, Any]] = skeleton.get("row_blocks", ())

        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=source_uri,
            source_revision=source_revision,
        )
        root_id = f"sheet:{source_uri}:{sheet}:root"
        bundle.nodes.append(
            StructuralNode(
                node_id=root_id,
                modality=self.modality,
                kind="spreadsheet_sheet",
                source_uri=source_uri,
                source_revision=source_revision,
                native_address={"sheet": sheet, "row_count": row_count, "col_count": col_count},
                summary_features={
                    "row_count": float(row_count),
                    "col_count": float(col_count),
                    "formula_count": float(len(formulas)),
                    "block_count": float(len(row_blocks)),
                },
                metadata={"headers": dict(headers)},
            )
        )
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, root_id, revision, "coarse"),
                node_id=root_id,
                modality=self.modality,
                source_uri=source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(dict(skeleton)),
                native_address={"sheet": sheet, "scope": "spreadsheet_skeleton"},
                revision_recorded=revision,
                payload=dict(skeleton),
                is_coarse=True,
            )
        )
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=root_id,
                modality=self.modality,
                epistemic_uncertainty=0.12,
                variance=0.0,
                entropy=0.0,
                status="observed",
                reason="sheet_schema_and_formula_dag_indexed",
                revision=revision,
                acquisition_cost=1.0,
            )
        )

        # Build formula dependency map & cycle detection
        dep_map = {a1: tuple(info["dependencies"]) for a1, info in formulas.items()}
        _, cyclic_cells = self._detect_cycles_and_toposort(dep_map)
        fanin_counts: dict[str, int] = {}
        for deps in dep_map.values():
            for d in deps:
                fanin_counts[d] = fanin_counts.get(d, 0) + 1

        # Create formula nodes & DAG edges
        created_cells: set[str] = set()
        for a1, info in sorted(formulas.items()):
            nid = f"sheet:{source_uri}:{sheet}:{a1}"
            created_cells.add(a1)
            is_cycle = a1 in cyclic_cells
            claimed_frac = _to_fraction_or_none(info.get("claimed"))
            bundle.nodes.append(
                StructuralNode(
                    node_id=nid,
                    modality=self.modality,
                    kind="spreadsheet_formula_cell",
                    source_uri=source_uri,
                    source_revision=source_revision,
                    native_address={
                        "sheet": sheet,
                        "row": int(info["row"]),
                        "col": int(info["col"]),
                        "a1": a1,
                        "cell_addresses": sorted({a1, *info["dependencies"]}),
                    },
                    summary_features={
                        "row": float(info["row"]),
                        "col": float(info["col"]),
                        "dependency_count": float(len(info["dependencies"])),
                        "claimed_value": float(claimed_frac) if claimed_frac is not None else 0.0,
                        "has_claimed_value": 1.0 if claimed_frac is not None else 0.0,
                    },
                    metadata={
                        "formula": info["formula"],
                        "dependencies": list(info["dependencies"]),
                        "claimed": info.get("claimed"),
                        "cyclic": is_cycle,
                    },
                )
            )
            bundle.relationships.append(
                StructuralRelationship(root_id, "contains_cell", nid, self.modality, {"a1": a1})
            )
            bundle.uncertainties.append(
                UncertaintyRecord(
                    node_id=nid,
                    modality=self.modality,
                    epistemic_uncertainty=0.95 if is_cycle else clamp(0.65 + 0.06 * len(info["dependencies"]), 0.5, 0.92),
                    variance=0.5 if is_cycle else 0.2,
                    entropy=math.log2(2.0 + len(info["dependencies"])),
                    status="conflict" if is_cycle else "unexamined",
                    reason="circular_formula_reference" if is_cycle else "formula_inputs_unverified",
                    revision=revision,
                    acquisition_cost=max(1.0, float(len(info["dependencies"]) + 1)),
                )
            )
            for dep_a1 in info["dependencies"]:
                dep_nid = f"sheet:{source_uri}:{sheet}:{dep_a1}"
                if dep_a1 not in created_cells and dep_a1 not in formulas:
                    created_cells.add(dep_a1)
                    dr, dc = parse_a1(dep_a1)
                    bundle.nodes.append(
                        StructuralNode(
                            node_id=dep_nid,
                            modality=self.modality,
                            kind="spreadsheet_cell_stub",
                            source_uri=source_uri,
                            source_revision=source_revision,
                            native_address={"sheet": sheet, "row": dr, "col": dc, "a1": dep_a1},
                            summary_features={"row": float(dr), "col": float(dc)},
                            metadata={"unacquired": True},
                        )
                    )
                    bundle.uncertainties.append(
                        UncertaintyRecord(
                            node_id=dep_nid,
                            modality=self.modality,
                            epistemic_uncertainty=0.60,
                            variance=0.15,
                            entropy=1.0,
                            status="unexamined",
                            reason="formula_dependency_unacquired",
                            revision=revision,
                            acquisition_cost=1.0,
                        )
                    )
                bundle.relationships.append(
                    StructuralRelationship(nid, "depends_on", dep_nid, self.modality, {"formula": info["formula"]})
                )
                bundle.relationships.append(
                    StructuralRelationship(dep_nid, "depended_by", nid, self.modality, {"formula": info["formula"]})
                )

        # Register coarse unexamined row blocks (so attention can target blocks too)
        for blk in row_blocks:
            bid = f"sheet:{source_uri}:{sheet}:{blk['block_id']}"
            dep_weight = sum(fanin_counts.get(a1, 0) for a1 in blk["cell_addresses"])
            bundle.nodes.append(
                StructuralNode(
                    node_id=bid,
                    modality=self.modality,
                    kind="spreadsheet_row_block",
                    source_uri=source_uri,
                    source_revision=source_revision,
                    native_address={
                        "sheet": sheet,
                        "row_start": int(blk["row_start"]),
                        "row_end": int(blk["row_end"]),
                        "cell_addresses": list(blk["cell_addresses"]),
                    },
                    summary_features={
                        "row_start": float(blk["row_start"]),
                        "row_end": float(blk["row_end"]),
                        "cell_count": float(len(blk["cell_addresses"])),
                        "formula_fanout": float(dep_weight),
                    },
                    metadata={"block_id": blk["block_id"]},
                )
            )
            bundle.relationships.append(
                StructuralRelationship(root_id, "contains_block", bid, self.modality, {})
            )
            unc = clamp(0.40 + 0.15 * min(3, dep_weight), 0.35, 0.88)
            bundle.uncertainties.append(
                UncertaintyRecord(
                    node_id=bid,
                    modality=self.modality,
                    epistemic_uncertainty=unc,
                    variance=0.12,
                    entropy=math.log2(2.0 + len(blk["cell_addresses"])),
                    status="unexamined",
                    reason="row_block_cells_unexamined",
                    revision=revision,
                    acquisition_cost=max(1.0, len(blk["cell_addresses"]) / 2.0),
                )
            )

        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:spreadsheet:{source_uri}:{sheet}:dag",
                modality=self.modality,
                kind="spreadsheet_formula_dag",
                source_uri=source_uri,
                node_ids=tuple(n.node_id for n in bundle.nodes),
                schema_summary={
                    "sheet": sheet,
                    "row_count": row_count,
                    "col_count": col_count,
                    "headers": dict(headers),
                    "formula_cells": sorted(formulas.keys()),
                    "cyclic_cells": sorted(cyclic_cells),
                },
                invariants=(
                    {
                        "name": "formula_dag_acyclic",
                        "holds": len(cyclic_cells) == 0,
                        "cyclic_cells": sorted(cyclic_cells),
                    },
                ),
                predictive_model={
                    "model_type": "formula_dependency_equations",
                    "formulas": {a1: info["formula"] for a1, info in sorted(formulas.items())},
                    "dependencies": {a1: list(info["dependencies"]) for a1, info in sorted(formulas.items())},
                },
                confidence=0.70 if not cyclic_cells else 0.30,
                revision=revision,
            )
        )
        return bundle

    def refine_region(
        self,
        target_node: StructuralNode,
        region_payload: Mapping[str, Any],
        *,
        source_revision: str,
        revision: int,
        known_values: Mapping[str, Fraction] | None = None,
    ) -> AdapterBundle:
        """Ingest ONLY the acquired cell subset, recalculate exact formulas, emit residuals."""
        sheet = str(region_payload["sheet"])
        subset: Mapping[str, Mapping[str, Any]] = region_payload["cells"]
        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=target_node.source_uri,
            source_revision=source_revision,
        )

        # Gather exact numeric values (combining previously known values + newly acquired cells)
        exact_values: dict[str, Fraction] = dict(known_values or {})
        formulas: dict[str, Mapping[str, Any]] = {}
        for a1, info in sorted(subset.items()):
            if info.get("formula") is not None:
                formulas[a1] = info
            else:
                frac = _to_fraction_or_none(info.get("value"))
                if frac is not None:
                    exact_values[a1] = frac

        dep_map = {a1: extract_formula_dependencies(str(info["formula"])) for a1, info in formulas.items()}
        eval_order, cyclic_cells = self._detect_cycles_and_toposort(dep_map)

        recalculated: dict[str, Fraction] = {}
        eval_errors: dict[str, str] = {}
        for a1 in eval_order:
            if a1 in cyclic_cells:
                eval_errors[a1] = "circular_reference"
                continue
            try:
                val = evaluate_formula_exact(str(formulas[a1]["formula"]), exact_values)
                recalculated[a1] = val
                exact_values[a1] = val
            except FormulaSyntaxError as exc:
                eval_errors[a1] = str(exc)

        # Build durable nodes, row/col & adjacent geometry edges, and exact residuals
        by_rc: dict[tuple[int, int], str] = {}
        row_nodes: set[int] = set()
        col_nodes: set[int] = set()

        for a1, info in sorted(subset.items()):
            r = int(info["row"])
            c = int(info["col"])
            nid = f"sheet:{target_node.source_uri}:{sheet}:{a1}"
            by_rc[(r, c)] = nid
            row_nid = f"sheet:{target_node.source_uri}:{sheet}:row:{r}"
            col_nid = f"sheet:{target_node.source_uri}:{sheet}:col:{c}"
            if r not in row_nodes:
                row_nodes.add(r)
                bundle.nodes.append(
                    StructuralNode(
                        node_id=row_nid,
                        modality=self.modality,
                        kind="spreadsheet_row",
                        source_uri=target_node.source_uri,
                        source_revision=source_revision,
                        native_address={"sheet": sheet, "row": r},
                        summary_features={"row": float(r)},
                    )
                )
            if c not in col_nodes:
                col_nodes.add(c)
                bundle.nodes.append(
                    StructuralNode(
                        node_id=col_nid,
                        modality=self.modality,
                        kind="spreadsheet_col",
                        source_uri=target_node.source_uri,
                        source_revision=source_revision,
                        native_address={"sheet": sheet, "col": c, "col_letter": index_to_col_letters(c)},
                        summary_features={"col": float(c)},
                    )
                )

            is_formula = info.get("formula") is not None
            exact_val = recalculated.get(a1) if is_formula else exact_values.get(a1)
            claimed_frac = _to_fraction_or_none(info.get("claimed"))
            features: dict[str, float] = {
                "row": float(r),
                "col": float(c),
                "is_formula": 1.0 if is_formula else 0.0,
            }
            if exact_val is not None:
                features["numeric_value"] = float(exact_val)
            if claimed_frac is not None:
                features["claimed_value"] = float(claimed_frac)

            meta: dict[str, Any] = {
                "a1": a1,
                "formula": info.get("formula"),
                "exact_rational": str(exact_val) if exact_val is not None else None,
                "claimed": info.get("claimed"),
            }
            if a1 in eval_errors:
                meta["evaluation_error"] = eval_errors[a1]

            cell_addr: dict[str, Any] = {"sheet": sheet, "row": r, "col": c, "a1": a1}
            if is_formula:
                cell_addr["cell_addresses"] = sorted({a1, *dep_map.get(a1, ())})
            bundle.nodes.append(
                StructuralNode(
                    node_id=nid,
                    modality=self.modality,
                    kind="spreadsheet_formula_cell" if is_formula else "spreadsheet_cell",
                    source_uri=target_node.source_uri,
                    source_revision=source_revision,
                    native_address=cell_addr,
                    summary_features=features,
                    metadata=meta,
                )
            )
            bundle.relationships.append(
                StructuralRelationship(nid, "in_row", row_nid, self.modality, {"row": r})
            )
            bundle.relationships.append(
                StructuralRelationship(nid, "in_col", col_nid, self.modality, {"col": c})
            )
            if is_formula:
                for dep_a1 in dep_map.get(a1, ()):
                    dep_nid = f"sheet:{target_node.source_uri}:{sheet}:{dep_a1}"
                    bundle.relationships.append(
                        StructuralRelationship(nid, "depends_on", dep_nid, self.modality, {"formula": info["formula"]})
                    )
                    bundle.relationships.append(
                        StructuralRelationship(dep_nid, "depended_by", nid, self.modality, {"formula": info["formula"]})
                    )

            # Check claimed vs exact recalculated residual
            if is_formula and a1 in cyclic_cells:
                bundle.uncertainties.append(
                    UncertaintyRecord(
                        node_id=nid,
                        modality=self.modality,
                        epistemic_uncertainty=0.95,
                        variance=1.0,
                        entropy=1.0,
                        status="conflict",
                        reason="circular_formula_reference",
                        revision=revision,
                        acquisition_cost=1.0,
                    )
                )
            elif is_formula and exact_val is not None and claimed_frac is not None:
                exact_diff = abs(exact_val - claimed_frac)
                mag = float(exact_diff)
                norm = mag / max(1.0, abs(float(exact_val)), abs(float(claimed_frac)))
                discrepant = exact_diff != 0
                bundle.residuals.append(
                    PredictiveResidualRecord(
                        residual_id=f"res:sheet:{nid}:r{revision}",
                        node_id=nid,
                        modality=self.modality,
                        revision=revision,
                        metric_name="exact_recalculation",
                        predicted=float(claimed_frac),
                        observed=float(exact_val),
                        residual_magnitude=mag,
                        normalized_residual=norm,
                        exceeded_threshold=discrepant,
                        metadata={
                            "claimed_exact": str(claimed_frac),
                            "recalculated_exact": str(exact_val),
                            "exact_difference": str(exact_diff),
                            "formula": info["formula"],
                        },
                    )
                )
                bundle.uncertainties.append(
                    UncertaintyRecord(
                        node_id=nid,
                        modality=self.modality,
                        epistemic_uncertainty=0.80 if discrepant else 0.02,
                        variance=mag * mag if discrepant else 0.0,
                        entropy=0.5 if discrepant else 0.0,
                        status="conflict" if discrepant else "refined",
                        reason="claimed_value_disagrees_with_exact_formula" if discrepant else "exact_formula_verified",
                        revision=revision,
                        acquisition_cost=1.0,
                    )
                )
            else:
                bundle.uncertainties.append(
                    UncertaintyRecord(
                        node_id=nid,
                        modality=self.modality,
                        epistemic_uncertainty=0.02 if a1 not in eval_errors else 0.70,
                        variance=0.0,
                        entropy=0.0,
                        status="refined" if a1 not in eval_errors else "coarse",
                        reason=eval_errors.get(a1, "cell_acquired_and_verified"),
                        revision=revision,
                        acquisition_cost=1.0,
                    )
                )

        # Adjacent row/column edges between acquired cells
        for (r, c), nid in sorted(by_rc.items()):
            if (r + 1, c) in by_rc:
                bundle.relationships.append(
                    StructuralRelationship(nid, "adjacent_row", by_rc[(r + 1, c)], self.modality, {"delta_row": 1})
                )
            if (r, c + 1) in by_rc:
                bundle.relationships.append(
                    StructuralRelationship(nid, "adjacent_col", by_rc[(r, c + 1)], self.modality, {"delta_col": 1})
                )

        # Mark target block/cell refined if it wasn't itself flagged as conflict
        if target_node.kind == "spreadsheet_row_block":
            bundle.uncertainties.append(
                UncertaintyRecord(
                    node_id=target_node.node_id,
                    modality=self.modality,
                    epistemic_uncertainty=0.03,
                    variance=0.0,
                    entropy=0.0,
                    status="refined",
                    reason="row_block_cells_acquired",
                    revision=revision,
                    acquisition_cost=1.0,
                )
            )

        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, target_node.node_id, revision, "region"),
                node_id=target_node.node_id,
                modality=self.modality,
                source_uri=target_node.source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(dict(region_payload)),
                native_address=dict(target_node.native_address),
                revision_recorded=revision,
                payload=dict(region_payload),
                is_coarse=False,
                metadata={"cell_count": len(subset)},
            )
        )

        # Distill durable exact recalculation abstraction
        exact_summary = {a1: str(v) for a1, v in sorted(exact_values.items())}
        discrepancy_cells = [r.node_id for r in bundle.residuals if r.exceeded_threshold]
        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:spreadsheet:{target_node.node_id}",
                modality=self.modality,
                kind="spreadsheet_recalculation_invariant",
                source_uri=target_node.source_uri,
                node_ids=tuple(n.node_id for n in bundle.nodes),
                schema_summary={
                    "sheet": sheet,
                    "verified_cells": sorted(subset.keys()),
                    "formula_count": len(formulas),
                    "discrepancy_cells": discrepancy_cells,
                },
                invariants=(
                    {
                        "name": "exact_rational_recalculation",
                        "all_claimed_match": len(discrepancy_cells) == 0,
                        "acyclic": len(cyclic_cells) == 0,
                    },
                ),
                predictive_model={
                    "model_type": "exact_rational_cell_values",
                    "exact_values": exact_summary,
                    "formulas": {a1: str(info["formula"]) for a1, info in sorted(formulas.items())},
                },
                confidence=0.98 if not discrepancy_cells and not cyclic_cells else 0.75,
                revision=revision,
            )
        )
        return bundle

    def observe(
        self,
        source_uri: str,
        data: Any,
        *,
        source_revision: str = "rev:1",
        revision: int = 1,
    ) -> AdapterBundle:
        """Full geometry-preserving observation + exact recalculation of a spreadsheet."""
        norm = self.normalize_sheet_input(data)
        skeleton = self.extract_coarse_skeleton(data)
        coarse = self.coarse_observe(
            source_uri,
            skeleton,
            source_revision=source_revision,
            revision=revision,
        )
        root = coarse.nodes[0]
        full_region = self.refine_region(
            root,
            {"sheet": norm["sheet"], "cells": norm["cells"]},
            source_revision=source_revision,
            revision=revision,
        )
        coarse.nodes.extend(full_region.nodes)
        coarse.relationships.extend(full_region.relationships)
        coarse.observations.extend(full_region.observations)
        coarse.uncertainties.extend(full_region.uncertainties)
        coarse.residuals.extend(full_region.residuals)
        coarse.abstractions.extend(full_region.abstractions)
        return coarse
