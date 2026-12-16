"""Command line: run the audits on judge scores you already saved.

    judgeaudit position FILE --ab COL --ba COL [--human COL]
    judgeaudit residualize FILE --score COL --label COL
                           (--features COL,COL,... | --question COL --answer COL [--tfidf])
                           [--group COL]

FILE is a .csv, .tsv, .jsonl or .json (a list of objects). Every command
prints a Markdown report, or JSON with ``--json``. The raw judge score stays
the reported score; any adjusted score shown is an audit diagnostic.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .diagnose import position_bias_from_judgments
from .judges import to_preference
from .stats import Interval
from .validate import alignment_change


class InputError(ValueError):
    """A problem with the input file or the column names."""


# --------------------------------------------------------------------------
# Reading files
# --------------------------------------------------------------------------

def read_rows(path: str) -> List[Dict[str, object]]:
    """Read a .csv, .tsv, .jsonl or .json file into a list of dicts."""
    p = Path(path)
    if not p.exists():
        raise InputError(f"File not found: {path}")
    suffix = p.suffix.lower()
    if suffix in (".csv", ".tsv"):
        with p.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))
    elif suffix == ".jsonl":
        rows = []
        with p.open(encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise InputError(f"{path}, line {i}: not valid JSON ({e.msg}).") from None
    elif suffix == ".json":
        with p.open(encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise InputError(f"{path}: expected a JSON list of objects.")
    else:
        raise InputError(f"{path}: use a .csv, .tsv, .jsonl or .json file.")
    if not rows:
        raise InputError(f"{path} has no rows.")
    if not all(isinstance(r, dict) for r in rows):
        raise InputError(f"{path}: every row must be an object with named columns.")
    return rows


def _missing(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip() == "") or (isinstance(v, float) and math.isnan(v))


def column(rows, name: str) -> list:
    if name not in rows[0]:
        cols = ", ".join(map(str, rows[0].keys()))
        raise InputError(f"No column {name!r}. Columns are: {cols}")
    return [r.get(name) for r in rows]


def _drop_missing(rows, names: Sequence[str]):
    keep = [r for r in rows if not any(_missing(r.get(c)) for c in names)]
    return keep, len(rows) - len(keep)


def _floats(values, name: str) -> np.ndarray:
    try:
        return np.array([float(v) for v in values])
    except (TypeError, ValueError):
        bad = next(v for v in values if not _is_number(v))
        raise InputError(f"Column {name!r} must be numeric; found {bad!r}.") from None


def _is_number(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _prefs(values, name: str) -> np.ndarray:
    out = []
    for v in values:
        if isinstance(v, str) and _is_number(v):
            v = float(v)
        try:
            out.append(to_preference(v))
        except ValueError:
            raise InputError(f"Column {name!r}: cannot read {v!r}; use A, B, tie or a number in [0, 1].") from None
    return np.array(out)


def _binary(values, name: str) -> np.ndarray:
    words = {"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0}
    out = []
    for v in values:
        if isinstance(v, str) and v.strip().lower() in words:
            out.append(words[v.strip().lower()])
        elif _is_number(v) and float(v) in (0.0, 1.0):
            out.append(float(v))
        else:
            raise InputError(f"Column {name!r} must be binary (0/1 or true/false); found {v!r}.")
    return np.array(out)


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------

def _iv(iv: Optional[Interval]):
    if iv is None:
        return None
    return {"estimate": iv.estimate, "ci_low": iv.low, "ci_high": iv.high}


def _num(x):
    if x is None:
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    return x


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def run_position(args) -> str:
    rows = read_rows(args.file)
    needed = [args.ab, args.ba] + ([args.human] if args.human else [])
    for c in needed:
        column(rows, c)
    rows, dropped = _drop_missing(rows, needed)
    if len(rows) < 2:
        raise InputError("Need at least 2 rows with every column filled in.")
    p_ab = _prefs(column(rows, args.ab), args.ab)
    p_ba = _prefs(column(rows, args.ba), args.ba)
    report = position_bias_from_judgments(p_ab, p_ba, n_boot=args.n_boot, seed=args.seed)

    align = None
    if args.human:
        human = _prefs(column(rows, args.human), args.human)
        averaged = (p_ab + (1.0 - p_ba)) / 2.0
        align = alignment_change(p_ab, averaged, human, metric="expected_agreement",
                                 n_boot=args.n_boot, seed=args.seed)

    if args.json:
        out = {"command": "position", "n": len(rows), "rows_dropped": dropped,
               "effects": report.to_dicts()}
        if align is not None:
            out["alignment"] = {
                "metric": align.metric, "raw": _iv(align.raw), "adjusted": _iv(align.adjusted),
                "change": _iv(align.change), "verdict": align.verdict,
                "raw_is": "verdict with A shown first (reported score)",
                "adjusted_is": "average over both orders (audit diagnostic)",
            }
        return json.dumps(out, indent=2)

    lines = [f"# Position check: {Path(args.file).name}", "",
             f"{len(rows)} pairs judged in both orders"
             + (f" ({dropped} rows skipped for missing values)" if dropped else "") + ".", "",
             report.table()]
    if align is not None:
        lines += ["", "## Alignment with humans",
                  "Raw is the verdict with A shown first; adjusted averages both orders.", "",
                  align.table(), "", align.message()]
    else:
        lines += ["", "Add --human COL to see what averaging both orders does to agreement with human labels."]
    return "\n".join(lines)


def run_residualize(args) -> str:
    from .residualize import qa_surface_features, residualization_audit

    rows = read_rows(args.file)
    if args.features:
        feats = [c.strip() for c in args.features.split(",") if c.strip()]
        text_cols: List[str] = []
    else:
        if not (args.question and args.answer):
            raise InputError("Give --features COL,COL,... or both --question and --answer.")
        feats, text_cols = [], [args.question, args.answer]
    needed = [args.score, args.label] + feats + text_cols + ([args.group] if args.group else [])
    for c in needed:
        column(rows, c)
    rows, dropped = _drop_missing(rows, needed)
    if len(rows) < 20:
        raise InputError(f"Need at least 20 complete rows; found {len(rows)}.")

    s = _floats(column(rows, args.score), args.score)
    y = _binary(column(rows, args.label), args.label)
    groups = None
    if args.group:
        g = column(rows, args.group)
        # Numeric ids from a CSV arrive as text; read them as numbers so folds
        # match what the same ids give in Python ("10" would sort before "2").
        groups = np.array([float(v) for v in g]) if all(_is_number(v) for v in g) else np.array([str(v) for v in g])
    if feats:
        phi = np.column_stack([_floats(column(rows, c), c) for c in feats])
        kw = {}
        feature_note = ", ".join(feats)
    else:
        try:
            dense, phi = qa_surface_features([str(v) for v in column(rows, args.question)],
                                             [str(v) for v in column(rows, args.answer)],
                                             tfidf=args.tfidf)
        except ImportError:
            raise InputError("--tfidf needs scikit-learn: pip install 'judgeaudit[text]'") from None
        kw = {"phi_surface": dense}
        feature_note = "question/answer overlap and lengths" + (" + answer TF-IDF" if args.tfidf else "")

    res = residualization_audit(s, phi, y, groups=groups, n_boot=args.n_boot, seed=args.seed, **kw)

    if args.json:
        out = {
            "command": "residualize", "n": res.n, "rows_dropped": dropped,
            "outcome": res.outcome, "surface_predictor_auc": _num(res.A_surface),
            "slice_size": _num(res.slice_size), "r2_phi_to_s": _num(res.r2_phi_to_s),
            "delta_slice": _num(res.delta_slice),
            "decorrelation": _iv(res.decorrelation), "decorrelation_met": res.decorrelation_met,
            "slice_alignment_raw": _num(res.slice_alignment_raw),
            "slice_alignment_adjusted": _num(res.slice_alignment_adj),
            "slice_gain": _iv(res.slice_gain),
            "full_alignment_raw": _num(res.full_alignment_raw),
            "full_alignment_adjusted": _num(res.full_alignment_adj),
            "full_change": _iv(res.full_change), "gates": res.gates,
            "message": res.message(),
        }
        return json.dumps(out, indent=2)

    lines = [f"# Residualization audit: {Path(args.file).name}", "",
             f"{res.n} rows" + (f" ({dropped} skipped for missing values)" if dropped else "")
             + f"; surface features: {feature_note}"
             + (f"; folds grouped by {args.group}" if args.group else "") + ".", "",
             res.table(), "", res.message()]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    ap = argparse.ArgumentParser(
        prog="judgeaudit",
        description="Audit saved LLM-judge scores. The raw score stays the reported score; "
                    "adjusted scores are shown only as an audit diagnostic.")
    ap.add_argument("--version", action="version", version=f"judgeaudit {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("file", help=".csv, .tsv, .jsonl or .json file")
    common.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    common.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (default 1000)")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--out", help="also write the report to this file")

    p = sub.add_parser("position", parents=[common],
                       help="order effects from pairs judged in both orders",
                       description="Each row is one pair judged twice: once with A first, once with B first. "
                                   "Verdicts can be A, B, tie or a preference for the first slot in [0, 1].")
    p.add_argument("--ab", required=True, help="column: verdict with A shown first")
    p.add_argument("--ba", required=True, help="column: verdict with B shown first (first slot = B)")
    p.add_argument("--human", help="column: human preference for A (A, B, tie or 1/0/0.5)")
    p.set_defaults(run=run_position)

    r = sub.add_parser("residualize", parents=[common],
                       help="the paper's residualization audit on pointwise scores",
                       description="Pointwise judge scores, a binary human label, and surface features "
                                   "(either your own numeric columns or question/answer text).")
    r.add_argument("--score", required=True, help="column: judge score")
    r.add_argument("--label", required=True, help="column: binary human label (0/1)")
    r.add_argument("--features", help="numeric surface-feature columns, comma separated")
    r.add_argument("--question", help="column: question text (to build the paper's QA features)")
    r.add_argument("--answer", help="column: answer text (to build the paper's QA features)")
    r.add_argument("--tfidf", action="store_true", help="add an answer TF-IDF block (needs scikit-learn)")
    r.add_argument("--group", help="column: group id kept within one fold (e.g. question id)")
    r.set_defaults(run=run_residualize)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        text = args.run(args)
    except ValueError as e:
        print(f"judgeaudit: {e}", file=sys.stderr)
        return 2
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
