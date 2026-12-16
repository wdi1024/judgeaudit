import csv
import json

import numpy as np
import pytest

from judgeaudit.cli import main, read_rows
from judgeaudit.diagnose import position_bias, position_bias_from_judgments


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _pairs(n=200, seed=0):
    """A judge that picks the first slot 30% of the time regardless of quality."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        better_a = rng.random() < 0.5
        truth = "A" if better_a else "B"

        def verdict(first_is_a):
            if rng.random() < 0.3:
                return "A"  # first slot
            winner_first = better_a == first_is_a
            return "A" if winner_first else "B"

        rows.append({"id": i, "ab": verdict(True), "ba": verdict(False), "human": truth})
    return rows


def test_from_judgments_matches_live_queries():
    table = {("p", "x", "y"): 0.9, ("p", "y", "x"): 0.6}
    judge = lambda p, a, b: table[(p, a, b)]  # noqa: E731
    live = position_bias(judge, ["p"] * 3, ["x"] * 3, ["y"] * 3, n_boot=200)
    stored = position_bias_from_judgments([0.9] * 3, [0.6] * 3, n_boot=200)
    assert live.to_dicts() == stored.to_dicts()


def test_position_csv_detects_first_slot_bias(tmp_path, capsys):
    f = tmp_path / "pairs.csv"
    _write_csv(f, _pairs())
    assert main(["position", str(f), "--ab", "ab", "--ba", "ba", "--human", "human", "--n-boot", "300"]) == 0
    out = capsys.readouterr().out
    assert "first-slot shift" in out and "Alignment with humans" in out
    assert main(["position", str(f), "--ab", "ab", "--ba", "ba", "--json", "--n-boot", "300"]) == 0
    data = json.loads(capsys.readouterr().out)
    shift = next(e for e in data["effects"] if e["check"] == "first-slot shift")
    assert shift["detected"] and shift["estimate"] > 0.05
    assert "alignment" not in data


def test_position_jsonl_numeric_and_missing_rows(tmp_path, capsys):
    f = tmp_path / "pairs.jsonl"
    lines = [{"ab": 0.8, "ba": 0.3}, {"ab": 0.4, "ba": 0.7}, {"ab": None, "ba": 0.5}, {"ab": 0.5, "ba": 0.5}]
    f.write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    out_file = tmp_path / "report.json"
    assert main(["position", str(f), "--ab", "ab", "--ba", "ba", "--json", "--out", str(out_file)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n"] == 3 and data["rows_dropped"] == 1
    assert json.loads(out_file.read_text()) == data


def test_residualize_with_feature_columns(tmp_path, capsys):
    rng = np.random.default_rng(0)
    n = 1500
    c = rng.normal(size=n)
    a = rng.normal(size=n)
    y = (c + 0.5 * rng.normal(size=n) > 0).astype(int)
    s = c + 1.2 * a + 0.3 * rng.normal(size=n)
    rows = [{"score": f"{s[i]:.5f}", "label": int(y[i]), "len": f"{a[i]:.5f}", "q": i // 3} for i in range(n)]
    f = tmp_path / "scores.csv"
    _write_csv(f, rows)
    args = ["residualize", str(f), "--score", "score", "--label", "label", "--features", "len",
            "--group", "q", "--n-boot", "200"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Residualization audit" in out and "raw score remains the reported score" in out
    assert main(args + ["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n"] == n and data["outcome"]
    assert data["full_change"] is None or set(data["full_change"]) == {"estimate", "ci_low", "ci_high"}


def test_residualize_with_text_columns(tmp_path, capsys):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(300):
        q = "what is item number %d" % i
        good = rng.random() < 0.5
        ans = ("item %d is a thing" % i) if good else "unrelated words " * int(rng.integers(1, 6))
        rows.append({"question": q, "answer": ans, "label": int(good),
                     "score": float(good) + 0.1 * len(ans.split()) + rng.normal(scale=0.5)})
    f = tmp_path / "qa.json"
    f.write_text(json.dumps(rows))
    assert main(["residualize", str(f), "--score", "score", "--label", "label",
                 "--question", "question", "--answer", "answer", "--json", "--n-boot", "200"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n"] == 300


def test_input_errors_are_readable(tmp_path, capsys):
    f = tmp_path / "pairs.csv"
    _write_csv(f, [{"ab": "A", "ba": "maybe"}, {"ab": "B", "ba": "A"}])
    assert main(["position", str(f), "--ab", "ab", "--ba", "nope"]) == 2
    assert "No column 'nope'" in capsys.readouterr().err
    assert main(["position", str(f), "--ab", "ab", "--ba", "ba"]) == 2
    assert "cannot read 'maybe'" in capsys.readouterr().err
    assert main(["position", str(tmp_path / "missing.csv"), "--ab", "a", "--ba", "b"]) == 2
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    with pytest.raises(ValueError):
        read_rows(str(bad))


def test_numeric_group_ids_from_csv_match_python(tmp_path, capsys):
    from judgeaudit.residualize import residualization_audit

    rng = np.random.default_rng(3)
    n = 600
    c, a = rng.normal(size=n), rng.normal(size=n)
    y = (c + 0.5 * rng.normal(size=n) > 0).astype(int)
    s = c + 1.2 * a + 0.3 * rng.normal(size=n)
    g = np.arange(n) // 2  # ids past 9, so text order differs from numeric order
    f = tmp_path / "s.csv"
    _write_csv(f, [{"s": repr(float(s[i])), "y": int(y[i]), "a": repr(float(a[i])), "g": int(g[i])} for i in range(n)])
    assert main(["residualize", str(f), "--score", "s", "--label", "y", "--features", "a",
                 "--group", "g", "--json", "--n-boot", "200"]) == 0
    data = json.loads(capsys.readouterr().out)
    ref = residualization_audit(s, a[:, None], y.astype(float), groups=g, n_boot=200)
    assert data["outcome"] == ref.outcome
    assert data["slice_size"] == ref.slice_size
    assert data["surface_predictor_auc"] == pytest.approx(ref.A_surface)
