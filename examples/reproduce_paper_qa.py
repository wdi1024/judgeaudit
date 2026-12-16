"""Check judgeaudit's residualization audit against the paper's own QA numbers.

Rebuilds the QA settings of arXiv:2609.24194 exactly as the authors' public
code does (github.com/wdi1024/residualization-audit, commit 34d2982,
grouped_rerun/grouped_full.py and grouped_rerun/llm_judge_probe.py), runs
judgeaudit.residualization_audit on the cached scores shipped in that
repository, and prints the repository's numbers next to ours.

    git clone https://github.com/wdi1024/residualization-audit
    python examples/reproduce_paper_qa.py path/to/residualization-audit [setting ...]

Settings: asnq, triviaqa (rows cached in the repo, nothing to download);
wikiqa, wikiqa_haiku, squad, duorc (question/answer text comes from Hugging
Face datasets through the `datasets` library). A setting whose data cannot be
loaded is skipped with the reason. Needs scikit-learn for the TF-IDF features.
No model is called: every score is read from the repository's cache.
"""
import json
import os
import pickle
import re
import sys

import numpy as np
from numpy.lib import format as npf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from judgeaudit.residualize import qa_surface_features, residualization_audit  # noqa: E402

ALL = ["wikiqa", "asnq", "triviaqa", "squad", "duorc", "wikiqa_haiku"]


# ---- row construction, as in the authors' grouped_full.py -------------------

def _groups(q):
    uniq = {qq: i for i, qq in enumerate(dict.fromkeys(q))}
    return np.array([uniq[qq] for qq in q])


def _sent_split(text):
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if len(p.strip()) >= 3]


def _wikiqa_rows():
    from datasets import load_dataset
    d = load_dataset("microsoft/wiki_qa", split="train")
    rows = [(r["question"], r["answer"], r["label"]) for r in d][:8000]
    q = [r[0] for r in rows]
    return q, [r[1] for r in rows], np.array([r[2] for r in rows], float), _groups(q)


def _safe_object_npy(path):
    """Read an object .npy without allowing arbitrary pickle code to run."""
    allowed = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"),
               ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}

    class Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allowed:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

    with open(path, "rb") as f:
        version = npf.read_magic(f)
        read = npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0
        _, _, dtype = read(f)
        if not dtype.hasobject:
            raise ValueError("expected an object array")
        return Restricted(f).load()


def load(name, repo):
    cache = os.path.join(repo, "cache")
    score = lambda f: np.load(os.path.join(cache, f), allow_pickle=False)  # noqa: E731
    if name == "wikiqa":
        return (*_wikiqa_rows(), score("wikiqa_ce_s_8000.npy"))
    if name == "wikiqa_haiku":
        return (*_wikiqa_rows(), score("wikiqa_haiku_s_8000.npy"))
    if name == "asnq":
        rows = json.load(open(os.path.join(cache, "asnq_rows_8000.json")))
        q = [r[0] for r in rows]
        return q, [r[1] for r in rows], np.array([r[2] for r in rows], float), _groups(q), score("asnq_ce_s_8000.npy")
    if name == "triviaqa":
        rows = _safe_object_npy(os.path.join(cache, "triviaqa_rows.npy"))
        q = [str(r[0]) for r in rows]
        return q, [str(r[1]) for r in rows], np.array([int(r[2]) for r in rows], float), _groups(q), score("triviaqa_ce_s.npy")
    if name in ("squad", "duorc"):
        from datasets import load_dataset
        if name == "squad":  # the canonical "squad" dataset now lives at rajpurkar/squad
            d, ctx = load_dataset("rajpurkar/squad", split="validation"), "context"
        else:
            d, ctx = load_dataset("ibm/duorc", "SelfRC", split="validation"), "plot"
        rows, qid, seen = [], [], 0
        for r in d:
            sents = _sent_split(r[ctx])
            if not (3 <= len(sents) <= 25):
                continue
            if name == "squad":
                ans = r["answers"]["text"][0]
            else:
                if r["no_answer"] or not r["answers"]:
                    continue
                ans = r["answers"][0]
                if len(ans.split()) > 12 or not ans.strip():
                    continue
            pos = [i for i, s in enumerate(sents) if ans in s]
            if len(pos) != 1:
                continue
            for i, s in enumerate(sents):
                rows.append((r["question"], s, 1 if i == pos[0] else 0))
                qid.append(seen)
            seen += 1
            if len(rows) >= 8000:
                break
        rows = rows[:8000]
        return ([r[0] for r in rows], [r[1] for r in rows], np.array([r[2] for r in rows], float),
                np.array(qid[:8000]), score(f"{name}_ce_s_8000.npy"))
    raise ValueError(name)


def reference(name, repo):
    g = os.path.join(repo, "grouped_rerun")
    if name == "wikiqa_haiku":
        p = json.load(open(os.path.join(g, "llm_judge_probe.json")))
        return {"C1": p["C1"], "R2": p["R2"], "delta_adv": p["delta_adv"], "n_adv": p["n_adv"]}
    return json.load(open(os.path.join(g, "grouped_full_results.json")))[name]


def compare(name, repo):
    q, a, y, groups, s = load(name, repo)
    dense, phi = qa_surface_features(q, a, tfidf=True)
    r = residualization_audit(s, phi, y, groups=groups, phi_surface=dense)
    ref = reference(name, repo)
    pairs = [("A(a_hat) surface predictor", ref["C1"], r.A_surface),
             ("R^2(phi -> s)", ref["R2"], r.r2_phi_to_s),
             ("A(s) - A_slice(s)", ref["delta_adv"], r.delta_slice),
             ("slice size", ref["n_adv"], r.slice_size)]
    if "adv" in ref:
        pairs += [("slice AUC raw", ref["adv"][0], r.slice_alignment_raw),
                  ("slice AUC adjusted", ref["adv"][1], r.slice_alignment_adj),
                  ("slice gain CI low", ref["adv_gain_ci"][0], r.slice_gain and r.slice_gain.low),
                  ("slice gain CI high", ref["adv_gain_ci"][1], r.slice_gain and r.slice_gain.high),
                  ("full AUC raw", ref["full"][0], r.full_alignment_raw),
                  ("full AUC adjusted", ref["full"][1], r.full_alignment_adj),
                  ("abs corr(s_adj, c_hat)", ref["cert"]["rep"], r.decorrelation and r.decorrelation.estimate)]
    print(f"\n## {name}  (n={len(y)}, outcome: {r.outcome})\n")
    print("| quantity | authors' repo | judgeaudit | difference |\n|---|---|---|---|")
    worst = 0.0
    for label, theirs, ours in pairs:
        if ours is None:
            print(f"| {label} | {theirs} | n/a | |")
            continue
        diff = float(ours) - float(theirs)
        if label != "slice size":
            worst = max(worst, abs(diff))
        shown = f"{ours}" if label == "slice size" else f"{float(ours):.4f}"
        print(f"| {label} | {theirs} | {shown} | {diff:+.4f} |")
    print(f"\nlargest difference (excluding slice size): {worst:.4f}")
    return r


def main(repo, names):
    for name in names:
        try:
            compare(name, repo)
        except Exception as e:  # report and go on to the next setting
            print(f"\n## {name}\n\nskipped: could not load its data ({type(e).__name__}: {str(e)[:200]})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ALL)
