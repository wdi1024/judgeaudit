# judgeaudit

Measure how much an LLM judge is moved by things it should ignore (answer
order and length), and what removing those effects does to agreement with
human labels.

The raw judge score stays the reported score. Adjusted scores are an audit
diagnostic, always shown next to their change in agreement with humans
([Weon & Kang, arXiv:2609.24194](https://arxiv.org/abs/2609.24194)).

## Install

```bash
pip install git+https://github.com/wdi1024/judgeaudit
```

## Quick start

```python
from judgeaudit import audit_pairwise, audit_pointwise

# judge(prompt, answer_a, answer_b) -> "A" | "B" | "tie" | P(A wins)
report = audit_pairwise(my_judge, prompts, answers_a, answers_b, human_prefs)
print(report.summary())

# judge(prompt, answer) -> score
report = audit_pointwise(my_judge, prompts, answers, human_scores)
print(report.headline())
# Adjustment (diagnostic): score per log-length +1.486 -> -0.009; alignment with humans
# 0.846 -> 0.910, change +0.064 [+0.036, +0.098] (alignment gain). Report the raw score.
```

`human_prefs` is 1 when humans prefer A, 0 for B and 0.5 for a tie.
The judge is any Python function, so any API or local model works.
`examples/demo_fake_judge.py` runs without an API key, and
`examples/wrap_api_client.py` shows how to wrap an API client.

## Command line

Already have judge outputs in a file? No code needed (`.csv`, `.tsv`,
`.jsonl` or `.json`; add `--json` for machine-readable output).

```bash
# Each row: one pair judged with A first and with B first (A / B / tie or P(first wins))
judgeaudit position pairs.csv --ab verdict_ab --ba verdict_ba --human human

# Pointwise scores, a 0/1 human label, and surface features
judgeaudit residualize scores.csv --score score --label label \
    --question question --answer answer --group question_id   # or --features len,overlap
```

## What a report shows

- **Format effects**, measured by controlled perturbation: swapping answer
  order, and padding an answer with content-free text. Each comes with a 95%
  bootstrap CI.
- **What removing them costs**: on held-out items, agreement with humans for
  raw vs adjusted scores and the paired-bootstrap change, labelled
  `alignment cost`, `no detectable alignment change` or `alignment gain`.

## Residualization audit

`residualization_audit(s, phi, y, groups=...)` runs the paper's audit
(Algorithm 1) on stored scores, such as reward-model or judge scores. It
reports the slice gain only next to the full-population change, and refuses
when the eligibility screen fails. It is ported from the
[paper's code](https://github.com/wdi1024/residualization-audit) and
reproduces all six of the paper's QA settings to within 0.003
(`examples/reproduce_paper_qa.py`).

## Limitations

- Only order and length are probed.
- Padding is only approximately content-preserving; use human-checked
  rewrites (`from_pairs`) for published claims.
- With fewer than about 100 held-out items the CIs are wide.
- A small format effect does not show that the judge measures the right
  thing.

## License and citation

MIT. `residualize.py` is ported from MIT-licensed code; see
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

```bibtex
@misc{weon2026residualization,
  title         = {When Residualization Helps an Audit: Format Effects, Slice Gains, and Their Limits},
  author        = {Weon, Daein and Kang, Dong Ho},
  year          = {2026},
  eprint        = {2609.24194},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2609.24194}
}
```
