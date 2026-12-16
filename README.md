# judgeaudit

Measure how much an LLM judge is moved by things it should ignore (answer
order, answer length), and report what removing those effects would do to
agreement with human labels.

**The raw judge score stays the reported score.** Adjusted scores are an audit
diagnostic. They are always shown next to their alignment change against
human labels, and never offered as a replacement, even when alignment goes
up. This framing follows Weon & Kang, *When Residualization Helps an Audit:
Format Effects, Slice Gains, and Their Limits* (arXiv:2609.24194): a surface
component can carry real quality signal, so removing it does not by itself
make a score more valid.

> **한국어 요약.** LLM 채점기의 순서·길이 효과를 *통제 실험*(답 순서 뒤집기, 내용은 그대로
> 두고 길이만 늘리기)으로 재고, 그 효과를 걷어 낸 점수가 사람 라벨과의 일치를 얼마나
> 바꾸는지(정렬 비용)를 보류 데이터에서 신뢰구간과 함께 나란히 보고합니다. 보고하는 점수는
> 언제나 원 점수이고, 조정 점수는 진단용입니다. 논문(arXiv:2609.24194)의 교차적합 잔차화
> 감사 절차도 저자 공개 코드(MIT)를 바탕으로 이식해 들어 있습니다. 채점기는 파이썬 함수
> 하나로 넘기므로 어떤 API·사내 모델과도 쓸 수 있고, 계산은 모두 사용자 컴퓨터에서 이뤄집니다.

## Principles

1. **Diagnosis by controlled experiment, not by another LLM.** Each check
   changes one thing the judge should ignore, re-queries the judge, and
   measures how far its output moves.
2. **Raw score first.** Adjusted outputs are diagnostics. Every report puts
   the format-effect reduction next to the alignment change with humans, so a
   reduction is never shown without its cost.
3. **Held-out evidence only.** Adjusters are fitted on a calibration split;
   effects and alignment are measured on items they were not fitted on.
4. **Your data stays on your machine.** The judge is a plain Python callable,
   so you bring your own provider, key or local model.

## What it is for

judgeaudit answers one question: **can the scores from this LLM judge be
trusted, and how much of them is format?** Typical uses:

1. **Choosing a judge.** Compare candidate judges (API models, open models,
   prompt variants) on how far order and length move them and how well they
   agree with human labels, with confidence intervals.
2. **Checking a leaderboard.** See whether a model ranks high partly because
   it writes long answers that the judge rewards.
3. **Answering reviewers.** Report position and length effects of the judge
   used in a paper, with CIs, when asked whether LLM-as-a-judge bias was
   controlled.
4. **Auditing reward models.** Run `residualization_audit` on stored reward
   scores to find the slices where the score follows surface form, before a
   policy learns to exploit them.
5. **Regression-testing an evaluation pipeline.** Re-run the audit whenever
   the judge model or prompt changes, and flag a rise in format effects.

**Who it is for.** Researchers and teams who run evaluations with an LLM
judge and have at least a small set of human labels. Without human labels
you still get the format effects, but not the alignment cost.

**What it does not do (yet).** It probes only position and length, and it
never certifies a judge as valid: a small format effect is not proof that
the judge measures the right thing.

> **한국어 요약: 어디에 쓰나.** "이 채점기 점수를 믿어도 되나, 그중 얼마가 형식 효과인가"를
> 확인하는 도구입니다. ① 채점기 고르기(API·오픈 모델·프롬프트 비교) ② 리더보드 점검(긴 답
> 덕에 순위가 오른 건 아닌지) ③ 논문 리뷰 대응(채점기 편향 통제 여부를 신뢰구간 표로)
> ④ 보상 모델 감사(형식에 끌려가는 구간 찾기) ⑤ 평가 파이프라인 회귀 테스트(채점기를 바꿀
> 때마다 편향 증가 확인). 사람 라벨이 조금이라도 있어야 정렬 비용까지 볼 수 있고, 현재는
> 순서·길이 두 가지만 잽니다.

## Install

```bash
pip install .            # numpy and scipy
pip install .[dev]       # adds pytest
pip install .[text]      # adds scikit-learn, for TF-IDF surface features
pip install .[repro]     # adds scikit-learn and datasets, for examples/reproduce_paper_qa.py
```

## Quick start

```python
from judgeaudit import CachedJudge, audit_pairwise, audit_pointwise

# Pairwise: judge(prompt, answer_a, answer_b) -> "A" | "B" | "tie" | float in [0, 1]
report = audit_pairwise(CachedJudge(my_pairwise_judge), prompts, answers_a, answers_b, human_prefs)
print(report.summary())

# Pointwise: judge(prompt, answer) -> float score
report = audit_pointwise(my_pointwise_judge, prompts, answers, human_scores)
print(report.headline())
# e.g. "Adjustment (diagnostic): score per log-length +1.486 -> -0.009; alignment with
#       humans 0.846 -> 0.910, change +0.064 [+0.036, +0.098] (alignment gain). Report the raw score."
```

`human_prefs`: 1 = humans prefer A, 0 = prefer B, 0.5 = tie.
`examples/wrap_api_client.py` shows how to wrap an API client as the judge
(no key in the file). `python examples/demo_fake_judge.py` runs everything
with deterministic fake judges, no key needed.

## What a report contains

1. **Format effects found** (calibration split), each with a 95% bootstrap CI:

   | function | what is changed | effects (unbiased judge = 0) |
   |---|---|---|
   | `position_bias` | swap A and B | first-slot shift, verdict flip rate, order gap |
   | `length_sensitivity_pointwise` | append content-free text | score change, standardized change, score per log-length |
   | `length_sensitivity_pairwise` | pad answer A only, both orders averaged | preference change, preference per log-length |

2. **The adjuster used for diagnosis** and its fitted parameters.
3. **What the adjustment removes, and what it costs** (held-out split):
   each format effect on raw vs adjusted outputs with the reduction in size,
   and agreement with humans for raw vs adjusted with the paired-bootstrap
   change. The verdict is `alignment cost` (CI below 0),
   `no detectable alignment change` (CI includes 0) or `alignment gain`
   (CI above 0). An alignment gain means the removed component was mostly
   noise *on this data*; it still does not make the adjusted score a
   replacement.

## Adjusters

| adjuster | for | what it removes |
|---|---|---|
| `PositionAverage` | pairwise | order: average over both orders (2× judge calls) |
| `PairwiseLengthAdjust` | pairwise | slope × (log len A − log len B), slope from the padding test |
| `LengthSlopeAdjust("perturbation")` | pointwise | slope × (log len − calibration mean), slope from the padding test |
| `LengthSlopeAdjust("regression")` | pointwise | the same with an observational slope; also removes real length–quality signal |
| `Chain(...)` | pairwise | adjusters in order |

Write your own by subclassing `PointwiseAdjuster` or `PairwiseAdjuster`
(`fit`, `transform`); the audits report it the same way.

## The paper's residualization audit

`residualization_audit(s, phi, y, groups=...)` implements the observational
audit procedure of arXiv:2609.24194 (its Algorithm 1):

1. surface predictor: out-of-fold logistic prediction of the construct label
   `y` from surface cues; stop with **no usable slice** if its AUC < 0.65;
2. slice: examples the thresholded surface predictor gets wrong
   (threshold = the (1 − mean y) quantile);
3. removed component: out-of-fold ridge prediction of the score from all
   surface features; **refused at the screen** if R² < 0.05 or
   A(s) − A_slice(s) < 0.03;
4. `s_adj = s − g_hat` (diagnostic only);
5. decorrelation `|corr(s_adj, c_hat)| ≤ 0.05`, reported as a separate
   met / not-met field with its interval;
6. slice gain `G = A_slice(s_adj) − A_slice(s)`, established only if its
   query-clustered bootstrap interval is above 0 (**slice gain measured**,
   else **no gain established**);
7. the full-population alignment change, always reported beside any slice gain.

Gate constants are the paper's heuristic defaults and are arguments; the
paper says new domains should re-measure them. `qa_surface_features` builds
the QA feature set (question–answer overlap, answer and question length, their
difference, and optionally a TF-IDF block over the answer).

**Source.** Ported from the authors' public code,
[github.com/wdi1024/residualization-audit](https://github.com/wdi1024/residualization-audit)
(MIT License, Copyright (c) 2026 Daein Weon and Dong Ho Kang), commit
`34d2982`, mainly `grouped_rerun/grouped_full.py`. Reimplemented on
numpy/scipy: L2 logistic surface predictor equivalent to scikit-learn's
default (C = 1, standardized features), ridge with α = 1 on the native feature
scale, question-grouped 5-fold cross-fitting with scikit-learn's `GroupKFold`
assignment, 1,000-resample clustered percentile bootstrap with seed 0.

**Check against the authors' numbers** (`examples/reproduce_paper_qa.py`,
full tables in `examples/reproduce_paper_qa_output.txt`). The script rebuilds
each QA setting the way the authors' code does (`grouped_full.py`,
`llm_judge_probe.py`), reads the cached scores in their repository, and runs
`residualization_audit`. No model is called, so the Claude Haiku judge probe
needs no API key. All six settings were checked:

| setting | outcome | R²(φ → s) repo / ours | slice AUC adjusted repo / ours | slice gain 95% CI repo / ours | full AUC raw → adjusted repo / ours | largest difference |
|---|---|---|---|---|---|---|
| WikiQA | slice gain | 0.314 / 0.314 | 0.802 / 0.803 | [0.153, 0.211] / [0.154, 0.212] | 0.864 → 0.811 / 0.864 → 0.811 | 0.001 |
| ASNQ | slice gain | 0.377 / 0.380 | 0.695 / 0.694 | [0.180, 0.219] / [0.178, 0.220] | 0.851 → 0.769 / 0.851 → 0.768 | 0.003 |
| TriviaQA | slice gain | 0.385 / 0.388 | 0.621 / 0.621 | [0.133, 0.165] / [0.134, 0.164] | 0.706 → 0.636 / 0.706 → 0.636 | 0.003 |
| SQuAD | slice gain | 0.491 / 0.491 | 0.882 / 0.882 | [0.155, 0.197] / [0.153, 0.196] | 0.932 → 0.836 / 0.932 → 0.836 | 0.002 |
| DuoRC | slice gain | 0.283 / 0.283 | 0.863 / 0.863 | [0.038, 0.076] / [0.036, 0.077] | 0.951 → 0.867 / 0.951 → 0.867 | 0.002 |
| WikiQA, Haiku judge | refused at the screen | 0.031 / 0.033 | not run (screen) | not run (screen) | not run (screen) | 0.001 |

The surface predictor's AUC, A(s) − A_slice(s), the slice and the raw AUCs
match exactly in every setting, except that DuoRC's slice has 675 rows here
against 674 in the repository (one row at the threshold). No reported number
differs by more than 0.003. On the same features our ridge agrees with
scikit-learn 1.10's `Ridge` (R² 0.3798 vs 0.3798 on ASNQ), so the remaining
gaps come from the library version the paper used (scikit-learn 1.6.1), not
from the method. The Haiku judge stops at the screen (R² below 0.05), as the
paper reports. TriviaQA's cached rows are an object `.npy`; the script reads
them with a restricted unpickler that only rebuilds numpy arrays. SQuAD is
loaded as `rajpurkar/squad`, where the original `squad` dataset now lives.
The designed code audit and the controlled ρ model were not re-run.

## Demo results (synthetic, `examples/demo_output.txt`)

| scenario | format effect raw → adjusted | alignment change [95% CI] | verdict |
|---|---|---|---|
| 1. length-biased pointwise judge, padding slope | +1.49 → −0.01 per log-length | +0.064 [+0.036, +0.098] | alignment gain |
| 2. same judge, regression slope | — | −0.051 [−0.113, +0.004] | no detectable alignment change |
| 3. pointwise judge with no length bias | no effect found | +0.000 [−0.001, +0.001] | no detectable alignment change |
| 4a. pairwise, probabilities | order gap 0.170 → 0.000 | +0.070 [+0.025, +0.120] | alignment gain |
| 4b. pairwise, hard A/B | order gap 0.220 → 0.000 | +0.040 [−0.005, +0.080] | no detectable alignment change |
| 5a. residualization, artifact–construct corr 0.5 | slice gain +0.630 | full +0.003 [−0.017, +0.023] | slice gain measured |
| 5b. residualization, artifact–construct corr 0.8 | slice gain +0.682 | full −0.171 [−0.191, −0.151] | slice gain measured, with full-population cost |

These are fake judges with biases we injected; they show the reports tell
the cases apart, nothing about real models. Scenario 5b is the paper's
warning in miniature: the slice looks repaired while overall alignment falls.

## Limitations

- Only position and length are probed by perturbation in this version.
- "Content-preserving" padding is approximate; prefer human-checked rewrites
  (`from_pairs`) for claims you publish.
- Built-in length adjusters are linear in log(length); the pairwise one works
  on the probability scale and is crude near 0 and 1.
- With hard A/B verdicts, order-averaging can only give 0, 0.5 or 1.
- With fewer than about 100 held-out items, CIs are wide; "no detectable
  alignment change" then means "not shown", not "no cost".
- Human labels are treated as the construct; noisy labels limit the audit.
- Judge calls are sequential, with no batching, retry or rate limiting.

## Development

```bash
pip install .[dev]
pytest
```

## License

MIT, see [LICENSE](LICENSE). `src/judgeaudit/residualize.py` is ported from
the paper's code at
[github.com/wdi1024/residualization-audit](https://github.com/wdi1024/residualization-audit),
which is also MIT licensed; its notice is in
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

## Citation

If you use the residualization audit, please cite the paper:

```bibtex
@misc{weon2026residualization,
  title         = {When Residualization Helps an Audit: Format Effects, Slice Gains, and Their Limits},
  author        = {Weon, Daein and Kang, Dong Ho},
  year          = {2026},
  eprint        = {2609.24194},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2609.24194}
}
```
