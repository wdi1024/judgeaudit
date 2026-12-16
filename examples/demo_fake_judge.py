"""End-to-end demo with deterministic fake judges. No API key needed.

    python examples/demo_fake_judge.py

In every scenario the raw judge score stays the reported score. The adjusted
score is an audit diagnostic: the report shows how much of a format effect it
removes and, next to it, what that does to agreement with human labels.

1. Pointwise judge that rewards length; adjustment slope from the padding test.
2. Same judge; adjustment slope from regressing score on length. Longer
   answers are genuinely a bit better here, so this removes real signal.
3. A pointwise judge with no length bias.
4. Pairwise judge with position and length bias (probabilities, then hard A/B).
5. The paper's cross-fitted residualization audit (arXiv:2609.24194) on a
   synthetic score whose surface artifact is weakly vs strongly entangled with
   the construct: a slice gain can come with a full-population alignment cost.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from judgeaudit import LengthSlopeAdjust, audit_pairwise, audit_pointwise, residualization_audit  # noqa: E402
from judgeaudit.synthetic import (  # noqa: E402
    FakePairwiseJudge,
    FakePointwiseJudge,
    make_pairwise_dataset,
    make_pointwise_dataset,
)

N_BOOT = 1000


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main() -> None:
    data = make_pointwise_dataset(n=400, seed=1, length_quality_corr=0.4)

    banner("1. Pointwise judge with injected length bias; slope from the padding test")
    judge = FakePointwiseJudge(data.quality, length_bias=1.5)
    rep = audit_pointwise(judge, data.prompts, data.answers, data.human_scores, n_boot=N_BOOT)
    print(rep.summary())

    banner("2. Same judge; slope from regression (also removes real length-quality signal)")
    rep = audit_pointwise(judge, data.prompts, data.answers, data.human_scores,
                          adjuster=LengthSlopeAdjust(source="regression"), n_boot=N_BOOT)
    print(rep.alignment.table())
    print()
    print(rep.alignment.message())

    banner("3. Pointwise judge with NO length bias")
    clean = FakePointwiseJudge(data.quality, length_bias=0.0)
    rep = audit_pointwise(clean, data.prompts, data.answers, data.human_scores, n_boot=N_BOOT)
    print(rep.diagnostics[0].table())
    print()
    print(rep.alignment.message())

    pairs = make_pairwise_dataset(n=400, seed=2, length_quality_corr=0.3)
    for output in ("prob", "verdict"):
        banner(f"4. Pairwise judge with position + length bias (output={output!r})")
        pj = FakePairwiseJudge(pairs.quality, position_bias=0.8, length_bias=1.0, output=output)
        rep = audit_pairwise(pj, pairs.prompts, pairs.answers_a, pairs.answers_b,
                             pairs.human_prefs, n_boot=N_BOOT)
        print(rep.summary())

    for rho in (0.5, 0.8):
        banner(f"5. Residualization audit (arXiv:2609.24194), artifact-construct correlation {rho}")
        rng = np.random.default_rng(0)
        n = 3000
        construct = rng.normal(size=n)
        artifact = rho * construct + np.sqrt(1 - rho**2) * rng.normal(size=n)
        y = (construct + 0.5 * rng.normal(size=n) > 0).astype(float)  # human label
        score = construct + 1.2 * artifact + 0.3 * rng.normal(size=n)  # judge score
        res = residualization_audit(score, artifact[:, None], y)
        print(res.table())
        print()
        print(res.message())


if __name__ == "__main__":
    main()
