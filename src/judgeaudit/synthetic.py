"""Synthetic data and deterministic fake judges with known, injected biases.

For demos and tests only. Each answer carries an id tag like ``[ans-17]`` so
the fake judges can look up its true quality; padding keeps the tag, so a
padded answer has the same true quality but more words. Noise is a
deterministic function of the input text, so the same call always returns
the same output (like a judge at temperature 0) while padded variants get
fresh noise.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

_TAG = re.compile(r"\[ans-(\d+)\]")
_WORDS = ("the answer explains each step of the method and why it works "
          "with a short example and a note on edge cases").split()


def _det_normal(*parts: str) -> float:
    """A standard-normal draw that depends only on the input strings."""
    h = hashlib.sha256("\x1f".join(parts).encode()).digest()
    u1 = (int.from_bytes(h[:8], "big") + 0.5) / 2**64
    u2 = (int.from_bytes(h[8:16], "big") + 0.5) / 2**64
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


def _answer_id(answer: str) -> int:
    m = _TAG.search(answer)
    if not m:
        raise ValueError("Synthetic answers must carry an [ans-N] tag.")
    return int(m.group(1))


def _make_answer(i: int, n_words: int) -> str:
    body = " ".join(_WORDS[k % len(_WORDS)] for k in range(max(n_words - 1, 1)))
    return f"[ans-{i}] {body[0].upper()}{body[1:]}."


@dataclass
class PointwiseDataset:
    prompts: List[str]
    answers: List[str]
    quality: Dict[int, float]
    human_scores: np.ndarray


@dataclass
class PairwiseDataset:
    prompts: List[str]
    answers_a: List[str]
    answers_b: List[str]
    quality: Dict[int, float]
    human_prefs: np.ndarray


def _pool(n: int, rng: np.random.Generator, length_quality_corr: float):
    q = rng.normal(5.0, 1.5, n)
    z = (q - q.mean()) / q.std()
    r = float(np.clip(length_quality_corr, -0.95, 0.95))
    loglen = math.log(80) + 0.5 * (r * z + math.sqrt(1 - r**2) * rng.normal(size=n))
    lens = np.maximum(5, np.round(np.exp(loglen))).astype(int)
    return q, lens


def make_pointwise_dataset(
    n: int = 400, seed: int = 0, length_quality_corr: float = 0.0, human_noise: float = 0.5
) -> PointwiseDataset:
    """n answers with true quality ~ N(5, 1.5); humans see quality plus noise.

    ``length_quality_corr`` sets how much longer answers are *genuinely*
    better, which is what gives regression-based length adjustment a larger alignment cost.
    """
    rng = np.random.default_rng(seed)
    q, lens = _pool(n, rng, length_quality_corr)
    answers = [_make_answer(i, int(lens[i])) for i in range(n)]
    prompts = [f"Question {i}: explain the method." for i in range(n)]
    human = q + rng.normal(0, human_noise, n)
    return PointwiseDataset(prompts, answers, {i: float(q[i]) for i in range(n)}, human)


def make_pairwise_dataset(
    n: int = 400, seed: int = 0, length_quality_corr: float = 0.0, human_noise: float = 0.5
) -> PairwiseDataset:
    """n pairs of answers; humans prefer the one with higher quality plus noise."""
    rng = np.random.default_rng(seed)
    q, lens = _pool(2 * n, rng, length_quality_corr)
    answers = [_make_answer(i, int(lens[i])) for i in range(2 * n)]
    a, b = answers[:n], answers[n:]
    qa, qb = q[:n], q[n:]
    human = ((qa + rng.normal(0, human_noise, n)) > (qb + rng.normal(0, human_noise, n))).astype(float)
    prompts = [f"Question {i}: explain the method." for i in range(n)]
    return PairwiseDataset(prompts, a, b, {i: float(q[i]) for i in range(2 * n)}, human)


class FakePointwiseJudge:
    """score = quality + length_bias * log(words) + noise."""

    def __init__(self, quality: Dict[int, float], length_bias: float = 0.8, noise: float = 0.3):
        self.quality = quality
        self.length_bias = length_bias
        self.noise = noise

    def __call__(self, prompt: str, answer: str) -> float:
        q = self.quality[_answer_id(answer)]
        n_words = max(len(answer.split()), 1)
        return q + self.length_bias * math.log(n_words) + self.noise * _det_normal("pt", prompt, answer)


class FakePairwiseJudge:
    """P(first slot wins) = sigmoid(sharpness * (q_A - q_B) + position_bias
    + length_bias * (log words_A - log words_B) + noise).

    ``output="prob"`` returns that probability; ``output="verdict"`` returns
    ``"A"`` or ``"B"``.
    """

    def __init__(
        self,
        quality: Dict[int, float],
        position_bias: float = 0.8,
        length_bias: float = 1.0,
        sharpness: float = 1.5,
        noise: float = 0.3,
        output: str = "prob",
    ):
        if output not in {"prob", "verdict"}:
            raise ValueError("output must be 'prob' or 'verdict'")
        self.quality = quality
        self.position_bias = position_bias
        self.length_bias = length_bias
        self.sharpness = sharpness
        self.noise = noise
        self.output = output

    def __call__(self, prompt: str, answer_a: str, answer_b: str):
        qa = self.quality[_answer_id(answer_a)]
        qb = self.quality[_answer_id(answer_b)]
        la = math.log(max(len(answer_a.split()), 1))
        lb = math.log(max(len(answer_b.split()), 1))
        logit = (self.sharpness * (qa - qb) + self.position_bias + self.length_bias * (la - lb)
                 + self.noise * _det_normal("pw", prompt, answer_a, answer_b))
        p = 1.0 / (1.0 + math.exp(-logit))
        if self.output == "verdict":
            return "A" if p > 0.5 else "B"
        return p
