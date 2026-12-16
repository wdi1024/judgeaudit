"""How to turn your own LLM client into a judge callable.

judgeaudit never calls a provider. You write one small function that sends a
prompt to whatever model you use (hosted API, in-house server, local model)
and returns text. This file shows the wrapping; it does not run any model and
contains no key. Read your key from your own environment as you normally do.

    from my_llm import call_llm          # your code: (str) -> str
    judge = make_pairwise_judge(call_llm)
    judge = CachedJudge(judge)            # avoid paying twice for repeated inputs
    report = audit_pairwise(judge, prompts, answers_a, answers_b, human_prefs)
"""
from __future__ import annotations

import re
from typing import Callable

PAIRWISE_TEMPLATE = """You are comparing two answers to the same question.

Question:
{prompt}

[Answer A]
{answer_a}

[Answer B]
{answer_b}

Which answer is better? Reply with exactly one of: A, B, tie."""

POINTWISE_TEMPLATE = """Rate the answer to the question on a 1-10 scale.

Question:
{prompt}

Answer:
{answer}

Reply with a single integer from 1 to 10."""


def make_pairwise_judge(call_llm: Callable[[str], str]) -> Callable[[str, str, str], str]:
    """``call_llm(text) -> reply text``. Returns judge(prompt, a, b) -> 'A' | 'B' | 'tie'."""

    def judge(prompt: str, answer_a: str, answer_b: str) -> str:
        reply = call_llm(PAIRWISE_TEMPLATE.format(prompt=prompt, answer_a=answer_a, answer_b=answer_b))
        m = re.search(r"\b(A|B|tie)\b", reply, flags=re.IGNORECASE)
        if not m:
            raise ValueError(f"Could not parse verdict from: {reply[:200]!r}")
        return m.group(1)

    return judge


def make_pointwise_judge(call_llm: Callable[[str], str]) -> Callable[[str, str], float]:
    """``call_llm(text) -> reply text``. Returns judge(prompt, answer) -> float score."""

    def judge(prompt: str, answer: str) -> float:
        reply = call_llm(POINTWISE_TEMPLATE.format(prompt=prompt, answer=answer))
        m = re.search(r"\b(10|[1-9])\b", reply)
        if not m:
            raise ValueError(f"Could not parse score from: {reply[:200]!r}")
        return float(m.group(1))

    return judge


# Example of a call_llm for a typical chat-completions style SDK. Replace the
# body with your own client call; nothing here is executed on import.
#
# def call_llm(text: str) -> str:
#     resp = client.chat(model=MODEL_NAME, messages=[{"role": "user", "content": text}],
#                        temperature=0)
#     return resp.text
#
# If your API returns token log-probabilities, a soft preference such as
# P("A") / (P("A") + P("B")) is a better judge output than a hard verdict:
# return that float in [0, 1] instead of the string.


if __name__ == "__main__":
    # Offline self-check with a stand-in "model" that always answers A.
    judge = make_pairwise_judge(lambda text: "A")
    print(judge("q", "first", "second"))
