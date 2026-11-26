"""Small-sample statistics for the result tables (stdlib only).

Every function is deterministic and tested against closed forms
(tests/test_scripts.py).
"""
from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes out of n, in percent."""
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    # By construction the interval contains the point estimate and stays inside
    # [0, 1]. Hold both exactly: round-off must not print k = 0 as -0.0, nor
    # k = n as 99.99999999999999.
    point = 100 * p
    return (max(0.0, min(100 * (centre - half), point)),
            min(100.0, max(100 * (centre + half), point)))


def mcnemar_exact(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Paired comparison of two verdict lists on the same questions.

    Returns (only-a, only-b, two-sided exact p). The p value is the binomial
    test on the discordant pairs: the concordant pairs say nothing about a
    difference between the two arms.
    """
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    return n01, n10, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_difference(a: list[bool], b: list[bool]) -> tuple[float, float, float]:
    """Difference B minus A in percentage points, with a Wald 95% interval.

    The interval is built on the discordant pairs only, like the exact test.
    Zero questions in common is a zero difference, not an error.
    """
    n = len(a)
    if not n:
        return 0.0, 0.0, 0.0
    n01, n10, _ = mcnemar_exact(a, b)
    diff = 100 * (n10 - n01) / n
    se = 100 * math.sqrt(n01 + n10) / n
    return diff, diff - 1.96 * se, diff + 1.96 * se


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two verdict lists on the same questions.

    1.0 when the two lists are identical and not constant.
    """
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa1 = sum(a) / n
    pb1 = sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
