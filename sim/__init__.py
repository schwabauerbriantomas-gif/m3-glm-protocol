"""Self-Improvement Memory (SIM) for the harness optimizer — seed and loop.

Outside ``protocol/`` and ``bench/`` on purpose: the digest of those two
directories is the fingerprint of every measured run, and a tool that lives
inside them would change it.

Reference: arXiv:2611.18856 — "Self-Improvement Memory Enables Continual
Recursive Self-Improvement" (Yu et al., 2026). SIM belongs to the optimizer
(proposer and selector), not to the task-solving policy.
"""
