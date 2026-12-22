"""Exploratory seed-42 schedule for the shared 40-round checkpoint."""

import json
from pathlib import Path

CONTROL = Path("outputs/block1024-60-dec15")
BRANCH = Path("outputs/block1024-timed-dec21")
INITIAL_BUDGET = 0.031025135562920837


def settings(step):
    if not 1 <= step <= 60:
        raise ValueError("Expected round 1 through 60")
    if step <= 40:
        return 0.03, INITIAL_BUDGET
    if step <= 50:
        return 0.015, 0.03085
    return 0.0075, 0.03084


def overrides():
    return {
        str(step): {"learning-rate": lr, "llz-budget": budget}
        for step in range(1, 61)
        for lr, budget in [settings(step)]
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_choice(client, budget):
    valid = [p for p in (0, 1, 2) if client["trial_ratios"][str(p)] <= budget]
    require(0 in valid, "Lossless candidate exceeds budget")
    p = min(valid, key=lambda p: (client["trial_bytes"][str(p)], p))
    require(
        client["selected"] == p
        and client["up"] == client["trial_bytes"][str(p)]
        and client["max_error"] <= p
        and client["D_add"] <= budget,
        f"Invalid choice for client {client['client']} at round {client['step']}",
    )
