"""Every Optuna search in the pipeline has to repeat.

The searches used to run with Optuna's own unseeded sampler, so the tuned
hyperparameters changed on every run and no tuned number could be reproduced.
`make_optuna_sampler` is the one place that is allowed to build a sampler;
these tests pin its behaviour and check that nothing creates a bare one.
"""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

optuna = pytest.importorskip("optuna")

from src.utils import DEFAULT_SEED, make_optuna_sampler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def search(sampler, n_trials=12):
    """Run a tiny search and return the values the sampler proposed."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seen = []

    def objective(trial):
        a = trial.suggest_float("a", 0.0, 1.0)
        b = trial.suggest_int("b", 1, 100)
        seen.append((a, b))
        return -((a - 0.3) ** 2) - abs(b - 40)

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return seen, study.best_params


def test_two_searches_with_the_same_seed_propose_the_same_points():
    first, first_best = search(make_optuna_sampler())
    second, second_best = search(make_optuna_sampler())
    assert first == second
    assert first_best == second_best


def test_a_different_seed_searches_somewhere_else():
    same, _ = search(make_optuna_sampler(seed=DEFAULT_SEED))
    other, _ = search(make_optuna_sampler(seed=DEFAULT_SEED + 1))
    assert same != other, "the seed argument is not reaching the sampler"


def test_an_unseeded_sampler_really_does_wander():
    """Shows what the pipeline used to do, so the test above means something."""
    first, _ = search(optuna.samplers.TPESampler())
    second, _ = search(optuna.samplers.TPESampler())
    assert first != second


def test_no_workflow_builds_its_own_unseeded_sampler():
    """A bare TPESampler() anywhere in the pipeline would be unreproducible."""
    offenders = []
    for folder in ("src", "."):
        root = os.path.join(REPO, folder) if folder != "." else REPO
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d not in (".git", "results", "runs", "data",
                                        "__pycache__", "tests", ".venv")]
            for name in filenames:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8", errors="replace") as handle:
                    for number, line in enumerate(handle, 1):
                        if line.lstrip().startswith("#"):
                            continue
                        # A sampler built with no seed= argument at all.
                        if re.search(r"TPESampler\(\s*\)", line):
                            rel = os.path.relpath(path, REPO)
                            offenders.append(f"{rel}:{number}")
        if folder == ".":
            break
    assert not offenders, (
        "these build an unseeded Optuna sampler; use make_optuna_sampler(): "
        + ", ".join(offenders))
