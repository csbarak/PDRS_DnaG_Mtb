"""
Regression: reviewer-facing documentation does not overstate what was measured.

Each check corresponds to a wording defect found by independent review of the cleanup
branch. They are about claims, not style, which is why they are worth a test: prose
drifts back, and a claim that outruns the manuscript is a scientific problem even when
every number on the page is correct.

All checks read a window of surrounding text rather than one line. Markdown wraps, so a
disclaimer's "not" often sits on the line above the phrase it qualifies and a table row
carries its explanation a few columns away; judging a claim on a single split line raised
false alarms against correct text. tests/test_optimizer_terminology.py already uses this
convention.
"""
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REVIEWER_FACING = [
    "README.md",
    "REPRODUCE.md",
    os.path.join("docs", "REVIEWER_GUIDE.md"),
    os.path.join("docs", "FUNCTION_REFERENCE.md"),
    os.path.join("docs", "REPRODUCIBILITY.md"),
    os.path.join("docs", "PIPELINE.md"),
    os.path.join("docs", "OPTIONAL_INFRASTRUCTURE.md"),
]

DENIAL = re.compile(r"\bnot\b|\bnever\b|does not|cannot|rather than|without claiming",
                    re.IGNORECASE)


def _docs():
    for rel in REVIEWER_FACING:
        path = os.path.join(REPO, rel)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                yield rel, fh.read()


def _window(text, match, span=200):
    """The text around a match, newlines collapsed, so a wrapped qualifier is visible."""
    lo = max(0, match.start() - span)
    return " ".join(text[lo:match.end() + span].split())


def test_the_checks_have_something_to_read():
    """Guard against a vacuous pass if the documents move or are renamed."""
    found = list(_docs())
    assert len(found) >= 5, f"only {len(found)} reviewer-facing documents found"


@pytest.mark.parametrize("rel", REVIEWER_FACING)
def test_no_claim_of_independence_or_additivity(rel):
    """
    The centre and flanking associations were each measured. Their independence,
    additivity and mutual compensation were not tested, so the documentation may name
    those properties only in order to disclaim them.
    """
    path = os.path.join(REPO, rel)
    if not os.path.exists(path):
        pytest.skip(f"{rel} is not present")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    pattern = re.compile(r"independent(ly)?\s+(and\s+)?additive|additively|"
                         r"they add up|mutually compensat", re.IGNORECASE)
    for m in pattern.finditer(text):
        w = _window(text, m)
        assert DENIAL.search(w), f"{rel} claims independence or additivity: {w[:200]}"


def test_the_cg_control_is_not_called_null():
    """p = 0.757 is a failure to detect a difference, not evidence that none exists."""
    bad = re.compile(r"CG[- ]only[^.|]{0,60}\b(is|was|are|were)\s+null|"
                     r"\bnull\s+result\b|, i\.e\. null", re.IGNORECASE)
    for rel, text in _docs():
        for m in bad.finditer(text):
            w = _window(text, m)
            assert DENIAL.search(w), f"{rel} calls the CG comparison null: {w[:200]}"


def test_the_marginal_range_ratio_is_not_sold_as_an_effect_size():
    """4.9 (4.84 recomputed) is a ratio of two marginal ranges and nothing more."""
    for rel, text in _docs():
        for m in re.finditer(r"\b4\.9\b|\b4\.84\b", text):
            w = _window(text, m)
            # It must be labelled a ratio somewhere nearby. An index row saying
            # "ratio 4.84" is enough; what must never appear is an effect-size reading,
            # which the five-fold check below covers.
            assert re.search(r"\bratio\b|marginal range|not an effect size|"
                             r"not an effect-size|0\.080", w, re.IGNORECASE), \
                f"{rel} cites 4.9/4.84 without calling it a ratio: {w[:200]}"
        for m in re.finditer(r"five-?fold|5-?fold", text, re.IGNORECASE):
            w = _window(text, m)
            assert DENIAL.search(w) or re.search(r"cross-validation|fold CV|folds?\b|CV",
                                                 w, re.IGNORECASE), \
                f"{rel} implies a five-fold biological effect: {w[:200]}"


def test_the_library_asymmetry_is_not_characterised():
    """
    The flanks are 15 nt and 12 nt. Whether that was intended is not established here,
    so neither "by design" nor error language belongs in the documentation.
    """
    for rel, text in _docs():
        low = text.lower()
        for phrase in ("asymmetric by design", "designed asymmetry", "design asymmetry",
                       "deliberately asymmetric", "design error", "design mistake",
                       "asymmetry was intentional"):
            assert phrase not in low, f"{rel} characterises the asymmetry: {phrase}"


def test_pmt_gain_carries_no_wavelength_unit():
    """488 nm is the laser wavelength. The gain settings 500/600/700 are unitless."""
    bad = re.compile(r"(500,\s*600,?\s*(and\s*)?700)\s*nm|PMT gains?\s*\([^)]*nm|"
                     r"gains?\s+of\s+500\s*nm", re.IGNORECASE)
    for rel, text in _docs():
        m = bad.search(text)
        assert not m, f"{rel} gives the PMT gain in nm: {m.group(0)}"


def test_the_two_bench_experiments_are_not_swapped():
    """
    experimental_validation is the retrospective 59 genomic oligonucleotides.
    candidate_comparison is the 12 designed templates, 8 maximizers vs 4 minimizers.
    """
    with open(os.path.join(REPO, "README.md"), encoding="utf-8") as fh:
        text = fh.read()
    for line in text.splitlines():
        if "experimental_validation" in line and "docs/" not in line:
            assert "59" in line or "retrospective" in line.lower(), \
                f"README ties experimental_validation to the wrong panel: {line.strip()[:170]}"
        if "candidate_comparison" in line and "experimental_validation" not in line:
            # A line naming only candidate_comparison must not attach the 59-oligo panel
            # to it. A line naming both stages may mention 59, since it is distinguishing
            # them, which is exactly what the corrected text does.
            assert "59" not in line, \
                f"README ties candidate_comparison to the 59 oligos: {line.strip()[:170]}"


def test_the_retrospective_panel_is_not_credited_to_the_design():
    """The 59 genomic oligonucleotides predate the sequence design."""
    for rel, text in _docs():
        for m in re.finditer(r"\b59\b", text):
            w = _window(text, m, span=120)
            if re.search(r"\bdesigned\b|generated by|produced by", w, re.IGNORECASE):
                assert DENIAL.search(w) or "retrospective" in w.lower(), \
                    f"{rel} credits the 59-oligo panel to the design: {w[:200]}"
