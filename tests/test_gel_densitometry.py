"""Guards on the bench-validation gel: lane structure, and the concentration it describes.

The repository currently holds ONE gel for M. tuberculosis, at 750 nM. The separate 1.5 uM gel
is not here yet. The two concentrations are different experimental conditions, not replicates,
so nothing may pool them or treat a template as n = 2.

**Storing both conditions is supported and is not what these tests prevent.** Adding a second
densitometry file is legitimate. What must never happen is two conditions reaching one
statistic, and that is guarded structurally rather than by forbidding the file:

  * `gel_densitometry_csv` must be a single string, never a list;
  * the bench validation performs exactly one `read_csv`;
  * it contains no `concat`, `merge(` or `append(`;
  * any additional densitometry table must stand on its own lanes, not extend the first.

To add the 1.5 uM condition later: give it its own config key and its own output files, and
report its statistics separately. Do not point `gel_densitometry_csv` at both.

The fourteen lanes are a negative control, an M13 positive control, eight maximizers
(Top1..Top8) and four minimizers (Worst9..Worst12). Lane matching in the workflow is by label,
so a renamed or duplicated label is a real defect, not a cosmetic one.
"""
import io
import os
import re

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DENS = os.path.join(REPO, "data", "lab_gel_quantification", "densitometry_750nM_refined.csv")
GEL_DIR = os.path.join(REPO, "data", "lab_gel_quantification")
MT_CONFIG = os.path.join(REPO, "config", "primases", "MT.yaml")
WORKFLOW = os.path.join(REPO, "src", "core", "workflows", "sequence_workflows.py")

N_MAXIMIZERS, N_MINIMIZERS, N_TEMPLATES, N_LANES = 8, 4, 12, 14

needs_dens = pytest.mark.skipif(not os.path.exists(DENS), reason="densitometry file is not present")


@needs_dens
def test_lane_structure():
    d = pd.read_csv(DENS)
    assert len(d) == N_LANES
    assert not d["label"].duplicated().any(), "lane matching is by label; duplicates break it"
    assert "long_au" in d.columns

    labels = set(d["label"].astype(str).str.strip())
    tops = {"Top%d" % i for i in range(1, N_MAXIMIZERS + 1)}
    worsts = {"Worst%d" % i for i in range(N_MAXIMIZERS + 1, N_MAXIMIZERS + N_MINIMIZERS + 1)}
    assert tops <= labels, "missing maximizer lanes: %s" % sorted(tops - labels)
    assert worsts <= labels, "missing minimizer lanes: %s" % sorted(worsts - labels)
    assert {"-c", "M13"} <= labels, "the two controls are not both present"
    # Controls are not templates.
    assert len(tops | worsts) == N_TEMPLATES
    assert len(labels - tops - worsts) == 2


@needs_dens
def test_every_lane_has_a_positive_long_product_reading():
    d = pd.read_csv(DENS)
    assert d["long_au"].notna().all()
    assert (d["long_au"] > 0).all()


@pytest.mark.skipif(not os.path.isdir(GEL_DIR), reason="gel directory is not present")
def test_a_second_concentration_may_be_stored_alongside_the_first():
    """Storing both conditions is allowed. Only POOLING them is forbidden.

    This deliberately does not assert that the 1.5 uM file is absent. Adding it is a
    legitimate thing to do; what must never happen is the two conditions being read into one
    analysis. That is guarded structurally by the three tests below: one scalar config key,
    one read, and no concatenation.
    """
    names = os.listdir(GEL_DIR)
    assert any("750" in n for n in names), "the 750 nM densitometry file has disappeared"

    others = [n for n in names
              if n.lower().endswith(".csv")
              and "750" not in n
              and re.search(r"densitometry", n, re.I)]
    for name in others:
        other = pd.read_csv(os.path.join(GEL_DIR, name))
        # A second condition is its own table with its own lanes, never extra rows bolted
        # onto the first. More lanes than the known plan means two gels in one file.
        if "label" in other.columns:
            assert len(other) <= N_LANES, (
                "%s holds %d lanes, more than the %d-lane plan of a single gel. If this is a "
                "second enzyme concentration it needs its own file and its own statistics; it "
                "must not extend the 750 nM table." % (name, len(other), N_LANES)
            )
            assert not other["label"].duplicated().any(), (
                "%s has duplicated lane labels, which is what pooling two concentrations into "
                "one table looks like." % name
            )


@pytest.mark.skipif(not os.path.exists(MT_CONFIG), reason="MT config is not present")
def test_the_densitometry_key_names_exactly_one_file():
    """A list here would let one analysis read two concentrations at once."""
    import yaml

    cfg = yaml.safe_load(io.open(MT_CONFIG, encoding="utf-8"))
    value = cfg.get("inputs", {}).get("gel_densitometry_csv")
    assert value is not None, "gel_densitometry_csv is not configured"
    assert isinstance(value, str), (
        "gel_densitometry_csv must name a single file; %r would let one run pool several "
        "enzyme concentrations. Give each condition its own key and its own statistics."
        % (value,)
    )


def test_the_workflow_reads_one_table_and_never_concatenates():
    """The structural guarantee that no two gels reach one statistic."""
    import inspect

    from src.core.workflows.sequence_workflows import SequenceWorkflowsMixin

    src = inspect.getsource(SequenceWorkflowsMixin._rl_template_validation)
    assert src.count("read_csv") == 1, (
        "the bench validation now reads %d tables; a second densitometry read is how two "
        "concentrations end up in one analysis" % src.count("read_csv")
    )
    for forbidden in ("concat", "merge(", "append("):
        assert forbidden not in src, (
            "`%s` appeared in the bench validation; combining densitometry frames pools "
            "experimental conditions" % forbidden
        )


@pytest.mark.skipif(not os.path.exists(MT_CONFIG), reason="MT config is not present")
def test_config_points_at_the_750nM_file():
    text = io.open(MT_CONFIG, encoding="utf-8").read()
    m = re.search(r"gel_densitometry_csv:\s*(\S+)", text)
    assert m, "gel_densitometry_csv is not configured"
    assert "750" in m.group(1)


def test_workflow_documents_the_concentration_and_the_clipping_limit():
    text = io.open(WORKFLOW, encoding="utf-8").read()
    low = text.lower()
    assert "not replicates" in low, "the docstring no longer says the concentrations are distinct"
    assert "750 nm" in low
    # The honest limit: integrated areas cannot establish pixel saturation.
    assert "detector saturation" in low
    assert "integrated" in low
