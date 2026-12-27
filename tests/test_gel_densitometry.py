"""Guards on the bench-validation gel: lane structure, and the concentration it describes.

The repository holds ONE gel for M. tuberculosis, at 750 nM. The separate 1.5 uM gel is not
here and is not read by the pipeline. The two concentrations are different experimental
conditions, not replicates, so nothing may pool them or treat a template as n = 2.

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
def test_only_the_750nM_gel_is_in_the_repository():
    """If a 1.5 uM densitometry file is ever added, it must not silently become a replicate."""
    names = os.listdir(GEL_DIR)
    assert any("750" in n for n in names)
    higher = [n for n in names if re.search(r"1[._]5\s*u|1500\s*nM", n, re.I)]
    assert not higher, (
        "a second enzyme concentration appeared in %s: %s. It is a different experimental "
        "condition, not a replicate. Give it its own config key and its own statistics; do "
        "not pool it with the 750 nM lanes." % (GEL_DIR, higher)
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
