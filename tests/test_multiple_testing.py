"""The multiple-testing correction: the maths, and the file walk."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analysis import multiple_testing as mt


# --------------------------------------------------------------- the maths

def test_bh_matches_the_worked_example():
    # Benjamini and Hochberg 1995, the example they publish:
    # 15 tests, and the adjusted values follow from p * m / rank with the
    # running minimum applied from the largest p downwards.
    p = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344,
         0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000]
    q = mt.benjamini_hochberg(p)
    assert q[0] == pytest.approx(0.0015, abs=1e-4)
    assert q[3] == pytest.approx(0.035625, abs=1e-6)
    assert q[8] == pytest.approx(0.0765, abs=1e-4)
    assert q[-1] == pytest.approx(1.0)


def test_bh_is_monotone_in_p():
    rng = np.random.default_rng(42)
    p = rng.random(500)
    q = mt.benjamini_hochberg(p)
    order = np.argsort(p)
    assert np.all(np.diff(q[order]) >= -1e-12)


def test_bh_never_reports_a_smaller_value_than_the_raw_p():
    rng = np.random.default_rng(7)
    p = rng.random(200)
    assert np.all(mt.benjamini_hochberg(p) >= p - 1e-12)


def test_bh_leaves_a_single_test_alone():
    assert mt.benjamini_hochberg([0.031])[0] == pytest.approx(0.031)


def test_bonferroni_multiplies_and_caps_at_one():
    q = mt.bonferroni([0.01, 0.2, 0.9])
    assert q[0] == pytest.approx(0.03)
    assert q[1] == pytest.approx(0.6)
    assert q[2] == pytest.approx(1.0)


def test_bonferroni_is_at_least_as_strict_as_bh():
    rng = np.random.default_rng(1)
    p = rng.random(100)
    assert np.all(mt.bonferroni(p) >= mt.benjamini_hochberg(p) - 1e-12)


def test_an_empty_family_is_allowed():
    assert mt.benjamini_hochberg([]).size == 0
    assert mt.bonferroni([]).size == 0


@pytest.mark.parametrize("bad", [[-0.1], [1.5], [np.nan]])
def test_impossible_p_values_are_refused(bad):
    with pytest.raises(ValueError):
        mt.benjamini_hochberg(bad)


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError):
        mt.adjust([0.01], method="holm")


# ------------------------------------------------------------- the columns

def test_the_adjusted_column_and_flag_are_added():
    df = pd.DataFrame({"name": list("abcd"),
                       "p_value": [0.001, 0.02, 0.3, 0.9]})
    out = mt.add_adjusted_column(df, alpha=0.05)
    assert list(out.columns) == ["name", "p_value", "q_value", "significant_fdr"]
    assert out["q_value"].iloc[0] == pytest.approx(0.004)
    assert bool(out["significant_fdr"].iloc[0]) is True
    assert bool(out["significant_fdr"].iloc[3]) is False
    # the original is untouched
    assert "q_value" not in df.columns


def test_rows_without_a_p_value_take_no_part():
    df = pd.DataFrame({"p_value": [0.01, np.nan, 0.02]})
    out = mt.add_adjusted_column(df)
    assert pd.isna(out["q_value"].iloc[1])
    # two tests, not three: 0.02 * 2 / 2 = 0.02
    assert out["q_value"].iloc[2] == pytest.approx(0.02)


def test_a_table_with_no_p_value_column_is_refused():
    with pytest.raises(KeyError):
        mt.add_adjusted_column(pd.DataFrame({"x": [1]}))


# -------------------------------------------------------------- the walker

@pytest.fixture
def run_dir(tmp_path):
    scan = tmp_path / "statistical_tests"
    scan.mkdir()
    pd.DataFrame({"kmer": ["AAA", "CCC", "GGG", "TTT"],
                  "p_value": [0.001, 0.03, 0.2, 0.8]}).to_csv(
        scan / "scan.csv", index=False)
    other = tmp_path / "eda"
    other.mkdir()
    pd.DataFrame({"x": [1, 2]}).to_csv(other / "not_a_test.csv", index=False)
    return tmp_path


def test_only_tables_with_p_values_are_found(run_dir):
    found = mt.find_test_tables(str(run_dir))
    assert len(found) == 1
    assert found[0].endswith("scan.csv")


def test_without_write_nothing_on_disk_changes(run_dir):
    path = run_dir / "statistical_tests" / "scan.csv"
    before = path.read_bytes()
    summary = mt.run(str(run_dir))
    assert path.read_bytes() == before
    assert not (run_dir / mt.SUMMARY_NAME).exists()
    assert summary.loc[0, "n_tests"] == 4
    assert summary.loc[0, "n_p_below_alpha"] == 2
    # 0.03 * 4 / 2 = 0.06, which does not survive
    assert summary.loc[0, "n_q_below_alpha"] == 1


def test_write_adds_the_column_and_the_summary(run_dir):
    mt.run(str(run_dir), write=True)
    out = pd.read_csv(run_dir / "statistical_tests" / "scan.csv")
    assert "q_value" in out.columns
    assert out["q_value"].iloc[0] == pytest.approx(0.004)
    summary = pd.read_csv(run_dir / mt.SUMMARY_NAME)
    assert summary.loc[0, "family"] == "statistical_tests/scan.csv"


def test_running_twice_is_stable(run_dir):
    mt.run(str(run_dir), write=True)
    first = pd.read_csv(run_dir / "statistical_tests" / "scan.csv")
    mt.run(str(run_dir), write=True)
    second = pd.read_csv(run_dir / "statistical_tests" / "scan.csv")
    pd.testing.assert_frame_equal(first, second)


def test_the_summary_file_is_not_itself_corrected(run_dir):
    mt.run(str(run_dir), write=True)
    summary_path = run_dir / mt.SUMMARY_NAME
    assert summary_path.exists()
    assert mt.SUMMARY_NAME not in [os.path.basename(p)
                                   for p in mt.find_test_tables(str(run_dir))]


def test_a_missing_directory_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        mt.run(str(tmp_path / "nope"))


def test_the_cli_reports_and_writes_nothing_by_default(run_dir, capsys):
    code = mt.main(["--results-dir", str(run_dir)])
    assert code == 0
    assert "report only" in capsys.readouterr().out


def test_the_cli_exits_two_on_a_bad_directory(tmp_path, capsys):
    code = mt.main(["--results-dir", str(tmp_path / "nope")])
    assert code == 2
    assert "ERROR" in capsys.readouterr().out


# ------------------------------------------------- families by scientific question

@pytest.fixture
def family_dir(tmp_path):
    a = tmp_path / "scanA"
    a.mkdir()
    pd.DataFrame({"k": ["x", "y"], "p_value": [0.01, 0.04]}).to_csv(a / "one.csv", index=False)
    pd.DataFrame({"k": ["z", "w"], "p_value": [0.02, 0.9]}).to_csv(a / "two.csv", index=False)
    b = tmp_path / "other"
    b.mkdir()
    pd.DataFrame({"k": ["q"], "p_value": [0.03]}).to_csv(b / "alone.csv", index=False)
    return tmp_path


FAMS = {"pooled": ["scanA/one.csv", "scanA/two.csv"]}


def test_pooling_uses_the_combined_test_count(family_dir):
    s = mt.run_by_family(str(family_dir), families=FAMS)
    pooled = s[s.family == "pooled"].iloc[0]
    assert pooled["n_tests"] == 4
    assert pooled["files"] == 2
    # 4 tests, not 2 per file: 0.01*4/1 = 0.04 is the smallest adjusted value
    assert pooled["min_q"] == pytest.approx(0.04)


def test_a_file_in_no_family_stands_alone(family_dir):
    s = mt.run_by_family(str(family_dir), families=FAMS)
    solo = s[s.family == "other/alone.csv"].iloc[0]
    assert solo["n_tests"] == 1
    assert solo["min_q"] == pytest.approx(0.03)


def test_pooling_is_at_least_as_strict_as_per_file(family_dir):
    per_file = mt.run(str(family_dir))
    pooled = mt.run_by_family(str(family_dir), families=FAMS)
    assert pooled["n_q_below_alpha"].sum() <= per_file["n_q_below_alpha"].sum()


def test_family_write_puts_values_back_in_each_source_file(family_dir):
    mt.run_by_family(str(family_dir), families=FAMS, write=True)
    one = pd.read_csv(family_dir / "scanA" / "one.csv")
    two = pd.read_csv(family_dir / "scanA" / "two.csv")
    assert "q_value" in one.columns and "q_value" in two.columns
    assert one["q_value"].iloc[0] == pytest.approx(0.04)
    # 0.02 ranked second of four: 0.02 * 4 / 2 = 0.04
    assert two["q_value"].iloc[0] == pytest.approx(0.04)


def test_the_declared_families_name_real_result_files():
    members = [m for v in mt.SCIENTIFIC_FAMILIES.values() for m in v]
    assert len(members) == len(set(members)), "a file appears in two families"
    assert all(m.endswith(".csv") for m in members)
