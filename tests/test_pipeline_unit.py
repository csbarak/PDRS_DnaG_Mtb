"""Fast checks of the pipeline definition and its safety rules. No pipeline run needed."""
import json
import os
import re
import subprocess
import sys

import pandas as pd
import pytest

from src.pipeline import profiles
from src.pipeline.stages import BY_NAME, STAGES
from src.utils import LOCKED_XGB_PARAMS, locked_xgb_params


# ------------------------------------------------------------------ stage list
def test_stage_names_are_unique():
    names = [s.name for s in STAGES]
    assert len(names) == len(set(names))


def test_prerequisites_come_earlier_in_the_run_order():
    order = {s.name: i for i, s in enumerate(STAGES)}
    for s in STAGES:
        for req in s.requires:
            assert req in order, f"{s.name} requires unknown stage {req}"
            assert order[req] < order[s.name], f"{s.name} runs before its prerequisite {req}"


def test_every_stage_declares_an_output():
    for s in STAGES:
        assert s.outputs, f"stage {s.name} declares no output, so its success cannot be checked"


def test_every_flow_is_a_real_mainclass_flow():
    src = open("mainClass.py", encoding="utf-8").read()
    for s in STAGES:
        if s.kind == "flow":
            assert f'flow == "{s.flow}"' in src or f"flow == '{s.flow}'" in src, \
                f"stage {s.name}: mainClass.py has no branch for flow {s.flow}"


def test_held_out_test_set_is_never_evaluated_by_the_pipeline():
    """The only stage that touches final_test must pass --val-only."""
    final = [s for s in STAGES if s.flow == "final_test"]
    assert final, "the locked-model sanity stage is missing"
    for s in final:
        assert "--val-only" in s.flow_args, f"stage {s.name} would evaluate the sealed test split"


# --------------------------------------------------------------------- profiles
@pytest.mark.parametrize("primase", profiles.available_profiles())
def test_profile_loads_and_points_at_an_existing_split(primase):
    p = profiles.load_profile(primase)
    paths = profiles.split_paths(p)
    assert os.path.exists(paths["train"]) and os.path.exists(paths["val"])
    for name in p.get("skip_stages") or []:
        assert name in BY_NAME, f"{primase} profile skips unknown stage {name}"


def test_unknown_primase_gives_a_clear_error():
    with pytest.raises(profiles.ProfileError):
        profiles.load_profile("NOT_A_PRIMASE")


def test_effective_config_routes_paths_and_keeps_the_results_folder_name(tmp_path):
    p = profiles.load_profile("MT")
    cfg = profiles.build_effective_config(p, str(tmp_path))
    assert cfg["data_path"] == "data/primase_MT_500_train_data.csv"
    assert cfg["val_data_path"] == "data/primase_MT_500_val_data.csv"
    assert cfg["results_path"] == str(tmp_path)
    # these keys would rename the results folder (see _derive_run_tag)
    for key in ("primase_name", "primase_id", "experiment_name", "run_tag", "dataset_name"):
        assert key not in cfg
    assert profiles.run_tag(p) == "primase_MT_500_train_data"


def test_mt_thesis_split_is_frozen_and_built_without_defect_filtering():
    pre = profiles.load_profile("MT")["preprocessing"]
    assert pre["frozen_split"] is True
    assert pre["defects"]["enabled"] is False


# ------------------------------------------------------------ committed data
def test_mt_split_sizes_match_the_thesis():
    paths = profiles.split_paths(profiles.load_profile("MT"))
    assert len(pd.read_csv(paths["train"])) == 15102
    assert len(pd.read_csv(paths["val"])) == 5034
    # test split: count lines only, never load its contents into an analysis
    with open(paths["test"], "rb") as fh:
        assert sum(1 for _ in fh) - 1 == 5033


def test_mt_train_and_val_do_not_share_probes():
    paths = profiles.split_paths(profiles.load_profile("MT"))
    train, val = pd.read_csv(paths["train"]), pd.read_csv(paths["val"])
    assert not set(train["ID"]) & set(val["ID"])
    assert train["Sequence"].str.len().eq(30).all() and val["Sequence"].str.len().eq(30).all()
    assert train["score"].between(0, 1).all()


# ------------------------------------------------------------------ split code
def _toy(n=23):
    return pd.DataFrame({"ID": [f"p{i}" for i in range(n)], "Sequence": ["A" * 30] * n,
                         "score": [1 - i / n for i in range(n)]})


def test_split_is_rank_modulo_5_and_deterministic(tmp_path):
    from src.preprocessing.preprocessing_for_flow import FlowPreprocessor
    pre = FlowPreprocessor()
    a = pre._split_by_modulo_and_save(_toy(), "toy", out_dir=str(tmp_path / "a"))
    b = pre._split_by_modulo_and_save(_toy(), "toy", out_dir=str(tmp_path / "b"))
    for part in ("train", "val", "test"):
        assert open(a[part]).read() == open(b[part]).read()
    train, val, test = (pd.read_csv(a[k]) for k in ("train", "val", "test"))
    assert list(val["ID"]) == [f"p{i}" for i in range(23) if i % 5 == 3]
    assert list(test["ID"]) == [f"p{i}" for i in range(23) if i % 5 == 4]
    assert len(train) + len(val) + len(test) == 23


def test_split_refuses_to_overwrite_existing_files(tmp_path):
    from src.preprocessing.preprocessing_for_flow import FlowPreprocessor
    pre = FlowPreprocessor()
    pre._split_by_modulo_and_save(_toy(), "toy", out_dir=str(tmp_path))
    with pytest.raises(FileExistsError):
        pre._split_by_modulo_and_save(_toy(), "toy", out_dir=str(tmp_path))
    pre._split_by_modulo_and_save(_toy(), "toy", out_dir=str(tmp_path), overwrite=True)


# ---------------------------------------------------------- locked parameters
def test_locked_xgb_parameters_are_the_thesis_values():
    assert LOCKED_XGB_PARAMS == {
        'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067, 'min_child_weight': 8,
        'gamma': 0.001, 'reg_alpha': 0.703, 'reg_lambda': 2.02, 'subsample': 0.785,
        'colsample_bytree': 0.758,
    }


def test_locked_params_are_defined_once_not_copied_into_mainclass():
    assert "'n_estimators': 463" not in open("mainClass.py", encoding="utf-8").read()


def test_locked_params_helper_returns_a_copy_and_honours_a_config_override():
    p = locked_xgb_params()
    p["max_depth"] = 1
    assert LOCKED_XGB_PARAMS["max_depth"] == 8
    assert locked_xgb_params({"locked_xgb_params": {"max_depth": 3}}) == {"max_depth": 3}
    assert locked_xgb_params(explicit_runtime=True)["random_state"] == 42


# ------------------------------------------------------------------ entry points
def test_run_pipeline_lists_stages():
    out = subprocess.run([sys.executable, "run_pipeline.py", "--list"], capture_output=True, text=True)
    assert out.returncode == 0
    for s in STAGES:
        assert s.name in out.stdout


def test_dry_run_never_asks_for_the_sealed_test(tmp_path):
    out = subprocess.run([sys.executable, "run_pipeline.py", "--primase", "MT", "--dry-run",
                          "--results-dir", str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    final_lines = [l for l in out.stdout.splitlines() if "--flow final_test" in l]
    assert final_lines and all("--val-only" in l for l in final_lines)


def test_mainclass_exits_non_zero_when_the_data_is_missing(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("data_path: data/does_not_exist.csv\nresults_path: %s\n" % tmp_path)
    out = subprocess.run([sys.executable, "mainClass.py", "--flow", "eda", "--config", str(cfg)],
                         capture_output=True, text=True)
    assert out.returncode != 0, "a failed data load must not look like success"


def test_every_stage_is_documented():
    from src.pipeline.stage_guide import GROUPS, GUIDE
    from src.pipeline.stages import STAGES
    names = [s.name for s in STAGES]
    assert sorted(GUIDE) == sorted(names)
    grouped = [n for _, members in GROUPS for n in members]
    assert sorted(grouped) == sorted(names)
    for name, g in GUIDE.items():
        assert g["what"] and g["look_at"] and g["expect"], name


def test_pipeline_doc_is_up_to_date():
    import os
    from src.pipeline import docs
    path = os.path.join(docs.REPO, "docs", "PIPELINE.md")
    with open(path, encoding="utf-8") as fh:
        assert fh.read() == docs.build(), "run: python -m src.pipeline.docs"


def test_every_flow_is_a_stage_or_documented():
    import os
    import re
    from src.pipeline import docs
    from src.pipeline.stage_guide import OTHER_FLOWS
    from src.pipeline.stages import STAGES
    with open(os.path.join(docs.REPO, "mainClass.py"), encoding="utf-8") as fh:
        src = fh.read()
    block = src[src.index("choices=["):src.index("default=", src.index("choices=["))]
    choices = set(re.findall(r"""["']([\w\-]+)["']""", block))
    dispatched = set(re.findall(r"""flow == ["']([\w\-]+)["']""", src))
    assert choices == dispatched, "a --flow choice has no implementation, or the other way round"
    staged = {s.flow for s in STAGES if s.flow}
    assert choices == staged | set(OTHER_FLOWS)


def test_a_second_run_keeps_the_stages_of_the_first(tmp_path):
    """--skip-slow then the long stages later: one report covering both."""
    from src.pipeline.runner import BLOCKED, FAILED, OK, SKIPPED, WARN, _write_reports

    pipe = str(tmp_path)
    counts = {OK: 1, WARN: 0, FAILED: 0, BLOCKED: 0, SKIPPED: 0}
    first = {"primase": "T7", "started": "2026-12-19T10:00:00", "total_seconds": 60.0,
             "seed": 42, "results_dir": "runs/x", "counts": counts,
             "stages": [{"stage": "eda", "status": OK, "seconds": 30.0},
                        {"stage": "stats", "status": OK, "seconds": 30.0}]}
    _write_reports(pipe, first)
    second = dict(first, started="2026-12-21T02:00:00",
                  stages=[{"stage": "model_comparison", "status": OK, "seconds": 20552.0}])
    _write_reports(pipe, second)

    report = open(os.path.join(pipe, "RUN_REPORT.md"), encoding="utf-8").read()
    for stage in ("eda", "stats", "model_comparison"):
        assert f"`{stage}`" in report, f"{stage} is missing from the merged report"
    assert "from the run of 2026-12-19T10:00:00" in report, "carried-over rows say where they came from"
    assert report.index("`eda`") < report.index("`model_comparison`"), "pipeline order, not run order"


def test_a_partial_run_links_to_the_right_doc_section(tmp_path):
    """The number in the report is the stage's place in the pipeline."""
    from src.pipeline.runner import BLOCKED, FAILED, OK, SKIPPED, WARN, _write_reports
    from src.pipeline.stages import BY_NAME

    expected = list(BY_NAME).index("generate_seq") + 1
    _write_reports(str(tmp_path), {
        "primase": "MT", "started": "2026-12-21T02:00:00", "total_seconds": 1.0, "seed": 42,
        "results_dir": "runs/x", "counts": {OK: 1, WARN: 0, FAILED: 0, BLOCKED: 0, SKIPPED: 0},
        "stages": [{"stage": "generate_seq", "status": OK, "seconds": 1.0}]})
    report = open(os.path.join(tmp_path, "RUN_REPORT.md"), encoding="utf-8").read()
    assert f"| {expected} | [`generate_seq`]" in report
    # GitHub keeps underscores in heading slugs: "#### 23. `generate_seq`".
    assert f"#{expected}-generate_seq" in report, "the anchor matches the section in docs/PIPELINE.md"
    heading = f"#### {expected}. `generate_seq`"
    assert heading in open(os.path.join("docs", "PIPELINE.md"), encoding="utf-8").read(), \
        "the section the link points at really is generate_seq"


def test_skipping_a_stage_does_not_erase_an_earlier_result(tmp_path):
    """--skip-slow after an overnight run must not turn its OK into SKIPPED."""
    from src.pipeline.runner import BLOCKED, FAILED, OK, SKIPPED, WARN, _write_reports

    pipe = str(tmp_path)
    counts = {OK: 1, WARN: 0, FAILED: 0, BLOCKED: 0, SKIPPED: 1}
    _write_reports(pipe, {"primase": "T7", "started": "2026-12-21T02:00:00", "total_seconds": 2.0,
                          "seed": 42, "results_dir": "runs/x", "counts": counts,
                          "stages": [{"stage": "model_comparison", "status": OK, "seconds": 20552.0}]})
    _write_reports(pipe, {"primase": "T7", "started": "2026-12-22T09:00:00", "total_seconds": 2.0,
                          "seed": 42, "results_dir": "runs/x", "counts": counts,
                          "stages": [{"stage": "eda", "status": OK, "seconds": 10.0},
                                     {"stage": "model_comparison", "status": SKIPPED,
                                      "reason": "slow stage, --skip-slow"}]})
    rows = {r["stage"]: r for r in
            json.load(open(os.path.join(pipe, "run_report.json"), encoding="utf-8"))["stages_in_this_folder"]}
    assert rows["model_comparison"]["status"] == OK, "the real result survives the skip"
    assert rows["model_comparison"]["seconds"] == 20552.0
    assert rows["eda"]["status"] == OK


def test_a_stage_skipped_and_never_run_still_appears(tmp_path):
    from src.pipeline.runner import BLOCKED, FAILED, OK, SKIPPED, WARN, _write_reports

    _write_reports(str(tmp_path), {
        "primase": "T7", "started": "2026-12-22T09:00:00", "total_seconds": 1.0, "seed": 42,
        "results_dir": "runs/x", "counts": {OK: 0, WARN: 0, FAILED: 0, BLOCKED: 0, SKIPPED: 1},
        "stages": [{"stage": "db_export", "status": SKIPPED, "reason": "no source.mongo section"}]})
    report = open(os.path.join(tmp_path, "RUN_REPORT.md"), encoding="utf-8").read()
    assert "`db_export`" in report and "SKIPPED" in report
