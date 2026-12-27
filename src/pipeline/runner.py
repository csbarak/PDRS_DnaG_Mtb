"""
Runs the stages declared in stages.py, one subprocess per stage.

One subprocess per stage (rather than one long Python process) because:
  * each stage starts from the same freshly seeded random state, so a stage gives
    the same result whether it runs alone or after twenty others;
  * PYTHONHASHSEED only takes effect at interpreter start;
  * each stage gets its own log file;
  * a crash in one stage cannot take the others down.

A stage is reported OK only if its process exited 0 AND every declared output
file was written during this run. Stages whose prerequisites failed are BLOCKED;
stages whose optional inputs are absent are SKIPPED with the reason.
"""
import datetime
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import yaml

from src.pipeline import profiles
from src.pipeline import resume as resume_mod
from src.pipeline.stages import BY_NAME, STAGES, Stage

OK, WARN, FAILED, SKIPPED, BLOCKED = "OK", "OK_WITH_WARNINGS", "FAILED", "SKIPPED", "BLOCKED"

# Lines that flows print when they swallow a problem and carry on.
_PROBLEM_LINE = re.compile(r"^\s*(ERROR\b|NOT VERIFIED\b|❌|Traceback \(most recent call last\))")


def _select(stage_names: Optional[List[str]], start: Optional[str], until: Optional[str],
            skip: List[str], skip_slow: bool, profile: Dict[str, Any],
            include_optional: bool = False) -> List[Stage]:
    names = [s.name for s in STAGES]
    for n in list(stage_names or []) + [x for x in (start, until) if x] + list(skip):
        if n not in BY_NAME:
            raise SystemExit(f"Unknown stage '{n}'. Valid stages: {', '.join(names)}")
    if stage_names:
        # Named explicitly: an optional stage is an explicit entry point, so it runs.
        chosen = list(stage_names)
    else:
        # A default run reproduces the manuscript and nothing else. Optional stages
        # (whole-genome scanning, MongoDB export) are left out unless asked for.
        chosen = [n for n in names if include_optional or not BY_NAME[n].optional]
    if start:
        chosen = [n for n in chosen if names.index(n) >= names.index(start)]
    if until:
        chosen = [n for n in chosen if names.index(n) <= names.index(until)]
    return [BY_NAME[n] for n in names if n in chosen]      # always in pipeline order


def _outputs_state(stage: Stage, base: str, since: Optional[float],
                   inputs: Optional[Dict[str, Any]] = None) -> Dict[str, List[str]]:
    missing, stale = [], []
    expected = list(stage.outputs)
    for key, extra in stage.outputs_with_input.items():
        if (inputs or {}).get(key) and os.path.exists(str(inputs[key])):
            expected += extra
    for rel in expected:
        path = os.path.join(base, rel)
        if not os.path.exists(path):
            missing.append(rel)
        elif since is not None and os.path.getmtime(path) < since - 2.0:
            stale.append(rel)
    return {"missing": missing, "stale": stale}


def _command(stage: Stage, profile: Dict[str, Any], cfg_path: str, results_dir: str, seed: int,
             compare_cfg: Optional[str]) -> List[str]:
    if stage.kind == "preprocess":
        return [sys.executable, "-m", "src.pipeline.preprocess", "--primase", profile["primase"],
                "--step", stage.name, "--results-dir", results_dir]
    cmd = [sys.executable, "mainClass.py", "--flow", stage.flow, "--config", cfg_path, "--seed", str(seed)]
    cmd += stage.flow_args
    inputs = profile.get("inputs") or {}
    for key in stage.passes:
        if key == "compare_config":
            if compare_cfg:
                cmd += ["--compare-config", compare_cfg]
        elif inputs.get(key):
            cmd += ["--" + key.replace("_", "-"), inputs[key]]
    return cmd


def _scan_log(log_path: str, limit: int = 8) -> List[str]:
    problems = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if _PROBLEM_LINE.match(line):
                problems.append(line.strip()[:240])
    return problems[:limit] + ([f"... {len(problems) - limit} more"] if len(problems) > limit else [])


def run(primase: str, results_dir: str = "results", stage_names: Optional[List[str]] = None,
        start: Optional[str] = None, until: Optional[str] = None, skip: Optional[List[str]] = None,
        skip_slow: bool = False, seed: int = 42, dry_run: bool = False, stop_on_fail: bool = False,
        include_optional: bool = False,
        resume: bool = False, redo: Optional[List[str]] = None, redo_downstream: bool = False,
        status_only: bool = False) -> int:
    profile = profiles.load_profile(primase)
    tag = profiles.run_tag(profile)
    base = os.path.join(results_dir, tag)
    pipe_dir = os.path.join(base, "_pipeline")
    log_dir = os.path.join(pipe_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    cfg_path = profiles.write_effective_config(profile, results_dir)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    # Cross-primase comparison: only when the other primase already has EDA results here.
    compare_cfg = None
    other = profile.get("compare_with")
    if other:
        try:
            other_profile = profiles.load_profile(other)
            other_eda = os.path.join(results_dir, profiles.run_tag(other_profile), "eda", "mid_kmers",
                                     "middle_kmers_statistics.csv")
            if os.path.exists(other_eda):
                compare_cfg = profiles.write_effective_config(other_profile, results_dir)
        except profiles.ProfileError:
            compare_cfg = None

    inputs_for_outputs = dict(profile.get("inputs") or {}, compare_config=compare_cfg)
    state_rows = resume_mod.folder_state(profile, base, pipe_dir, _outputs_state, inputs_for_outputs)
    if status_only:
        print(resume_mod.describe(state_rows, base))
        return 0

    redo = set(redo or [])
    stale = [r["stage"] for r in state_rows if r["stale_split"]]
    if redo_downstream:
        redo |= set(stale)
    already_done = {r["stage"] for r in state_rows if r["done"]} - redo
    if resume and stale and not redo_downstream:
        print("Out of date: these finished against a different split from the one in place now, "
              "so their numbers come from different data:")
        print("  " + ", ".join(stale))
        print("  They are treated as done. Pass --redo-downstream to recompute them.\n")

    skip = list(skip or [])
    selected = _select(stage_names, start, until, skip, skip_slow, profile,
                       include_optional=include_optional)
    profile_skips = set(profile.get("skip_stages") or [])

    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED=str(seed), PYTHONUNBUFFERED="1",
               PYTHONIOENCODING="utf-8")

    print(f"Primase: {profile['primase']} ({profile.get('label', '')})")
    print(f"Results: {base}")
    print(f"Config:  {cfg_path}")
    print(f"Stages:  {len(selected)} selected, seed {seed}\n")

    split_sha = resume_mod.split_fingerprint(profile)
    records: List[Dict[str, Any]] = []
    status_of: Dict[str, str] = {}
    t_run = time.time()

    for idx, stage in enumerate(selected, 1):
        rec: Dict[str, Any] = {"stage": stage.name, "title": stage.title, "thesis": stage.thesis}
        reason = None
        if stage.name in skip:
            reason = "skipped on the command line (--skip)"
        elif resume and stage.name in already_done:
            reason = "already done in this folder (--resume)"
        elif stage.name in profile_skips:
            reason = f"listed under skip_stages in the {profile['primase']} profile"
        elif skip_slow and stage.slow:
            reason = f"slow stage (~{stage.est_minutes:.0f} min) skipped by --skip-slow"
        else:
            inputs = profile.get("inputs") or {}
            for key in stage.needs_inputs:
                if not inputs.get(key) or not os.path.exists(str(inputs[key])):
                    reason = f"input '{key}' not available ({inputs.get(key)})"
                    break
            if reason is None:
                for dotted in stage.needs_profile:
                    if not profiles.dotted_get(profile, dotted):
                        reason = f"the {profile['primase']} profile has no '{dotted}' section"
                        break
            if reason is None:
                for dotted in stage.needs_files:
                    value = profiles.dotted_get(cfg, dotted)
                    if not value or not os.path.exists(str(value)):
                        reason = f"config '{dotted}' does not point to an existing file ({value})"
                        break
        if reason:
            rec.update(status=SKIPPED, reason=reason)
            status_of[stage.name] = SKIPPED
            records.append(rec)
            print(f"[{idx:>2}/{len(selected)}] {stage.name:<28} SKIPPED  {reason}")
            continue

        # Prerequisites: either they ran OK in this invocation, or their outputs are already on disk.
        blockers = []
        for req in stage.requires:
            if status_of.get(req) in (FAILED, BLOCKED):
                blockers.append(f"{req} {status_of[req].lower()}")
            elif status_of.get(req) not in (OK, WARN):
                state = _outputs_state(BY_NAME[req], base, None)
                if BY_NAME[req].kind != "preprocess" and state["missing"]:
                    blockers.append(f"{req} has not been run (missing {state['missing'][0]})")
        if blockers:
            rec.update(status=BLOCKED, reason="; ".join(blockers))
            status_of[stage.name] = BLOCKED
            records.append(rec)
            print(f"[{idx:>2}/{len(selected)}] {stage.name:<28} BLOCKED  {rec['reason']}")
            continue

        rec["split_sha"] = split_sha
        cmd = _command(stage, profile, cfg_path, results_dir, seed, compare_cfg)
        rec["command"] = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        log_path = os.path.join(log_dir, f"{STAGES.index(stage) + 1:02d}_{stage.name}.log")
        rec["log"] = log_path
        if dry_run:
            rec.update(status="DRY_RUN")
            status_of[stage.name] = OK          # so the dry run shows the whole chain
            records.append(rec)
            print(f"[{idx:>2}/{len(selected)}] {stage.name:<28} would run: {rec['command']}")
            continue

        print(f"[{idx:>2}/{len(selected)}] {stage.name:<28} running (about {stage.est_minutes:.0f} min) ...", flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            log.write(f"# {rec['command']}\n# started {datetime.datetime.now().isoformat(timespec='seconds')}\n\n")
            log.flush()
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        rec["seconds"] = round(time.time() - t0, 1)
        rec["exit_code"] = proc.returncode
        state = _outputs_state(stage, base, t0,
                               dict(profile.get("inputs") or {}, compare_config=compare_cfg))
        problems = _scan_log(log_path)
        if proc.returncode != 0:
            rec.update(status=FAILED, reason=f"process exited with code {proc.returncode}")
        elif state["missing"]:
            rec.update(status=FAILED, reason="expected output not written: " + ", ".join(state["missing"]))
        elif state["stale"]:
            rec.update(status=FAILED, reason="output exists but was not rewritten by this run: " + ", ".join(state["stale"]))
        elif problems:
            rec.update(status=WARN, reason=f"finished, but the log has {len(problems)} error line(s)")
        else:
            rec.update(status=OK)
        if problems:
            rec["log_problems"] = problems
        status_of[stage.name] = rec["status"]
        records.append(rec)
        print(f"{'':>8}{rec['status']} in {rec['seconds']:.0f}s" + (f"  ({rec['reason']})" if rec.get("reason") else ""))
        if rec["status"] == FAILED and stop_on_fail:
            print("Stopping: --stop-on-fail")
            break

    summary = {
        "primase": profile["primase"], "run_tag": tag, "results_dir": base, "seed": seed,
        "started": datetime.datetime.fromtimestamp(t_run).isoformat(timespec="seconds"),
        "total_seconds": round(time.time() - t_run, 1),
        "effective_config": cfg_path, "stages": records, "split_sha": split_sha,
        "counts": {s: sum(1 for r in records if r.get("status") == s) for s in (OK, WARN, FAILED, SKIPPED, BLOCKED)},
    }
    if not dry_run:
        _write_reports(pipe_dir, summary)
    c = summary["counts"]
    print(f"\nDone in {summary['total_seconds'] / 60:.1f} min: {c[OK]} ok, {c[WARN]} with warnings, "
          f"{c[FAILED]} failed, {c[BLOCKED]} blocked, {c[SKIPPED]} skipped")
    if not dry_run:
        print(f"Report: {os.path.join(pipe_dir, 'RUN_REPORT.md')}")
    return 1 if (c[FAILED] or c[BLOCKED]) else 0


def _merge_with_previous(pipe_dir: str, summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Rows for every stage this results folder knows about, newest run winning.

    A results folder is usually filled in more than one go: `--skip-slow` first,
    then the long stages overnight. Without this, the second run would leave a
    report naming three stages and the first run's results would look as though
    they had never happened.
    """
    rows = list(summary["stages"])
    # A stage this run skipped carries no information about the stage. If an
    # earlier run in the same folder actually ran it, that row is the real one:
    # otherwise `--skip-slow` after an overnight run would erase its results.
    ran = {r["stage"] for r in rows if r.get("status") != SKIPPED}
    rows = [r for r in rows if r.get("status") != SKIPPED]
    skipped_now = [r for r in summary["stages"] if r.get("status") == SKIPPED]
    previous = os.path.join(pipe_dir, "run_report.json")
    if os.path.exists(previous):
        try:
            with open(previous, encoding="utf-8") as fh:
                old = json.load(fh)
        except (ValueError, OSError):
            return rows
        for r in (old.get("stages") or []):
            if r.get("stage") not in ran:
                rows.append(dict(r, from_earlier_run=old.get("started", "an earlier run")))
                ran.add(r.get("stage"))
    for r in skipped_now:
        if r["stage"] not in ran:
            rows.append(r)
            ran.add(r["stage"])
    order = {name: i for i, name in enumerate(BY_NAME)}
    return sorted(rows, key=lambda r: order.get(r.get("stage"), len(order)))


def _write_reports(pipe_dir: str, summary: Dict[str, Any]) -> None:
    summary["stages_in_this_folder"] = _merge_with_previous(pipe_dir, summary)
    with open(os.path.join(pipe_dir, "run_report.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    c = summary["counts"]
    lines = [
        f"# Pipeline run report: {summary['primase']}",
        "",
        f"- Started: {summary['started']}",
        f"- Duration: {summary['total_seconds'] / 60:.1f} min",
        f"- Seed: {summary['seed']}",
        f"- Results: `{summary['results_dir']}`",
        f"- This run: {c[OK]} ok, {c[WARN]} with warnings, {c[FAILED]} failed, {c[BLOCKED]} blocked, {c[SKIPPED]} skipped",
        "",
"What each stage does, which files to open and what a healthy run looks like: "
        "see `docs/PIPELINE.md` (the stage name links to its section).",
        "",
        "| # | Stage | Status | Time | Note |",
        "|---|-------|--------|------|------|",
    ]
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    doc_rel = os.path.relpath(os.path.join(repo, "docs", "PIPELINE.md"), pipe_dir).replace(os.sep, "/")
    numbers = {name: i for i, name in enumerate(BY_NAME, 1)}
    for r in summary["stages_in_this_folder"]:
        secs = f"{r['seconds']:.0f}s" if "seconds" in r else ""
        name = r["stage"]
        # The section number is the stage's place in the pipeline, not its place
        # in this run: a partial run must still link to the right section.
        i = numbers.get(name, 0)
        anchor = f"{doc_rel}#{i}-{name}"
        note = r.get("reason", "")
        if r.get("from_earlier_run"):
            note = (note + " " if note else "") + f"(from the run of {r['from_earlier_run']})"
        lines.append(f"| {i} | [`{name}`]({anchor}) | {r.get('status', '')} | {secs} | {note} |")
    flagged = [r for r in summary["stages_in_this_folder"] if r.get("log_problems")]
    if flagged:
        lines += ["", "## Error lines found in logs", ""]
        for r in flagged:
            lines.append(f"### `{r['stage']}` ({r['log']})")
            lines += [f"- `{p}`" for p in r["log_problems"]]
            lines.append("")
    with open(os.path.join(pipe_dir, "RUN_REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
