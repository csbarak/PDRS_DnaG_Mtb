"""
What a results folder already holds, so a run can carry on instead of starting over.

A full run takes hours, and most of the time only part of it needs redoing: a
stage was added, one failed, or the long ones were left for the night. This
module answers two questions about a results folder, and `run_pipeline.py` uses
the answers for `--status` and `--resume`.

    Has this stage already been done here?
        Both the folder's report says it finished and its declared output files
        are on disk. The report alone is not enough, because files get deleted
        by hand; the files alone are not enough, because a stage that failed
        half way can leave some of them behind.

    Was it done against the data that is here now?
        Every run records the SHA-256 of the three split files it ran against.
        A stage whose recorded hashes differ from the split on disk now was
        computed from different data, whatever its timestamps say. This is
        deliberately content and not modification time: checking out a branch,
        copying a folder or opening a file changes mtimes without changing a
        single number, and a staleness warning that cries wolf is worse than
        none, because it teaches the reader to ignore it.

Nothing here reruns anything or deletes anything. It reports, and the person
decides.
"""
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from src.pipeline.stages import BY_NAME

DONE_STATUSES = ("OK", "OK_WITH_WARNINGS")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_fingerprint(profile: Dict[str, Any]) -> Dict[str, str]:
    """SHA-256 of each split file this primase is running on, by part name."""
    from src.pipeline.profiles import split_paths

    out = {}
    for part, path in (split_paths(profile) or {}).items():
        # The test split is sealed: its hash is read, never its contents.
        if path and os.path.exists(path):
            out[part] = _sha256(path)
    return out


def _report_rows(pipe_dir: str) -> Dict[str, Dict[str, Any]]:
    path = os.path.join(pipe_dir, "run_report.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            report = json.load(fh)
    except (ValueError, OSError):
        return {}
    rows = report.get("stages_in_this_folder") or report.get("stages") or []
    return {r["stage"]: r for r in rows if r.get("stage")}


def folder_state(profile: Dict[str, Any], base: str, pipe_dir: str,
                 outputs_state, inputs: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """One row per pipeline stage describing what this folder holds for it.

    `outputs_state` is the runner's own output check, passed in so there is one
    definition of "the files a stage must write" and not two.
    """
    reported = _report_rows(pipe_dir)
    current = split_fingerprint(profile)
    rows = []
    for i, name in enumerate(BY_NAME, 1):
        row = reported.get(name) or {}
        state = outputs_state(BY_NAME[name], base, None, inputs)
        status = row.get("status", "")
        outputs_ok = not state["missing"]
        was = row.get("split_sha") or {}
        rows.append({
            "number": i,
            "stage": name,
            "status": status,
            "seconds": row.get("seconds"),
            "when": row.get("from_earlier_run") or row.get("started"),
            "reason": row.get("reason", ""),
            "outputs_ok": outputs_ok,
            "missing": state["missing"],
            "done": status in DONE_STATUSES and outputs_ok,
            # Only a stage that actually finished can be stale; and only if it
            # recorded what it ran against, which runs before this feature did not.
            "stale_split": bool(status in DONE_STATUSES and was and current and was != current),
        })
    return rows


def describe(rows: List[Dict[str, Any]], base: str) -> str:
    """The `--status` table: what is done, what is missing, what is out of date."""
    lines = [f"Results folder: {base}", ""]
    width = max(len(r["stage"]) for r in rows)
    for r in rows:
        if r["done"]:
            mark, note = "done   ", ""
            if r["seconds"]:
                note = f"{r['seconds'] / 60:.1f} min"
            if r["stale_split"]:
                mark, note = "STALE  ", "ran against a different split"
        elif r["status"] == "SKIPPED":
            mark, note = "skipped", r["reason"]
        elif r["status"] in ("FAILED", "BLOCKED"):
            mark, note = r["status"].lower() + " " * (7 - len(r["status"])), r["reason"]
        elif r["status"] in DONE_STATUSES and not r["outputs_ok"]:
            mark, note = "PARTIAL", f"reported {r['status']} but missing {r['missing'][0]}"
        else:
            mark, note = "to do  ", ""
        lines.append(f"  {r['number']:>2}. {r['stage']:<{width}}  {mark}  {note}")

    done = sum(1 for r in rows if r["done"] and not r["stale_split"])
    stale = [r["stage"] for r in rows if r["stale_split"]]
    todo = [r for r in rows if not r["done"] and r["status"] != "SKIPPED"]
    lines += ["", f"{done} done, {len(todo)} to do, {len(stale)} out of date, "
                  f"{sum(1 for r in rows if r['status'] == 'SKIPPED')} skipped by configuration"]
    if stale:
        lines += [
            "",
            "Out of date: these finished against a different split from the one in place now,",
            "so their numbers come from different data. To recompute them:",
            f"    --resume --redo {' '.join(stale)}",
            "or `--redo-downstream`, which does the same for every stage above.",
        ]
    if todo:
        lines += ["", "To carry on where this folder left off:", "    --resume"]
    return "\n".join(lines)
