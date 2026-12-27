"""
Primase profiles.

A profile (config/primases/<NAME>.yaml) names the data one primase uses. This
module loads it and writes the *effective config*: the analysis YAML the flows
already understand, with the profile's paths and overrides merged in. Flows are
then run against that file, so one `--primase` argument selects everything.
"""
import copy
import os
from typing import Any, Dict, List, Optional

import yaml

PROFILE_DIR = os.path.join("config", "primases")


class ProfileError(Exception):
    """A profile is missing, malformed, or points at files that do not exist."""


# Keys whose value is a filesystem path. Only these are expanded, so a sequence,
# a motif or any other string that happens to contain "$" is left alone.
_PATH_KEYS = frozenset((
    # the raw instrument data, which is what usually lives outside the repository
    "gpr_file", "sequence_map", "input_folder",
    # configuration and reference artifacts
    "analysis_config", "file", "reference_qc_csv",
    # bench inputs
    "experimental_csv", "candidates_csv", "gel_densitometry_csv",
    # splits and optional inputs
    "data_path", "val_data_path", "test_data_path", "genome_fasta", "output_base",
))


def _expand_paths(node, key=None):
    """
    Expand ``$VAR``, ``${VAR}`` and ``~`` in the profile's path values.

    Raw arrays are large and are deliberately kept outside the repository, often on
    another disk. Without this, pointing a profile at them means editing a tracked
    configuration file and committing a machine-specific absolute path. With it, the
    profile can say ``${PRIMASE_RAW_DIR}/MT_gpr_files/...`` and the path is resolved
    per machine.

    A value with no variable and no ``~`` expands to itself, so profiles that spell
    out a relative path keep working unchanged. An undefined variable is left as
    written rather than silently becoming an empty path, so the stage that needs the
    file reports the unexpanded name instead of looking in the filesystem root.
    """
    if isinstance(node, dict):
        return {k: _expand_paths(v, k) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand_paths(v, key) for v in node]
    if isinstance(node, str) and key in _PATH_KEYS:
        return os.path.expanduser(os.path.expandvars(node))
    return node


def available_profiles() -> List[str]:
    if not os.path.isdir(PROFILE_DIR):
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(PROFILE_DIR) if f.endswith(".yaml"))


def profile_path(primase: str) -> str:
    return os.path.join(PROFILE_DIR, f"{primase}.yaml")


def load_profile(primase: str) -> Dict[str, Any]:
    path = profile_path(primase)
    if not os.path.exists(path):
        raise ProfileError(
            f"No profile for primase '{primase}' at {path}. "
            f"Available: {', '.join(available_profiles()) or '(none)'}. "
            f"Copy an existing profile and edit the paths to add a new primase."
        )
    with open(path, "r", encoding="utf-8") as fh:
        profile = yaml.safe_load(fh) or {}
    profile = _expand_paths(profile)
    for key in ("primase", "analysis_config", "dataset"):
        if not profile.get(key):
            raise ProfileError(f"{path}: required key '{key}' is missing")
    if not os.path.exists(profile["analysis_config"]):
        raise ProfileError(f"{path}: analysis_config not found: {profile['analysis_config']}")
    profile.setdefault("preprocessing", {})
    profile.setdefault("inputs", {})
    profile.setdefault("overrides", {})
    profile.setdefault("skip_stages", [])
    profile["_path"] = path
    return profile


def split_paths(profile: Dict[str, Any], data_dir: str = "data") -> Dict[str, str]:
    ds = profile["dataset"]
    return {part: os.path.join(data_dir, f"{ds}_{part}_data.csv") for part in ("train", "val", "test")}


def run_tag(profile: Dict[str, Any]) -> str:
    """Results sub-folder name. Matches SequenceAnalysisManager._derive_run_tag,
    which uses the file stem of data_path, so existing result folders keep their names."""
    return f"{profile['dataset']}_train_data"


def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def build_effective_config(profile: Dict[str, Any], results_dir: str) -> Dict[str, Any]:
    """Analysis config + profile paths + profile overrides."""
    with open(profile["analysis_config"], "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    paths = split_paths(profile)
    cfg["data_path"] = paths["train"]
    cfg["val_data_path"] = paths["val"]
    cfg["test_data_path"] = paths["test"]
    cfg["results_path"] = results_dir
    inputs = profile.get("inputs") or {}
    if inputs.get("experimental_csv"):
        cfg["experimental_data_path"] = inputs["experimental_csv"]
    # Bench files that flows read from the config (no CLI argument exists for them).
    for key in ("gel_densitometry_csv", "gel_panel_image"):
        if inputs.get(key):
            cfg[key] = inputs[key]
    cfg = _deep_merge(cfg, profile.get("overrides") or {})
    # Deliberately NOT setting primase_name / run_tag / dataset_name: those keys
    # would rename the results folder away from results/<dataset>_train_data.
    return cfg


def write_effective_config(profile: Dict[str, Any], results_dir: str) -> str:
    cfg = build_effective_config(profile, results_dir)
    out_dir = os.path.join(results_dir, run_tag(profile), "_pipeline")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "effective_config.yaml")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(f"# Generated by run_pipeline.py from {profile['_path']} + {profile['analysis_config']}\n")
        fh.write("# Do not edit: change the profile or the analysis config instead.\n")
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    return out_path


def dotted_get(cfg: Dict[str, Any], dotted: str) -> Optional[Any]:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node
