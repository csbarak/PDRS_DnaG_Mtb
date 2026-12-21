"""
Optional first stage: export one array from MongoDB to a GenePix-compatible file.

The lab keeps every scanned spot of every array in MongoDB (one document per
spot; see `scripts/import_data_to_db.py`). That database is convenient for
asking questions across organisms, gains and replicates, but the pipeline must
stay reproducible, so no stage reads from it directly: a result that depends on
the state of a live database cannot be regenerated later.

This stage is the bridge. It runs one query, writes the answer to a file in the
GenePix (.gpr) tab-separated layout that `qc` already knows how to read, and
records what it pulled: the query, the server, the document count and the SHA-256
of the file it wrote. Everything after it reads that file, exactly as it reads a
file copied from the scanner.

The stage runs only for a primase whose profile has a `source.mongo` section,
and it never runs without one. Credentials are read from an environment
variable that the profile names; they are never written to the profile, to the
report or to the log.

    export PRIMASE_MONGO_URI='mongodb://user:password@host:27017'
    python run_pipeline.py --primase MT --stages db_export qc split
"""
import datetime
import hashlib
import json
import os
import re
from typing import Any, Dict, Optional

import pandas as pd

# Columns `src/preprocessing/Pbm_preprocessing_pipeline.py` reads, in GenePix order.
# Anything else the documents carry is written after these, so the file stays a
# faithful copy of the array rather than only the part we happen to use today.
GPR_LEADING_COLUMNS = ["Block", "Column", "Row", "Name", "ID", "X", "Y", "Dia.",
                       "F488 Median", "F488 Mean", "F488 SD", "F488 CV",
                       "B488", "B488 Median", "B488 Mean", "B488 SD", "B488 CV",
                       "F488 Median - B488", "F488 Mean - B488"]

# Spots the array carries for quality control. The QC stage needs them for the
# corner, control and saturation checks.
CONTROL_IDS = ("GE_BrightCorner", "DarkCorner")


class ExportError(Exception):
    """The export cannot be done; the stage fails and says why."""


def sanitize_uri(uri: str) -> str:
    """The connection string without its credentials, safe to print and store."""
    return re.sub(r"://[^@/]*@", "://", uri or "")


def _connect(mongo: Dict[str, Any]):
    """Return (collection, sanitized_uri, client). Credentials come from the environment."""
    try:
        import pymongo
    except ImportError as exc:
        raise ExportError(
            "pymongo is not installed. It is an optional dependency, needed only for this stage: "
            "pip install pymongo"
        ) from exc

    env_name = mongo.get("uri_env", "PRIMASE_MONGO_URI")
    uri = os.environ.get(env_name)
    if not uri:
        raise ExportError(
            f"environment variable {env_name} is not set. Put the connection string there "
            f"(it must not be written into the profile): export {env_name}='mongodb://user:pass@host:27017'"
        )
    client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=int(mongo.get("timeout_ms", 10000)))
    collection = client.get_database(mongo["database"]).get_collection(mongo["collection"])
    return collection, sanitize_uri(uri), client


def _documents_to_frame(documents) -> pd.DataFrame:
    rows = []
    for doc in documents:
        row = {k: v for k, v in doc.items() if k not in ("_id", "SequenceFeatures")}
        features = doc.get("SequenceFeatures") or {}
        for key, value in features.items():
            row[f"SequenceFeature_{key}"] = value
        rows.append(row)
    if not rows:
        raise ExportError("the query returned no documents; check the `query` block in the profile")
    df = pd.DataFrame(rows)
    ordered = [c for c in GPR_LEADING_COLUMNS if c in df.columns]
    return df[ordered + [c for c in df.columns if c not in ordered]]


def write_gpr(df: pd.DataFrame, path: str, provenance: Dict[str, Any]) -> str:
    """Write the frame in the GenePix layout `load_gpr_file` reads. Returns the SHA-256."""
    missing = [c for c in ("ID", "F488 Median", "F488 Median - B488") if c not in df.columns]
    if missing:
        raise ExportError(f"the documents have no {', '.join(missing)} column; this is not array scan data")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # The preamble must not contain both "Block" and "Column" on one line: that is
    # how the reader finds the header row.
    safe = {}
    for key, value in provenance.items():
        # A preamble line holding both words would be mistaken for the header row.
        if "Block" in str(value) and "Column" in str(value):
            value = "see db_export_report.json"
        safe[key] = value
    preamble = [
        "ATF\t1.0",
        f"{len(safe) + 2}\t{len(df.columns)}",
        '"Type=GenePix Results 3"',
        '"ExportedBy=primase pipeline src/pipeline/db_export.py"',
    ] + [f'"{k}={v}"' for k, v in safe.items()]
    assert not any("Block" in line and "Column" in line for line in preamble)
    with open(path, "w", encoding="latin1", newline="") as fh:
        fh.write("\n".join(preamble) + "\n")
        fh.write("\t".join(f'"{c}"' for c in df.columns) + "\n")
        df.to_csv(fh, sep="\t", header=False, index=False, lineterminator="\n")
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(profile: Dict[str, Any], out_path: str, collection=None) -> Dict[str, Any]:
    """Run the query and write the file. `collection` is injected by the tests.

    Returns the report written next to the file.
    """
    mongo = ((profile.get("source") or {}).get("mongo")) or {}
    for key in ("database", "collection"):
        if not mongo.get(key):
            raise ExportError(f"the profile's source.mongo block has no '{key}'")
    query = mongo.get("query") or {}
    if not query:
        raise ExportError("the profile's source.mongo block has no 'query'; refusing to export a whole collection")

    client = None
    if collection is None:
        collection, host, client = _connect(mongo)
    else:
        host = "injected collection (test)"

    try:
        print(f"MongoDB export: {host} -> {mongo['database']}.{mongo['collection']}")
        print(f"  query: {json.dumps(query, default=str)}")
        df = _documents_to_frame(collection.find(query))
    finally:
        if client is not None:
            client.close()

    has_controls = bool(df["ID"].isin(CONTROL_IDS).any())
    provenance = {
        "SourceDatabase": f"{mongo['database']}.{mongo['collection']}",
        "SourceHost": host,
        "Query": json.dumps(query, default=str),
        "ExportedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    digest = write_gpr(df, out_path, provenance)

    report = {
        "step": "db_export",
        "primase": profile.get("primase"),
        "host": host,
        "database": mongo["database"],
        "collection": mongo["collection"],
        "query": query,
        "n_documents": int(len(df)),
        "n_columns": int(len(df.columns)),
        "distinct_values": {
            field: sorted({str(v) for v in df[field].dropna().unique()})[:10]
            for field in ("Organism", "PMTGain") if field in df.columns
        },
        "control_spots_present": has_controls,
        "output": out_path,
        "sha256": digest,
        "exported_at": provenance["ExportedAt"],
    }
    print(f"  {len(df):,} documents -> {out_path}")
    print(f"  sha256 {digest}")
    if not has_controls:
        # scripts/import_data_to_db.py keeps only spots whose Name is empty, which
        # drops every control spot. QC can filter and normalise without them, but
        # its corner, control and saturation checks have nothing to check.
        print("NOT VERIFIED: the exported array has no control spots "
              f"({', '.join(CONTROL_IDS)}), so the QC control checks cannot run on it. "
              "Re-import with scripts/import_data_to_db.py --with-controls to store them.")
    return report


def run_db_export(profile: Dict[str, Any], work_dir: str) -> int:
    """Stage entry point. Returns an exit code."""
    mongo = ((profile.get("source") or {}).get("mongo")) or {}
    out_path = os.path.join(work_dir, mongo.get("output") or
                            f"from_db/{profile.get('dataset', 'array')}.gpr")
    report_path = os.path.join(work_dir, "db_export_report.json")
    try:
        report = export(profile, out_path)
    except ExportError as exc:
        print(f"ERROR: MongoDB export failed: {exc}")
        return 1
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    print(f"Report written: {report_path}")
    return 0


def exported_gpr(profile: Dict[str, Any], work_dir: str) -> Optional[str]:
    """The file a previous `db_export` wrote for this primase, if it is there."""
    mongo = ((profile.get("source") or {}).get("mongo")) or {}
    if not mongo:
        return None
    path = os.path.join(work_dir, mongo.get("output") or
                        f"from_db/{profile.get('dataset', 'array')}.gpr")
    return path if os.path.exists(path) else None
