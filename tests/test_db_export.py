"""
The MongoDB export stage, tested without a MongoDB server.

`export()` takes the collection object, so these tests hand it a list of
documents shaped like the ones `scripts/import_data_to_db.py` writes. What is
checked is the part that matters: that the file it produces is one the QC stage
can read, and that credentials never reach the report or the file.
"""
import json
import os

import pandas as pd
import pytest

from src.pipeline.db_export import (CONTROL_IDS, ExportError, export, run_db_export,
                                    sanitize_uri, write_gpr)
from src.preprocessing.Pbm_preprocessing_pipeline import load_gpr_file


class FakeCollection:
    """Stands in for a pymongo collection: find(query) over documents held in memory."""

    def __init__(self, documents):
        self.documents = documents
        self.queries = []

    def find(self, query):
        self.queries.append(query)
        return [d for d in self.documents
                if all(d.get(k) == v for k, v in query.items())]


def spot(probe_id, column, row, signal, organism="Mt", gain=500, name=None):
    doc = {"_id": f"oid-{probe_id}-{column}-{row}", "Block": 1, "Column": column, "Row": row,
           "ID": probe_id, "X": column * 10, "Y": row * 10, "Dia.": 50,
           "F488 Median": signal, "F488 Mean": signal + 1, "B488 Median": 100,
           "F488 Median - B488": signal - 100,
           "Organism": organism, "PMTGain": gain, "Sequence": "ACGT" * 15}
    if name is not None:
        doc["Name"] = name
    if probe_id.count("_") >= 3:
        doc["SequenceFeatures"] = {"Target": probe_id[:3], "Flanks": "AC", "Variant": 1, "Replica": 1}
        doc["SequenceID"] = probe_id.rsplit("_", 1)[0]
    return doc


def documents(with_controls=True, organism="Mt", gain=500):
    docs = [spot(f"ACG_AC_{i}_Rep1", i, 1, 1000 + i * 10, organism, gain) for i in range(1, 9)]
    if with_controls:
        docs += [spot("GE_BrightCorner", 20, 1, 60000, organism, gain, name="GE_BrightCorner"),
                 spot("DarkCorner", 21, 1, 120, organism, gain, name="DarkCorner")]
    # a second array in the same collection, which the query must leave out
    docs += [spot(f"ACG_AC_{i}_Rep1", i, 1, 50, "Sa", 700) for i in range(1, 4)]
    return docs


def profile(tmp_path, **mongo):
    block = {"database": "primases", "collection": "docks",
             "query": {"Organism": "Mt", "PMTGain": 500},
             "output": "from_db/test.gpr"}
    block.update(mongo)
    return {"primase": "MT", "dataset": "primase_MT_500", "source": {"mongo": block}}


def test_export_writes_a_file_the_qc_stage_can_read(tmp_path):
    out = os.path.join(tmp_path, "from_db", "test.gpr")
    report = export(profile(tmp_path), out, collection=FakeCollection(documents()))

    assert report["n_documents"] == 10, "only the queried array, not the whole collection"
    assert report["control_spots_present"] is True
    assert os.path.exists(out)

    # the real reader of the real QC stage, unchanged
    df = load_gpr_file(out)
    assert list(df.columns) == ["ID", "F488 Median", "F488 Median - B488"]
    assert len(df) == 10
    assert set(CONTROL_IDS) <= set(df["ID"])
    assert df.loc[df["ID"] == "GE_BrightCorner", "F488 Median"].iloc[0] == 60000


def test_defect_filtering_still_works_on_the_export(tmp_path):
    out = os.path.join(tmp_path, "e.gpr")
    export(profile(tmp_path), out, collection=FakeCollection(documents()))
    kept = load_gpr_file(out, defect_coords={(1, 1), (2, 1)})
    assert len(kept) == 8, "two spots named by (column, row) are dropped"


def test_the_query_selects_one_array(tmp_path):
    collection = FakeCollection(documents())
    export(profile(tmp_path), os.path.join(tmp_path, "e.gpr"), collection=collection)
    assert collection.queries == [{"Organism": "Mt", "PMTGain": 500}]


def test_missing_control_spots_are_reported(tmp_path, capsys):
    out = os.path.join(tmp_path, "e.gpr")
    report = export(profile(tmp_path), out, collection=FakeCollection(documents(with_controls=False)))
    assert report["control_spots_present"] is False
    assert "NOT VERIFIED" in capsys.readouterr().out, "the runner flags the stage on this line"


def test_a_query_that_matches_nothing_is_an_error(tmp_path):
    p = profile(tmp_path, query={"Organism": "Nothing", "PMTGain": 1})
    with pytest.raises(ExportError, match="no documents"):
        export(p, os.path.join(tmp_path, "e.gpr"), collection=FakeCollection(documents()))


def test_a_profile_without_a_query_is_refused(tmp_path):
    p = profile(tmp_path)
    p["source"]["mongo"].pop("query")
    with pytest.raises(ExportError, match="refusing to export a whole collection"):
        export(p, os.path.join(tmp_path, "e.gpr"), collection=FakeCollection(documents()))
    assert not os.path.exists(os.path.join(tmp_path, "e.gpr"))


def test_documents_without_signal_columns_are_refused(tmp_path):
    docs = [{"_id": "x", "ID": "ACG_AC_1_Rep1", "Sequence": "ACGT", "Organism": "Mt", "PMTGain": 500}]
    with pytest.raises(ExportError, match="not array scan data"):
        export(profile(tmp_path), os.path.join(tmp_path, "e.gpr"), collection=FakeCollection(docs))


def test_credentials_never_reach_the_report_or_the_file(tmp_path):
    secret = "s3cr3t-password"
    uri = f"mongodb://labuser:{secret}@mongo.example.org:27017/?authSource=admin"
    assert secret not in sanitize_uri(uri)
    assert "labuser" not in sanitize_uri(uri)
    assert sanitize_uri(uri) == "mongodb://mongo.example.org:27017/?authSource=admin"

    out = os.path.join(tmp_path, "from_db", "test.gpr")
    work = str(tmp_path)
    p = profile(tmp_path)
    # run_db_export writes the report; the host string is the sanitized one
    import src.pipeline.db_export as mod
    original = mod.export
    mod.export = lambda prof, path, collection=None: original(
        prof, path, collection=FakeCollection(documents()))
    try:
        assert run_db_export(p, work) == 0
    finally:
        mod.export = original
    text = open(os.path.join(work, "db_export_report.json"), encoding="utf-8").read()
    assert secret not in text and "labuser" not in text
    assert secret not in open(out, encoding="latin1").read()
    report = json.loads(text)
    assert report["sha256"] and report["n_documents"] == 10


def test_missing_pymongo_fails_the_stage_with_a_clear_message(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_pymongo(name, *args, **kwargs):
        if name == "pymongo":
            raise ImportError("No module named 'pymongo'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pymongo)
    code = run_db_export(profile(tmp_path), str(tmp_path))
    assert code == 1, "the stage fails rather than carrying on without the data"


def test_unset_environment_variable_fails_the_stage(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pymongo")
    monkeypatch.delenv("PRIMASE_MONGO_URI", raising=False)
    assert run_db_export(profile(tmp_path), str(tmp_path)) == 1
    assert "PRIMASE_MONGO_URI" in capsys.readouterr().out


def test_written_file_keeps_every_column_the_documents_carry(tmp_path):
    out = os.path.join(tmp_path, "e.gpr")
    export(profile(tmp_path), out, collection=FakeCollection(documents()))
    lines = open(out, encoding="latin1").readlines()
    index = next(i for i, l in enumerate(lines) if "Block" in l and "Column" in l)
    header = lines[index].strip().replace('"', "").split("\t")
    assert header[:5] == ["Block", "Column", "Row", "Name", "ID"], "GenePix column order"
    assert "Sequence" in header and "SequenceFeature_Target" in header
    assert "_id" not in header, "the MongoDB identifier is not part of the array data"


def test_the_preamble_does_not_hide_the_header_row(tmp_path):
    """load_gpr_file finds the header by the first line holding both words."""
    df = pd.DataFrame({"Block": [1], "Column": [1], "Row": [1], "ID": ["x"],
                       "F488 Median": [10], "F488 Median - B488": [5]})
    out = os.path.join(tmp_path, "e.gpr")
    write_gpr(df, out, {"Query": '{"Block": 1, "Column": 2}', "ExportedAt": "2026-12-21T00:00:00+00:00"})
    lines = open(out, encoding="latin1").readlines()
    header_index = next(i for i, l in enumerate(lines) if "Block" in l and "Column" in l)
    assert lines[header_index].startswith('"Block"'), "the provenance lines must not look like the header"
    assert "see db_export_report.json" in "".join(lines[:header_index]), "the query is kept, in the report"
    assert "2026-12-21" in "".join(lines[:header_index]), "harmless provenance stays in the file"


# ---------------------------------------------------------------------------
# scripts/import_data_to_db.py, the other direction. These need the raw array,
# which is not in git, and a stub in place of pymongo, which is not a dependency.
# ---------------------------------------------------------------------------
GPR = ("data/MT_gpr_files/"
       "20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_1-4- Mt.gpr")
SEQUENCE_LIST = ("data/me and Shankar Data from weitzman/258773010001/Agilent_data/"
                 "087730_1755763858190/SequenceList/087730_D_SequenceList_20250429.txt")


def _import_module_with_stub_pymongo(monkeypatch, inserted):
    import sys
    import types

    class StubCollection:
        def insert_one(self, record):
            inserted.append(record)

    class StubClient:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_database(self, _name):
            return self

        def get_collection(self, _name):
            return StubCollection()

    stub = types.ModuleType("pymongo")
    stub.MongoClient = lambda *a, **k: StubClient()
    monkeypatch.setitem(sys.modules, "pymongo", stub)
    monkeypatch.setitem(sys.modules, "tqdm", _stub_tqdm())
    import importlib.util
    spec = importlib.util.spec_from_file_location("import_data_to_db",
                                                  os.path.join("scripts", "import_data_to_db.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stub_tqdm():
    import types
    stub = types.ModuleType("tqdm")
    stub.tqdm = lambda iterable, **kw: iterable
    return stub


@pytest.mark.skipif(not os.path.exists(GPR) or not os.path.exists(SEQUENCE_LIST),
                    reason="raw array file is not in git")
def test_importer_stores_target_probes_and_optionally_controls(monkeypatch):
    targets = []
    module = _import_module_with_stub_pymongo(monkeypatch, targets)
    module.main(GPR, sequence_list=SEQUENCE_LIST)
    assert targets, "target probes were stored"
    assert all("Name" not in r for r in targets), "a target probe has no Name"
    assert not any(r["ID"] in CONTROL_IDS for r in targets), "controls are left out by default"
    assert all(r.get("Organism") == "Mt" and r.get("Sequence") for r in targets)

    both = []
    module = _import_module_with_stub_pymongo(monkeypatch, both)
    module.main(GPR, with_controls=True, sequence_list=SEQUENCE_LIST)
    controls = [r for r in both if r.get("IsControl")]
    assert len(both) > len(targets), "--with-controls stores strictly more"
    assert {r["ID"] for r in controls} >= set(CONTROL_IDS)
    corners = [r for r in controls if r["ID"] in CONTROL_IDS]
    assert corners and all(r.get("Name") == r["ID"] for r in corners), \
        "the corner spots QC checks keep their Name"
    # The rest are spots with an empty Name whose ID is not in the Agilent list
    # (probes of another design). They are stored, but they are not targets.
    assert any("Name" not in r for r in controls)


@pytest.mark.skipif(not os.path.exists(GPR) or not os.path.exists(SEQUENCE_LIST),
                    reason="raw array file is not in git")
def test_exported_array_round_trips_through_the_importer(monkeypatch, tmp_path):
    """Import the real array, export it again, and read it with the QC loader."""
    stored = []
    module = _import_module_with_stub_pymongo(monkeypatch, stored)
    module.main(GPR, with_controls=True, sequence_list=SEQUENCE_LIST)
    for record in stored:
        record["PMTGain"] = 500

    out = os.path.join(tmp_path, "round_trip.gpr")
    report = export(profile(tmp_path), out, collection=FakeCollection(stored))
    assert report["control_spots_present"] is True

    exported = load_gpr_file(out)
    original = load_gpr_file(GPR)
    assert len(exported) == len(stored)
    common = set(exported["ID"]) & set(original["ID"])
    assert len(common) > 1000, "the same probes come back out"
    a = exported[exported["ID"].isin(common)].groupby("ID")["F488 Median"].median()
    b = original[original["ID"].isin(common)].groupby("ID")["F488 Median"].median()
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index(), check_names=False)
