import asyncio
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from graphrag_sdk.ingestion.backfill import EvolutionResult
from graphrag_sdk.ingestion.structured_pipeline import StructuredIngestionResult
from ontology.sdk_comparison.continuity import (
    CONTINUITY_BENCHMARK_PATH,
    CONTINUITY_CORPUS_DIR,
    CheckpointRecorder,
    ContinuityRunner,
    _evolution_result_dict,
    _structured_result_dict,
    grade_continuity_answer,
    load_continuity_benchmark,
    render_tables_as_markdown,
    run_toolkit_agent,
)
from ontology.sdk_comparison.model_tracks import ModelTrack, Role


def test_continuity_benchmark_schema_and_corpus_ground_truth():
    questions = load_continuity_benchmark(CONTINUITY_BENCHMARK_PATH)
    assert len(questions) == 16
    by_pillar = {}
    for q in questions:
        by_pillar[q.pillar] = by_pillar.get(q.pillar, 0) + 1
    assert by_pillar == {
        "global_cypher": 5,
        "structured_join": 4,
        "evolution_lifecycle": 4,
        "agentic_toolkit": 3,
    }

    with (CONTINUITY_CORPUS_DIR / "tables/service_catalog.csv").open() as fh:
        services = list(csv.DictReader(fh))
    assert len(services) == 11
    assert sum(row["tier"] == "critical" for row in services) == 7
    pci_sev1_cost = sum(
        int(row["monthly_cost_usd"])
        for row in services
        if row["service_name"] in {"Checkout", "Billing", "Fraud"} and row["pci_in_scope"] == "true"
    )
    assert pci_sev1_cost == 45100

    with (CONTINUITY_CORPUS_DIR / "tables/datastore_inventory.csv").open() as fh:
        datastores = list(csv.DictReader(fh))
    assert len(datastores) == 11
    single_az = {row["datastore_name"] for row in datastores if row["multi_az"] == "false"}
    assert single_az == {"Notifications Queue", "Carrier Rates DB", "Risk Rules DB"}
    orders_cost = next(
        int(row["monthly_cost_usd"]) for row in datastores if row["datastore_name"] == "Orders DB"
    )
    checkout_cost = next(
        int(row["monthly_cost_usd"]) for row in services if row["service_name"] == "Checkout"
    )
    assert orders_cost + checkout_cost == 28000

    sev1_minutes = 0
    for inc_path in sorted(Path("corpus").glob("incident-*.md")):
        txt = inc_path.read_text()
        if "- Severity: SEV-1" in txt:
            dur = int(re.search(r"- Duration:\s*(\d+)\s*minutes", txt).group(1))
            sev1_minutes += dur
    assert sev1_minutes == 115


def test_render_tables_as_markdown_contains_every_row(tmp_path):
    created = render_tables_as_markdown(CONTINUITY_CORPUS_DIR / "tables", tmp_path)
    assert len(created) == 2
    svc_md = (tmp_path / "table-service-catalog.md").read_text()
    ds_md = (tmp_path / "table-datastore-inventory.md").read_text()
    assert "Checkout" in svc_md and "18500" in svc_md and "pci_in_scope=true" in svc_md
    assert "Orders DB" in ds_md and "PostgreSQL" in ds_md and "multi_az=false" in ds_md


def test_grade_continuity_answer_variants_forbidden_and_refusal():
    questions = {q.id: q for q in load_continuity_benchmark()}
    join_q = questions["cb-join-01"]
    ok = grade_continuity_answer("Checkout, Billing, and Fraud cost $45,100 per month.", join_q)
    assert ok["passed"] is True

    evo_q = questions["cb-evo-03"]
    stale = grade_continuity_answer("Checkout p99 SLO is 250 ms (previously under 400 ms).", evo_q)
    assert stale["passed"] is False
    assert "400 ms" in stale["forbidden_hits"]

    del_q = questions["cb-evo-04"]
    clean_refusal = grade_continuity_answer(
        "There is not enough information in the context about a deploy freeze.", del_q
    )
    assert clean_refusal["passed"] is True
    leaked = grade_continuity_answer("Deploys freeze in November.", del_q)
    assert leaked["passed"] is False


def test_run_toolkit_agent_bounded_loop_and_citations():
    session = Mock()
    session.call = AsyncMock(
        side_effect=[
            SimpleNamespace(
                entities=[1],
                relations=[1, 2],
                chunks=[1],
                to_llm_text=lambda: "[1] ADR-005 caused INC-003. [2] ADR-008 superseded ADR-005.",
            ),
            SimpleNamespace(
                grounded=True,
                model_dump=lambda mode="json": {"grounded": True, "cited": [1, 2]},
            ),
        ]
    )
    toolkit = Mock()
    toolkit.new_session.return_value = session

    llm = Mock()
    llm.ainvoke = AsyncMock(
        side_effect=[
            SimpleNamespace(
                content=(
                    '{"action": "retrieve", "question": "ADR-005 incident", '
                    '"paths": ["exact_names", "links"], "expand_hops": 3}'
                )
            ),
            SimpleNamespace(
                content=(
                    '{"action": "final_answer", "answer": '
                    '"ADR-005 caused INC-003 [1], superseded by ADR-008 [2]."}'
                )
            ),
        ]
    )

    res = asyncio.run(run_toolkit_agent(toolkit, llm, "Trace ADR-005"))
    assert res.grounded is True
    assert len(res.steps) == 2
    assert res.steps[0]["action"] == "retrieve"
    assert "INC-003" in res.answer


def test_structured_ingestion_uses_public_as_dict_contract():
    result = StructuredIngestionResult("service_catalog")
    result.records = 11
    result.chunks = 11
    result.incomplete_writes = ["edges 1/2"]
    serialized = _structured_result_dict(result)
    assert serialized["document_id"] == "service_catalog"
    assert serialized["records"] == 11
    assert serialized["incomplete_writes"] == ["edges 1/2"]


def test_evolution_result_uses_pinned_dataclass_fields():
    result = EvolutionResult(
        ontology=object(),
        chunks_in_scope=52,
        chunks_scanned=48,
        chunks_skipped=4,
        llm_calls=48,
        values_filled=10,
        values_skipped=38,
        elapsed_s=12.5,
    )
    serialized = _evolution_result_dict(result)
    assert serialized == {
        "chunks_in_scope": 52,
        "chunks_scanned": 48,
        "chunks_skipped": 4,
        "llm_calls": 48,
        "values_filled": 10,
        "values_skipped": 38,
        "elapsed_s": 12.5,
    }
    json.dumps(serialized)


def test_checkpoint_recorder_persists_redacted_stage_failure(tmp_path):
    recorder = CheckpointRecorder(tmp_path, "checkpoint-test", ["test-secret"])
    recorder.checkpoint("run", "started")
    with pytest.raises(RuntimeError) as caught:
        with recorder.stage(
            "ingest_document",
            arm="original_graph_continuity",
            document="ops-data-retention.md",
            counts={"position": 31, "total": 54},
        ):
            raise RuntimeError("provider failed while using test-secret")
    recorder.checkpoint("run", "failed", error=caught.value)

    current = json.loads((tmp_path / "progress.json").read_text())
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert current == events[-1]
    assert [event["phase"] for event in events] == [
        "started",
        "started",
        "failed",
        "failed",
    ]
    assert current["run_status"] == "failed"
    assert current["stage"] == "run"
    assert current["last_error"] == "RuntimeError: provider failed while using [REDACTED]"
    assert events[1]["document"] == "ops-data-retention.md"
    assert events[1]["counts"] == {"position": 31, "total": 54}
    assert not (tmp_path / "progress.json.tmp").exists()
    assert "test-secret" not in (tmp_path / "progress.jsonl").read_text()
    assert not {"prompt", "query", "answer"} & set(current)


def test_run_failure_persists_checkpoint_and_usage(tmp_path):
    runner = ContinuityRunner.__new__(ContinuityRunner)
    runner.report_dir = tmp_path
    runner.progress = CheckpointRecorder(tmp_path, "failed-run", ["private-key"])
    runner.questions = [object()] * 16
    runner.track = ModelTrack.LOCAL_OPENAI
    runner.config = SimpleNamespace(api_model="test-model")
    runner.rows = []
    ledger = Mock()
    ledger.events = []
    ledger.snapshot.return_value = {"attempts": 0}
    runner._sdk_llms = Mock(return_value={Role.EXTRACTION: SimpleNamespace(ledger=ledger)})
    runner._run_original_arm = Mock(side_effect=RuntimeError("failed with private-key"))

    with pytest.raises(RuntimeError, match="private-key"):
        asyncio.run(runner.run())

    current = json.loads((tmp_path / "progress.json").read_text())
    assert current["run_status"] == "failed"
    assert current["last_error"] == "RuntimeError: failed with [REDACTED]"
    assert (tmp_path / "usage.jsonl").read_text() == ""
    ledger.snapshot.assert_called_once_with()


def test_run_toolkit_agent_allows_five_retrieve_hops_by_default():
    session = Mock()
    retrieve_result = SimpleNamespace(
        entities=[1],
        relations=[1],
        chunks=[1],
        to_llm_text=lambda: "[1] hop evidence",
    )
    session.call = AsyncMock(
        side_effect=[
            retrieve_result,
            retrieve_result,
            retrieve_result,
            retrieve_result,
            retrieve_result,
            SimpleNamespace(
                grounded=True,
                model_dump=lambda mode="json": {"grounded": True, "cited": [1]},
            ),
        ]
    )
    toolkit = Mock()
    toolkit.new_session.return_value = session

    llm = Mock()
    llm.ainvoke = AsyncMock(
        side_effect=[
            SimpleNamespace(content=f'{{"action": "retrieve", "question": "hop {i}"}}')
            for i in range(1, 6)
        ]
        + [SimpleNamespace(content='{"action": "final_answer", "answer": "Complete chain [1]."}')]
    )

    res = asyncio.run(run_toolkit_agent(toolkit, llm, "Trace 5 hops"))
    assert res.grounded is True
    assert len(res.steps) == 6
    assert [step["action"] for step in res.steps] == [
        "retrieve",
        "retrieve",
        "retrieve",
        "retrieve",
        "retrieve",
        "final_answer",
    ]
    assert res.answer == "Complete chain [1]."


def test_sdk_arm_ingests_structured_tables_before_prose(tmp_path, monkeypatch):
    import ontology.sdk_comparison.continuity as continuity_mod
    from ontology.config import Settings

    ingest_order: list[str] = []

    class FakeRag:
        def __init__(self, **kwargs):
            self.llm = kwargs.get("llm")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def ingest(self, source, **kwargs):
            ingest_order.append(Path(source).name)
            if source.endswith(".csv"):
                res = StructuredIngestionResult(Path(source).stem)
                res.records = 1
                res.chunks = 1
                return res
            return SimpleNamespace(model_dump=lambda mode="json": {"source": source})

        async def finalize(self, **kwargs):
            return SimpleNamespace(model_dump=lambda mode="json": {"merged": 0})

        async def add_attribute(self, owner, attr, **kwargs):
            return EvolutionResult(
                ontology=object(),
                chunks_in_scope=1,
                chunks_scanned=0 if kwargs.get("dry_run") else 1,
                chunks_skipped=0,
                llm_calls=0 if kwargs.get("dry_run") else 1,
                values_filled=0 if kwargs.get("dry_run") else 1,
                values_skipped=0,
                elapsed_s=0.1,
            )

        async def completion(self, question, **kwargs):
            return SimpleNamespace(answer="ok", retriever_result=None)

        async def apply_changes(self, **kwargs):
            return SimpleNamespace(model_dump=lambda mode="json": {"applied": True})

        async def query(self, cypher, params=None):
            return [[0]]

    class FakeToolkit:
        def __init__(self, rag, read_only=True):
            pass

    fake_agent_res = SimpleNamespace(
        answer="ok", steps=[], citation_check={"grounded": True}, grounded=True
    )
    monkeypatch.setattr(continuity_mod, "GraphRAG", FakeRag)
    monkeypatch.setattr(continuity_mod, "GraphExtraction", lambda **kwargs: object())
    monkeypatch.setattr(continuity_mod, "GraphRAGToolkit", FakeToolkit)
    monkeypatch.setattr(continuity_mod, "run_toolkit_agent", AsyncMock(return_value=fake_agent_res))
    doc_a = tmp_path / "doc-a.md"
    doc_a.write_text("# Doc A\nCheckout service.\n", encoding="utf-8")
    monkeypatch.setattr(continuity_mod, "iter_documents", lambda _dir: [doc_a])

    runner = ContinuityRunner.__new__(ContinuityRunner)
    runner.settings = Settings(_env_file=None)
    runner.track = ModelTrack.LOCAL_OPENAI
    runner.config = SimpleNamespace(api_model="test-model", max_concurrency=1)
    runner.judge_mode = "ontology_norm"
    runner.with_cold_start_discovery = False
    runner.sdk_graph = "test_graph"
    runner.sdk_embedder = object()
    runner.questions = []
    runner.rows = []
    runner.report_dir = tmp_path / "report"
    runner.report_dir.mkdir()
    runner.progress = CheckpointRecorder(runner.report_dir, "order-test", [])
    runner._make_judge = lambda _llm: object()

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    sdk_llms = {role: object() for role in Role}
    asyncio.run(runner._run_sdk_arm(work_dir, sdk_llms))

    assert ingest_order[:3] == [
        "service_catalog.csv",
        "datastore_inventory.csv",
        "doc-a.md",
    ]
