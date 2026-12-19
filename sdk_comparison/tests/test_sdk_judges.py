import asyncio
from types import SimpleNamespace

from ontology.sdk_comparison.judges import OntologyNormalizedJudge, SpellingJudge


def candidate_set(names, labels_list=None):
    if labels_list is None:
        labels_list = [[] for _ in names]
    return SimpleNamespace(
        entities=[
            SimpleNamespace(name=name, labels=labels)
            for name, labels in zip(names, labels_list, strict=True)
        ]
    )


def test_spelling_judge_does_not_merge_hard_negatives():
    judge = SpellingJudge()
    verdicts = asyncio.run(
        judge.judge([candidate_set(["Search", "Search Index", "Search Indexer"])])
    )
    assert verdicts[0].groups == []
    assert judge.usage() == {"llm_calls": 0, "llm_failed": 0}


def test_spelling_judge_groups_only_identical_casefolded_names():
    judge = SpellingJudge()
    verdicts = asyncio.run(judge.judge([candidate_set(["Payments", "payments", "Payments team"])]))
    assert [group.members for group in verdicts[0].groups] == [[0, 1]]


def test_ontology_normalized_judge_merges_surface_variants_and_blocks_disjoint_labels():
    judge = OntologyNormalizedJudge()
    verdicts = asyncio.run(
        judge.judge(
            [
                candidate_set(
                    ["Checkout", "Checkout service", "The Growth team", "Growth team"],
                    [["Service"], ["Service"], ["Team"], ["Team"]],
                ),
                candidate_set(
                    ["Session Cache", "Session Cache", "Sessions Redis", "INC-001", "ADR-001"],
                    [["Component"], ["Service"], ["Datastore"], ["Incident"], ["Decision"]],
                ),
                candidate_set(
                    ["Search", "Search Index", "Search Indexer", "Fraud", "Fraud Scorer"],
                    [["Service"], ["Datastore"], ["Component"], ["Service"], ["Component"]],
                ),
            ]
        )
    )
    assert [(g.members, g.name) for g in verdicts[0].groups] == [
        ([0, 1], "Checkout"),
        ([2, 3], "Growth team"),
    ]
    assert verdicts[1].groups == []
    assert verdicts[2].groups == []
