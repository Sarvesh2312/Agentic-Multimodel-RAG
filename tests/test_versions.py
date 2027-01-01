"""Which edition each stored version is, and which superseded versions a question asks about."""

import pytest

from app.agent.evidence import Evidence
from app.agent.schemas import Answer, Claim
from app.agent.versions import VersionInfo, asked_old_versions, detect_edition, readable_versions
from app.db.models import DocumentVersion
from tests.test_agent import agent, all_supported, evidence_id, scripted, step, text_plan, user_id


def test_edition_is_the_number_the_document_names_most():
    texts = [
        "Framework for Improving Critical Infrastructure Cybersecurity, Version 1.1",
        "Changes in Version 1.1 since Version 1.0 are listed in Appendix A.",
        "This is version 1.1 of the Framework.",
    ]
    assert detect_edition(texts) == "1.1"
    assert detect_edition(["The NIST Cybersecurity Framework (CSF) 2.0 is organised"]) == "2.0"
    assert detect_edition(["Revenue grew 14.9% in 2025."]) == ""


CSF = [
    VersionInfo(5, "NIST CSF", 1, "2018-04-16", False, "1.1"),
    VersionInfo(6, "NIST CSF", 2, "2024-02-26", True, "2.0"),
]


@pytest.mark.parametrize(
    "question, asked",
    [
        ("What does CSF 1.1 say about PR.IP-3?", {5}),
        ("Compare version 1.1 and 2.0 of the framework.", {5}),
        ("What did the previous version say about governance?", {5}),
        ("What does the original edition require?", {5}),
        ("What does CSF 2.0 add?", set()),  # the current version is searched anyway
        ("What is in section 1.10?", set()),
        ("What does the framework say about recovery?", set()),
    ],
)
def test_asked_old_versions(question, asked):
    assert asked_old_versions(question, CSF) == asked


def test_description_names_the_edition_and_whether_it_is_superseded():
    assert CSF[0].describe() == "stored version 1, edition 1.1, dated 2018-04-16, superseded"
    label = Evidence(
        id="E1",
        kind="text",
        subtask="S1",
        text="",
        document="NIST CSF",
        version=1,
        doc_date="2018-04-16",
        location="p. 30",
        edition="1.1",
        superseded=True,
    ).label()
    assert label == "NIST CSF (stored version 1, edition 1.1, dated 2018-04-16, superseded), p. 30"


def test_editions_are_looked_for_once_and_stored(kb):
    with kb.db.session() as session:
        versions = readable_versions(session, kb.scope(session, "guest", history=True))
        travel = [v for v in versions if v.document == "Travel Policy"]
        assert [(v.number, v.current, v.edition) for v in travel] == [(1, False, ""), (2, True, "")]
        stored = session.get(DocumentVersion, travel[0].version_id)
        assert stored.edition == ""  # not None: no need to read the text again


def test_question_about_the_previous_version_searches_it_even_if_the_plan_does_not(kb):
    """The planner left old versions out (history false); the question asks for one."""

    def answer(prompt):
        eid = evidence_id(prompt, "economy flights only")
        assert "superseded" in prompt
        return Answer(
            status="answered",
            claims=[
                Claim(text="The previous version allowed economy flights only.", evidence=[eid])
            ],
        )

    plan = text_plan("travel policy flights", documents=["Travel Policy"])
    llm = scripted(Plan=plan, Answer=answer, Verification=all_supported)
    result = agent(kb, llm).run(
        "What did the previous version of the travel policy allow for flights?",
        user_id(kb, "guest"),
    )
    assert result.status == "answered"
    assert {e.version for e in result.cited} == {1}
    assert all(e.superseded for e in result.cited)
    plan_step = step(result, "plan")
    assert plan_step.detail["history_forced"] == ["S1"]
    assert "asked_versions_evidence" in step(result, "research S1").detail
