"""Writing the answer: the best evidence goes to the model, which must return claims that
cite it by id (E1, E2, ...) and say what is missing when it cannot answer fully."""

from app.agent import prompts
from app.agent.evidence import Evidence
from app.agent.researcher import CORRECTIVE
from app.agent.run import LLM_FAILURES, Run
from app.agent.schemas import Answer

NO_EVIDENCE = "no evidence was found"
MODEL_FAILED = "the model failed"


def select_evidence(run: Run, limit: int) -> list[Evidence]:
    """Round-robin over steps, so every step keeps its best evidence within the limit.
    Computed (SQL) results go first in their step; an item found by two steps counts once.
    Evidence from the corrective round is chosen and shown first: the first answer already
    saw the rest and found it lacking."""
    by_id = {e.id: e for e in run.evidence}
    steps = sorted(run.found, key=lambda step: step != CORRECTIVE)
    groups = [
        sorted((by_id[i] for i in run.found[step]), key=lambda e: e.kind != "sql") for step in steps
    ]
    chosen: dict[str, Evidence] = {}
    while len(chosen) < limit and any(groups):
        for group in groups:
            while group and group[0].id in chosen:
                group.pop(0)
            if group and len(chosen) < limit:
                item = group.pop(0)
                chosen[item.id] = item
    retried = set(run.found.get(CORRECTIVE, []))
    return sorted(chosen.values(), key=lambda e: (e.id not in retried, int(e.id[1:])))


def answer_from(run: Run, items: list[Evidence], *, today: str | None = None) -> Answer:
    """One LLM call: claims citing the given evidence."""
    dated = f"\nToday's date: {today}" if today else ""
    prompt = f"{prompts.evidence_block(items)}\n{dated}\nQuestion: {run.question}"
    return run.ask("answer", prompt, Answer, prompts.ANSWER_SYSTEM)


def safe_answer(run: Run, items: list[Evidence], *, today: str | None = None) -> Answer:
    """Like answer_from, but a refusal instead of an error when there is nothing to answer
    from or the model fails."""
    if not items:
        return Answer(status="insufficient", missing=NO_EVIDENCE)
    try:
        return answer_from(run, items, today=today)
    except LLM_FAILURES as exc:
        return Answer(status="insufficient", missing=f"{MODEL_FAILED}: {exc}")


def model_failed(answer: Answer) -> bool:
    return answer.missing.startswith(MODEL_FAILED)
