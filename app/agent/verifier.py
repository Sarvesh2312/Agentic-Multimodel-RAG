"""Verification: code checks on every claim, then one LLM judge over the claims that pass.

A claim is kept only when its citations exist, its numbers and years appear in the cited
evidence (app/agent/checks.py) and the judge does not call it unsupported. With no claim
left, or an answer that misses the question, the result abstains.
"""

import re
from dataclasses import dataclass, field

from app.agent import prompts
from app.agent.checks import ClaimCheck, check_claim, mixed_versions
from app.agent.result import AgentResult, FinalClaim
from app.agent.run import LLM_FAILURES, Run
from app.agent.schemas import Answer, Plan, Verification

ABSTAIN_TEXT = "I could not find enough evidence in the documents you can access to answer this."

# Question types whose answers rightly cite two versions of one document.
MULTI_VERSION_TYPES = ("version", "comparison")

MARKER = re.compile(r"\s*[\[(]\s*E\d+(?:\s*[,;]\s*E\d+)*\s*[\])]")


def strip_markers(text: str) -> str:
    """Remove evidence-id markers such as "[E7]" or "(E7, E8)" written inside a claim."""
    stripped = " ".join(MARKER.sub("", text).split())
    return stripped or text


class Verifier:
    """Checks an answer's claims and turns them into the final result."""

    def __init__(self, *, use_llm: bool, drop_failed: bool = True, mode: str = "agent"):
        self.use_llm = use_llm
        self.drop_failed = drop_failed  # the baseline keeps failed claims, to show them
        self.mode = mode

    def verify(self, run: Run, answer: Answer, plan: Plan | None, detail: dict) -> AgentResult:
        evidence = {e.id: e for e in run.evidence}
        # Citations live in claim.evidence and are shown once at the end of each claim;
        # markers the model also wrote inside the sentence would repeat them.
        answer = answer.model_copy(
            update={
                "claims": [
                    c.model_copy(update={"text": strip_markers(c.text)}) for c in answer.claims
                ]
            }
        )
        checks = [check_claim(c, evidence, run.question) for c in answer.claims]
        detail["code_checks"] = [
            {"claim": i + 1, "errors": c.errors, "warnings": c.warnings}
            for i, c in enumerate(checks)
        ]
        judgement = self._judge(run, answer, checks, evidence, detail)

        warnings = judgement.warnings
        question_type = plan.question_type if plan else "lookup"
        if question_type not in MULTI_VERSION_TYPES:
            warnings += [f"mixes versions of {d}" for d in mixed_versions(answer.claims, evidence)]

        final = []
        for i, (claim, check) in enumerate(zip(answer.claims, checks, strict=True)):
            verdict = judgement.verdicts.get(i)
            kept = not self.drop_failed or (check.ok and verdict != "unsupported")
            final.append(
                FinalClaim(
                    claim.text, claim.evidence, claim.quote, check.errors, check.warnings,
                    verdict, kept,
                )
            )  # fmt: skip
        status, text = self._decide(final, answer, judgement.relevance)
        detail["status"] = status
        detail["dropped_claims"] = sum(not c.kept for c in final)
        return AgentResult(
            question=run.question,
            asked=run.asked or run.question,
            mode=self.mode,
            status=status,
            answer=text,
            claims=final,
            evidence=run.evidence,
            plan=plan,
            missing=answer.missing,
            warnings=warnings,
            trace=run.trace,
        )

    # Steps -------------------------------------------------------------------------------

    def _judge(self, run, answer: Answer, checks: list[ClaimCheck], evidence, detail):
        """One LLM call over the claims that passed the code checks."""
        judgement = _Judgement()
        passing = [i for i, c in enumerate(checks) if c.ok]
        if not self.use_llm:
            return judgement
        if not passing:
            detail["llm_check"] = "skipped: no claim passed the code checks"
            return judgement
        cited = sorted(
            {e for i in passing for e in answer.claims[i].evidence}, key=lambda e: int(e[1:])
        )
        claims_text = "\n".join(
            f"{n}. {answer.claims[i].text} (cites {', '.join(answer.claims[i].evidence)})"
            for n, i in enumerate(passing, 1)
        )
        prompt = (
            f"{prompts.evidence_block([evidence[e] for e in cited])}\n\n"
            f"Question: {run.question}\n\nClaims:\n{claims_text}"
        )
        try:
            verification = run.ask("verify", prompt, Verification, prompts.VERIFY_SYSTEM)
        except LLM_FAILURES as exc:
            detail["llm_check"] = f"skipped: {exc}"
            return judgement
        for v in verification.verdicts:
            if 1 <= v.claim <= len(passing):
                judgement.verdicts[passing[v.claim - 1]] = v.verdict
        judgement.warnings += [f"contradiction: {c}" for c in verification.contradictions]
        judgement.relevance = verification.answers_question
        gap = verification.answer_gap.strip()
        if judgement.relevance == "no" and not gap:
            # A refusal needs a reason. Without one it contradicts the judge's own verdicts
            # too often (a correct, supported answer was refused), so it only marks the
            # answer partial.
            judgement.relevance = "partly"
            detail["unexplained_veto"] = True
            gap = "the checker doubted it answers the question but gave no reason"
        detail["answers_question"] = judgement.relevance
        if judgement.relevance != "yes":
            gap = gap or "the claims do not fully answer the question"
            judgement.warnings.append(f"answers the question {judgement.relevance}: {gap}")
        detail["llm_verdicts"] = [v.model_dump() for v in verification.verdicts]
        return judgement

    @staticmethod
    def _decide(final: list[FinalClaim], answer: Answer, relevance: str) -> tuple[str, str]:
        kept = [c for c in final if c.kept]
        if not kept or relevance == "no":
            return "abstained", ABSTAIN_TEXT
        weak = (
            len(kept) < len(final)
            or answer.status != "answered"
            or relevance == "partly"
            or any(c.verdict == "partial" for c in kept)
        )
        text = " ".join(f"{c.text} [{', '.join(c.evidence)}]" for c in kept)
        return ("partial" if weak else "answered"), text


@dataclass
class _Judgement:
    """What the LLM judge said; without it, every claim keeps its code-check result."""

    verdicts: dict[int, str] = field(default_factory=dict)  # claim index -> verdict
    relevance: str = "yes"  # unknown without the LLM check; code checks cannot judge it
    warnings: list[str] = field(default_factory=list)
