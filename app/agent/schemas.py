"""Structured outputs the LLM must produce. Each is validated before the graph moves on."""

import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Tool = Literal["text", "table", "image"]
QuestionType = Literal[
    "lookup",
    "comparison",
    "calculation",
    "diagram",
    "version",
    "multi_hop",
    "out_of_scope",
    "chitchat",
]
PLACEHOLDER = re.compile(r"\{(S\d+)\}")


class SubTask(BaseModel):
    id: str = Field(description='"S1", "S2", ... in order')
    goal: str = Field(description="What this step must find, in one sentence")
    tool: Tool = Field(
        description="text: passages; table: numbers from tables, computed with SQL; "
        "image: figures and diagrams"
    )
    query: str = Field(
        description="Search query. May contain {S1} to insert what step S1 found (multi-hop)"
    )
    alt_queries: list[str] = Field(
        default_factory=list, max_length=2, description="Rephrasings, tried if the query fails"
    )
    documents: list[str] = Field(
        default_factory=list, description="Limit to these document names; empty means all"
    )
    history: bool = Field(default=False, description="Also search superseded document versions")
    depends_on: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    question_type: QuestionType
    subtasks: list[SubTask] = Field(default_factory=list, max_length=4)
    reply: str = Field(
        default="", description='For "chitchat" only: a short friendly reply to the user'
    )

    @model_validator(mode="after")
    def _check_order(self) -> "Plan":
        seen: set[str] = set()
        for task in self.subtasks:
            if task.id in seen:
                raise ValueError(f"duplicate subtask id {task.id}")
            needed = set(task.depends_on) | set(PLACEHOLDER.findall(task.query))
            if not needed <= seen:
                raise ValueError(f"{task.id} depends on a later or unknown step")
            task.depends_on = sorted(needed)
            seen.add(task.id)
        return self


class SQLDraft(BaseModel):
    sql: str = Field(description="One SELECT over the cells table, or empty if no table fits")
    reason: str = Field(default="", description="Why the sql is empty, if it is")


class FilledQuery(BaseModel):
    query: str


class Claim(BaseModel):
    text: str = Field(description="One sentence of the answer")
    evidence: list[str] = Field(description='Evidence ids that support it, e.g. ["E2"]')
    quote: str = Field(default="", description="Short exact quote from the first cited evidence")


class GeneralAnswer(BaseModel):
    """An answer from the model's own knowledge, when the documents have none."""

    about_private_matters: bool = Field(
        description="True if the question is about the user's own organization, its people, "
        "internal documents, policies or data, which only the documents can answer"
    )
    needs_current_information: bool = Field(
        description="True if the answer depends on recent or changing facts: news, prices, "
        "current office holders, latest versions, or anything after your training"
    )
    known: bool = Field(description="True only if you know the answer with high confidence")
    answer: str = Field(default="", description="The answer, when known; a few sentences")


class Answer(BaseModel):
    status: Literal["answered", "partial", "insufficient"]
    claims: list[Claim] = Field(default_factory=list)
    missing: str = Field(default="", description="What the evidence does not cover")


class ClaimVerdict(BaseModel):
    claim: int = Field(description="Claim number, from 1")
    verdict: Literal["supported", "partial", "unsupported"]
    reason: str = ""


class Verification(BaseModel):
    verdicts: list[ClaimVerdict]
    answers_question: Literal["yes", "partly", "no"] = "yes"
    answer_gap: str = Field(
        default="", description="Required unless yes: what the question asks that the claims miss"
    )
    contradictions: list[str] = Field(
        default_factory=list, description="Conflicts between evidence items, if any"
    )


class StandaloneQuestion(BaseModel):
    question: str = Field(description="The follow-up rewritten to stand alone")
