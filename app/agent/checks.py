"""Deterministic checks on each claim, run before the LLM support check.

A claim fails when it cites nothing, cites an unknown evidence id, or states a number or
year that its cited evidence does not contain. Numbers may differ in units (281,724
million is $281.7 billion), be rounded to the precision the claim states, or be one step
of arithmetic on cited numbers (a difference, sum, ratio or percentage change). A quote
that is not in the cited text is
a warning only: models often trim or re-punctuate quotes.
"""

import bisect
import itertools
import re
from dataclasses import dataclass, field

from app.agent.evidence import Evidence
from app.agent.schemas import Claim

NUMBER = re.compile(r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?(?![\d])")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
SHORT_YEAR = re.compile(r"\b(?:FY|Q[1-4]-?|fiscal year |fiscal )'?(\d{2})\b", re.IGNORECASE)
WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "first": 1,
    "second": 2,
    "third": 3,
}
SCALES = (1.0, 1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9, 100.0, 0.01)
MAX_NUMBERS = 150
# Typographic characters models write, mapped to plain ones: quotes, hyphens and dashes
# (including the non-breaking hyphen in "three\u2011year"), the minus sign, odd spaces.
PLAIN_CHARS = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
    | dict.fromkeys(["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"], "-")
    | dict.fromkeys(["\u00a0", "\u2009", "\u202f"], " ")
)


def plain(text: str) -> str:
    """Text with typographic quotes, dashes and spaces made plain."""
    return text.translate(PLAIN_CHARS)


@dataclass
class ClaimCheck:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def normalize(text: str) -> str:
    text = plain(text)
    return re.sub(r"\s+", " ", text).strip().lower()


def numbers_in(text: str) -> list[float]:
    values = []
    for match in NUMBER.finditer(text):
        raw = match.group(0).lstrip("$").replace(",", "")
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def _is_year(raw: str) -> bool:
    return bool(re.fullmatch(r"(19|20)\d{2}", raw))


def years_in(text: str) -> set[int]:
    years = {int(y) for y in YEAR.findall(text)}
    years |= {2000 + int(y) for y in SHORT_YEAR.findall(text)}
    return years


PERIODS = {"quarter": 4, "month": 12, "half-year": 2, "semi-annual": 2, "week": 52}


class NumberIndex:
    """Cited numbers, and on demand every one-step result of arithmetic on them.

    `direct` numbers may only match as they are (with units); arithmetic uses `operands`,
    the numbers in the evidence text, so metadata such as dates and versions cannot be
    combined into a match by chance.
    """

    def __init__(self, direct: list[float], operands: list[float], *, means: bool = False):
        self._direct = sorted(set(direct) | set(operands))
        self._operands = list(dict.fromkeys(operands))[:MAX_NUMBERS]
        self._means = means  # the question asks for an average: allow (a + b) / 2 too
        self._derived: list[float] | None = None

    def supports(self, value: float, tolerance: float) -> bool:
        if _match(value, self._direct, tolerance):
            return True
        if self._derived is None:
            derived = []
            for a, b in itertools.permutations(self._operands, 2):
                derived += [a - b, a + b]
                if self._means:
                    derived.append((a + b) / 2)
                if b:
                    derived += [a / b, (a - b) / b * 100]
            self._derived = sorted(derived)
        return _match(value, self._derived, tolerance)


def precision(raw: str) -> float:
    """Half a unit of the last digit written: "11.82" -> 0.005, "15" -> 0.5.

    A claim may round a more precise number, but must agree to the precision it states."""
    decimals = len(raw.partition(".")[2])
    return 0.5 * 10**-decimals + 1e-9


def _match(value: float, ordered: list[float], tolerance: float) -> bool:
    """True if value equals some number in `ordered` times a unit scale, within rounding."""
    for scale in SCALES:
        low, high = sorted(((value - tolerance) / scale, (value + tolerance) / scale))
        i = bisect.bisect_left(ordered, low)
        if i < len(ordered) and ordered[i] <= high:
            return True
    return False


def _haystack(item: Evidence) -> str:
    return (
        f"{item.document} version {item.version} {item.doc_date or ''} {item.location}\n{item.text}"
    )


def check_claim(claim: Claim, evidence: dict[str, Evidence], question: str) -> ClaimCheck:
    result = ClaimCheck()
    if not claim.evidence:
        result.errors.append("no_citation")
        return result
    cited = [evidence[e] for e in claim.evidence if e in evidence]
    result.errors += [f"unknown_evidence:{e}" for e in claim.evidence if e not in evidence]
    if not cited:
        return result

    text = "\n".join(_haystack(item) for item in cited)
    lowered = normalize(text)
    body = [n for item in cited for n in numbers_in(item.text) if not _is_year(f"{n:g}")]
    body += [n for word, n in WORDS.items() if re.search(rf"\b{word}\b", lowered)]
    # Divisors a question implies without writing them: "average quarterly" divides a
    # yearly total by 4. Only these, and only when the question says so.
    asked_words = normalize(question)
    body += [n for word, n in PERIODS.items() if re.search(rf"\b{word}", asked_words)]
    means = bool(re.search(r"\b(average|mean)\b", asked_words))
    index = NumberIndex(numbers_in(text), body, means=means)
    asked = set(numbers_in(question))

    for match in NUMBER.finditer(claim.text):
        raw = match.group(0).lstrip("$").replace(",", "")
        if _is_year(raw):
            continue
        value = float(raw)
        if value in asked or index.supports(value, precision(raw)):
            continue
        result.errors.append(f"number_unsupported:{match.group(0)}")

    known_years = years_in(text) | years_in(question)
    for year in sorted(years_in(claim.text) - known_years):
        result.errors.append(f"year_unsupported:{year}")

    if claim.quote and normalize(claim.quote).strip("\"'. ") not in lowered:
        result.warnings.append("quote_not_found")
    return result


def mixed_versions(claims: list[Claim], evidence: dict[str, Evidence]) -> list[str]:
    """Documents whose different versions are cited together, for non-version questions."""
    versions: dict[str, set[int]] = {}
    for claim in claims:
        for eid in claim.evidence:
            if eid in evidence:
                versions.setdefault(evidence[eid].document, set()).add(evidence[eid].version)
    return sorted(doc for doc, seen in versions.items() if len(seen) > 1)
