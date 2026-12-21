"""Versioned human observations, independent of prompts and recognition outputs."""
from collections import Counter
from dataclasses import dataclass
import re

from .corpus_plan import SPEEDS, WORDS

DECISIONS = ("draft", "verified", "rejected")
REASONS = ("unclear", "cut off", "noise", "overlap", "non-digit speech", "other")
PAUSES = ("yes", "no", "n/a")


def normalize(text):
    """Strict digit vocabulary: never silently discard unknown words or fillers."""
    digits = []
    for token in text.casefold().split():
        if token in WORDS:
            digits.append(str(WORDS.index(token)))
        elif token.isascii() and token.isdecimal():
            digits.append(token)
        else:
            return None
    return "".join(digits) or None


@dataclass(frozen=True)
class Review:
    status: str
    reviewer: str
    literal: str = ""
    speed: str = ""
    pause: str = ""
    reason: str = ""

    @property
    def digits(self):
        return normalize(self.literal)

    def validate(self):
        if self.status not in DECISIONS or not re.fullmatch(r"R[0-9]{1,6}", self.reviewer):
            raise ValueError("Use a review decision and a local reviewer code such as R1.")
        if len(self.literal) > 256 or not self.literal.isprintable():
            raise ValueError("Use up to 256 printable characters.")
        if self.speed not in ("", *SPEEDS) or self.pause not in ("", *PAUSES):
            raise ValueError("Invalid observed conditions.")
        if self.status == "rejected":
            if self.reason not in REASONS:
                raise ValueError("Choose a rejection reason.")
        elif self.reason:
            raise ValueError("Only rejected takes have a rejection reason.")
        if self.status == "verified":
            if not self.digits:
                raise ValueError("Verify only Spanish digit words or numbers. Otherwise draft or reject.")
            if not self.speed or not self.pause:
                raise ValueError("Select the observed speed and internal pause.")
            if (len(self.digits) == 1) != (self.pause == "n/a"):
                raise ValueError("Use N/A only for one heard digit; otherwise choose yes or no.")


@dataclass(frozen=True)
class Revision:
    number: int
    created: str
    review: Review


@dataclass(frozen=True)
class Take:
    id: str
    day: int
    ordinal: int
    digest: str
    warnings: tuple[str, ...]
    revision: Revision | None

    @property
    def status(self):
        return self.revision.review.status if self.revision else "pending"


class Coverage:
    """Tabulate only the latest verified observations. Never join across take boundaries."""

    def __init__(self, assignment, takes):
        self.statuses = Counter()
        self.reasons = Counter()
        self.digits = Counter()
        self.pairs = Counter()
        self.conditions = Counter()
        self.sessions = Counter()
        self.repeated = self.mismatches = self.flagged = 0
        for take in takes:
            self.statuses[take.status] += 1
            self.flagged += bool(take.warnings)
            if take.status == "rejected":
                self.reasons[take.revision.review.reason] += 1
            if take.status != "verified":
                continue
            review = take.revision.review
            heard = review.digits
            self.sessions[take.day] += 1
            self.digits.update(heard)
            self.conditions[review.speed, review.pause] += 1
            self.pairs.update(heard[i:i+2] for i in range(len(heard) - 1))
            self.repeated += any(a == b for a, b in zip(heard, heard[1:]))
            prompt = assignment.plan.sessions[take.day - 1][take.ordinal - 1]
            self.mismatches += heard != prompt.digits
