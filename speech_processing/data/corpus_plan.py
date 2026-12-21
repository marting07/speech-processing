"""Speech Corpus Studio: reproducible Spanish prompts, never transcripts."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from random import Random

PROTOCOL = "es-digits-personal-v1"
WORDS = ("cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve")
SPEEDS = ("slow", "normal", "fast")
LENGTHS = (2, 3, 4, 6, 8)
MAX_SEED = 2**31 - 1


@dataclass(frozen=True)
class Prompt:
    digits: str
    speed: str
    pause: bool | None
    kind: str

    @property
    def words(self):
        return " ".join(WORDS[int(d)] for d in self.digits)


@dataclass(frozen=True)
class Plan:
    seed: int
    sessions: tuple[tuple[Prompt, ...], ...]

    @property
    def size(self):
        return sum(map(len, self.sessions))

    def serialize(self):
        return json.dumps({"protocol": PROTOCOL, **asdict(self)}, sort_keys=True,
                          separators=(",", ":"))

    @property
    def digest(self):
        return sha256(self.serialize().encode()).hexdigest()


def _strings(rng, width, count, day, pairs, used):
    # Cyclic rows balance every column. For half a cycle, step by two
    # so consecutive columns cover complementary halves of the alphabet.
    step = 10 // count
    for _ in range(1000):
        alphabet = pairs if width == 2 else rng.sample("0123456789", 10)
        rows = []
        for i in range(0, 10, step):
            if width == 2:
                # Distinct directed offsets guarantee fresh pairs on all five days.
                offsets = [0, day + 1]
            elif width:
                offsets = range(width)
            else:
                # Even starts get doubles, odd starts triples. Across ten
                # rows each digit occurs four times, counting all positions.
                offsets = ([0, 0, 1, 3] if count == 5 else
                           [0, 0, 0, 1] if i % 2 else [0, 0, 1, 2])
                rng.shuffle(offsets)
                # Keep the intended run contiguous.
                start = rng.randrange(5 - offsets.count(0))
                rest = [d for d in offsets if d]
                offsets = rest[:start] + [0] * offsets.count(0) + rest[start:]
            rows.append("".join(alphabet[(i + k) % 10] for k in offsets))
        if used.isdisjoint(rows) and len(set(rows)) == count:
            used.update(rows)
            rng.shuffle(rows)
            return rows
    raise RuntimeError("Could not generate a distinct block of prompts.")


def design(size=50, seed=0):
    """Pilot: 1 x 50. Full: 5 x 100. No global RNG or speaker dependence."""
    if type(size) is not int or size not in (50, 500):
        raise ValueError("Choose 50 or 500 prompts.")
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError("Invalid plan seed.")
    rng = Random(seed)
    count = 5 if size == 50 else 10
    pairs = rng.sample("0123456789", 10)
    used = set()
    sessions = []
    for day in range(1 if size == 50 else 5):
        prompts = []
        for r in range(4 * count // 10):
            for i, digit in enumerate(pairs):
                prompts.append(Prompt(digit, SPEEDS[(i + r + day) % 3], None, "isolated"))
        for group, width in enumerate((*LENGTHS, 0)):
            rows = _strings(rng, width, count, day, pairs, used)
            for i, digits in enumerate(rows):
                condition = i + group + day
                prompts.append(Prompt(digits, SPEEDS[condition % 3], bool(condition % 2),
                                      "connected" if width else "repeat"))
        rng.shuffle(prompts)
        sessions.append(tuple(prompts))
    return Plan(seed, tuple(sessions))
