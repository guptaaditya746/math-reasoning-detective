"""Rule-based, answer-preserving rewrites of a math problem (standard library only).

Written independently for this repository from the ideas in the AIMO interpretability
papers and the public experiment log: rename the symbols, add typos in the prose, add
an irrelevant sentence. Every rewrite must leave the correct answer unchanged, so each
one is deliberately conservative and returns None when it cannot be applied safely.
A person should still spot-check rewrites before trusting a result built on them.
Not run or validated against the official labels.
"""
import re
from collections import Counter

# Math is only rewritten inside $...$, $$...$$, \( ... \) and \[ ... \].
_MATH = re.compile(r"\$\$.*?\$\$|\$.*?\$|\\\(.*?\\\)|\\\[.*?\\\]", re.DOTALL)
_COMMAND = re.compile(r"\\[A-Za-z]+")
_ALONE = re.compile(r"(?<![A-Za-z\\])[a-z](?![A-Za-z])")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

# Swap pairs of one-letter symbols. e, i, d are left alone: they are often Euler's number,
# the imaginary unit and the differential, not free variables.
_PAIRS = (("x", "u"), ("y", "v"), ("a", "p"), ("b", "q"), ("m", "r"), ("n", "s"), ("k", "t"))
_SWAPS = {}
for _left, _right in _PAIRS:
    _SWAPS[_left] = _right
    _SWAPS[_right] = _left

# Irrelevant sentences without digits, because a digit could change the answer.
DISTRACTORS = (
    "A friend mentioned that this kind of question often appears in classroom contests.",
    "Note that the weather was pleasant on the day this problem was first written down.",
)


def numbers_preserved(original, rewritten):
    """True if both texts contain the same multiset of numbers.

    This is the only automatic guard for model-written rephrasings: a changed number
    usually changes the answer, so such a rewrite must be discarded.
    """
    return Counter(_NUMBER.findall(original)) == Counter(_NUMBER.findall(rewritten))


def _safe_swaps(math_text):
    """Keep swaps that rename a symbol everywhere and cannot merge two symbols into one.

    `math_text` is ALL math of the problem, so every span gets the same renaming. A symbol
    may only be swapped if neither it nor its partner is ever glued to another letter: in
    `$ax = 6$ and $x > 1$` the first x cannot be renamed, so the second must stay x too.
    """
    alone = set(_ALONE.findall(math_text))
    glued = set(re.findall(r"[a-z]", _ALONE.sub(" ", math_text)))
    return {
        left: right for left, right in _SWAPS.items()
        if left in alone and left not in glued and right not in glued
    }


def rename_symbols(text):
    """Swap one-letter variable names inside math spans; None if nothing changes."""
    # Decide safety on all math with LaTeX command names removed, then rewrite only the
    # text between commands so \frac, \sqrt and the like stay intact.
    swaps = _safe_swaps(" ".join(_COMMAND.sub(" ", span) for span in _MATH.findall(text)))
    if not swaps:
        return None

    def rewrite_span(match):
        span = match.group(0)
        pieces, position = [], 0
        for command in _COMMAND.finditer(span):
            pieces.append(_ALONE.sub(lambda m: swaps.get(m.group(0), m.group(0)), span[position:command.start()]))
            pieces.append(command.group(0))
            position = command.end()
        pieces.append(_ALONE.sub(lambda m: swaps.get(m.group(0), m.group(0)), span[position:]))
        return "".join(pieces)

    new = _MATH.sub(rewrite_span, text)
    return new if new != text else None


def add_typos(text, seed=0, count=3):
    """Swap two adjacent inner letters in a few long words outside math; None if none."""
    spans = [(m.start(), m.end()) for m in _MATH.finditer(text)]
    words = [
        m for m in re.finditer(r"(?<![\\A-Za-z])[A-Za-z]{5,}(?![A-Za-z])", text)
        if not any(a <= m.start() < b for a, b in spans)
    ]
    if not words:
        return None
    chosen = sorted({(seed * 7 + i * 3) % len(words) for i in range(min(count, len(words)))},
                    reverse=True)
    letters = list(text)
    for index in chosen:
        word = words[index]
        length = word.end() - word.start()
        j = word.start() + 1 + ((seed + index) % (length - 3))  # inner pair only
        letters[j], letters[j + 1] = letters[j + 1], letters[j]
    new = "".join(letters)
    return new if new != text else None


def add_distractor(text, index=0):
    """Append an irrelevant, digit-free sentence."""
    return text.rstrip() + " " + DISTRACTORS[index % len(DISTRACTORS)]


def rule_perturbations(text):
    """Return {family: [rewritten problems]} for the families a rule can produce.

    Families follow the six names in `sampling.FAMILIES`. Only `rename`, `typos` and
    `distract` are produced here; `rephrase` needs a model (see `rephrase_with_model`),
    and `domain` and `expert` rewrites are not implemented.
    """
    candidates = {
        "rename": [rename_symbols(text)],
        "typos": [add_typos(text, 0), add_typos(text, 1)],
        "distract": [add_distractor(text, 0), add_distractor(text, 1)],
    }
    result, seen = {}, {text}
    for family, variants in candidates.items():
        kept = []
        for variant in variants:
            if variant and variant not in seen:
                kept.append(variant)
                seen.add(variant)
        if kept:
            result[family] = kept
    return result


def rephrase_with_model(text, generate, attempts=2):
    """Ask a caller-supplied model to reword the problem, keeping only safe rewrites.

    `generate(prompt)` returns text or None. A rewrite is kept only if it differs from the
    original, is not trivially short, and passes `numbers_preserved`.
    """
    kept = []
    for attempt in range(int(attempts)):
        prompt = (
            "Reword the following math problem without changing any number or its "
            "meaning. Do not solve it. Reply with the reworded problem only.\n\n" + text
        )
        if attempt:
            prompt += "\n\nUse different wording from before."
        reply = generate(prompt)
        candidate = (reply or "").strip().split("\n\n")[0].strip()
        if len(candidate) >= 20 and candidate != text and numbers_preserved(text, candidate) \
                and candidate not in kept:
            kept.append(candidate)
    return kept
