"""Pull a final answer out of model text (standard library only)."""
import re

_TAGGED = re.compile(r"ANSWER\s*:\s*([^\n]+)", re.IGNORECASE)


def _last_boxed(text):
    """Content of the last \\boxed{...}, matching nested braces; None if absent."""
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return None
    depth, begin = 1, start + len(marker)
    for index in range(begin, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[begin:index].strip()
    return None  # unbalanced: treat as unparseable


def extract_answer(text):
    """Return the final answer string, or None if the text is empty or has none.

    Prefers the last `\\boxed{...}`, then the last `ANSWER: ...` line. None is also what
    callers should pass for unfinished generations so the rule excludes them.
    """
    if not text:
        return None
    boxed = _last_boxed(text)
    if boxed:
        return boxed
    tagged = _TAGGED.findall(text)
    if tagged:
        return tagged[-1].strip().rstrip(".")
    return None
