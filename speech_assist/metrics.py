"""Word-based evaluation independent of API providers."""
import re

def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower().replace("ё", "е"))


def word_error_rate(reference: str, hypothesis: str) -> float | None:
    ref, hyp = words(reference), words(hypothesis)
    if not ref:
        return None
    previous = list(range(len(hyp) + 1))
    for i, expected in enumerate(ref, 1):
        current = [i]
        for j, actual in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1] / len(ref)
