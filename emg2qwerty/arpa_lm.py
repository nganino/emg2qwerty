"""Pure-Python stand-in for the subset of the `kenlm` API used by `CTCBeamDecoder`.

kenlm needs a C++ toolchain to build and has no Windows wheels; this module reads the
ARPA (text) version of the same n-gram LM and implements standard ARPA backoff scoring:

    log10 P(w | h) = log10 p(h, w)                    if the n-gram (h, w) is listed
                   = backoff(h) + log10 P(w | h[1:])  otherwise (backoff(h) = 0 if h unlisted)

which is what kenlm computes for an ARPA model. Scores are log10, as in kenlm.
`decoder.py` imports this module as `kenlm` only when the real package is unavailable.
"""

from __future__ import annotations

from pathlib import Path


class State:
    """LM context: the last (order - 1) words, most recent last."""

    __slots__ = ("words",)

    def __init__(self) -> None:
        self.words: tuple[str, ...] = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, State) and self.words == other.words

    def __hash__(self) -> int:
        return hash(self.words)

    def __repr__(self) -> str:
        return f"State({' '.join(self.words)!r})"


class Model:
    UNK = "<unk>"

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix != ".arpa":  # kenlm binary format can't be read here; use the ARPA twin
            arpa = path.with_suffix(".arpa")
            if not arpa.exists():
                raise FileNotFoundError(f"{path} is not ARPA and no {arpa.name} found next to it")
            path = arpa
        self.path = path
        self.prob: dict[tuple[str, ...], float] = {}
        self.backoff: dict[tuple[str, ...], float] = {}
        self.order = 0
        self._load(path)
        self.vocab = {ng[0] for ng in self.prob if len(ng) == 1}
        self._cache: dict[tuple[tuple[str, ...], str], tuple[float, tuple[str, ...]]] = {}

    def _load(self, path: Path) -> None:
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                if line.startswith("\\"):
                    if line.endswith("-grams:"):
                        n = int(line[1:].split("-")[0])
                        self.order = max(self.order, n)
                    elif line == "\\end\\":
                        break
                    else:
                        n = 0  # \data\ header
                    continue
                if n == 0:
                    continue
                parts = line.split("\t")
                ngram = tuple(parts[1].split(" "))
                self.prob[ngram] = float(parts[0])
                if len(parts) > 2:
                    self.backoff[ngram] = float(parts[2])

    def __contains__(self, word: str) -> bool:
        return word in self.vocab

    def BeginSentenceWrite(self, state: State) -> None:
        state.words = ("<s>",)

    def NullContextWrite(self, state: State) -> None:
        state.words = ()

    def _score(self, context: tuple[str, ...], word: str) -> tuple[float, tuple[str, ...]]:
        key = (context, word)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        w = word if word in self.vocab else self.UNK
        score = 0.0
        for k in range(len(context), -1, -1):
            h = context[len(context) - k:]
            p = self.prob.get(h + (w,))
            if p is not None:
                score += p
                break
            score += self.backoff.get(h, 0.0)
        new_context = (context + (w,))[-(self.order - 1):]
        self._cache[key] = (score, new_context)
        return score, new_context

    def BaseScore(self, in_state: State, word: str, out_state: State) -> float:
        score, out_state.words = self._score(in_state.words, word)
        return score

    def score(self, sentence: str, bos: bool = True, eos: bool = True) -> float:
        state = State()
        if bos:
            self.BeginSentenceWrite(state)
        words = sentence.split() + (["</s>"] if eos else [])
        total = 0.0
        for w in words:
            out = State()
            total += self.BaseScore(state, w, out)
            state = out
        return total
