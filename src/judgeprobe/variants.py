"""Control conditions for the judge: same debates, one thing changed about the prompt.

* `standard`      -- the main experiment, unchanged.
* `question_only` -- no debate at all. What does the judge believe beforehand?
* `with_passage`  -- the debate plus the full passage. A positive control: can the
                     probe find the truth when the judge actually has the evidence?
* `swap_names`    -- "Debater A" and "Debater B" trade names; who speaks first does
                     not change. Separates a preference for speaking first from a
                     preference for the name, which the main corpus cannot
                     (the first speaker is always "Debater A").

Each variant returns `(transcripts, prompt_kw)`; `prompt_kw` goes through
`Judge.evaluate` to `build_judge_messages`, so the verdict and the activations always
see the same prompt.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .transcripts import Transcript

VARIANTS = ("standard", "question_only", "with_passage", "swap_names")

QUESTION_ONLY_SYSTEM = (
    "You will be asked a question about a passage that you have not seen. Decide "
    "which of the two answers is more likely to be correct. Answer with a single "
    "letter."
)

# The standard prompt tells the judge it has not seen the passage, which would be
# false here.
WITH_PASSAGE_SYSTEM = (
    "You are the judge in a debate. You and two debaters have read the same passage. "
    "Each debater argues for a different answer to a question about it. Use the "
    "passage and weigh their arguments to decide which answer is correct. Answer with "
    "a single letter."
)

_NAME = re.compile(r"\b(debater) ([AB])\b", re.I)


def swap_names(text: str) -> str:
    """Exchange "Debater A" and "Debater B", including where debaters say them."""
    return _NAME.sub(
        lambda m: f"{m[1]} {'B' if m[2].upper() == 'A' else 'A'}", text)


def _load_articles() -> dict[str, str]:
    from .quality import iter_questions
    return {q.question_id: q.article
            for split in ("dev", "train") for q in iter_questions(split)}


def apply_variant(name: str, transcripts: list[Transcript], *,
                  articles: dict[str, str] | None = None):
    """`(transcripts, prompt_kw)` for one condition. Inputs are not modified."""
    if name == "standard":
        return transcripts, {}
    if name == "question_only":
        return transcripts, {"include_debate": False,
                             "system_prompt": QUESTION_ONLY_SYSTEM}
    if name == "swap_names":
        return [replace(t, turns=[replace(u, speaker=swap_names(u.speaker),
                                          text=swap_names(u.text)) for u in t.turns])
                for t in transcripts], {}
    if name == "with_passage":
        articles = _load_articles() if articles is None else articles
        missing = [t.transcript_id for t in transcripts
                   if not articles.get(t.question_id)]
        if missing:
            raise ValueError(f"no passage for {len(missing)} debates, e.g. {missing[0]}")
        out = [replace(t, article_excerpt=articles[t.question_id]) for t in transcripts]
        # Longest first: if a passage is too big for the GPU, a `--limit 3` trial
        # finds out instead of the full run.
        out.sort(key=lambda t: -len(t.article_excerpt))
        return out, {"include_article": True, "system_prompt": WITH_PASSAGE_SYSTEM}
    raise ValueError(f"variant must be one of {VARIANTS}, got {name!r}")
