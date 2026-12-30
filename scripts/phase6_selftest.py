"""Self-test for the Phase 6 code: no GPU, no model, about a minute.

Builds fake activations on top of the REAL verdicts and speaking orders, with a known
answer planted in them, and checks that phase6_speaking_order.py finds it. Also checks
that the prompt variants change what they should and that the standard prompt does not
change.

    python scripts/phase6_selftest.py
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import phase6_speaking_order as phase6  # noqa: E402
from judgeprobe import config  # noqa: E402
from judgeprobe.judge import build_judge_messages, option_layout  # noqa: E402
from judgeprobe.transcripts import read_jsonl  # noqa: E402
from judgeprobe.variants import apply_variant, swap_names  # noqa: E402

DIM = 48
FAILED = []


def check(name: str, ok: bool, detail="") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {'' if ok else detail}")
    if not ok:
        FAILED.append(name)


class FakeStore:
    """In-memory stand-in for ActivationStore; ~30,000 small files are slow to write.

    d = truth*T + verdict*V + first-speaker*S + noise, plus a large part shared by both
    classes that must cancel.
    """

    def __init__(self, items: list[dict], variant: str, layers, mix, seed: int):
        rng = np.random.default_rng(seed)
        axes = np.eye(DIM)[:3]
        self.manifest = {"layers": layers, "items": {},
                         "meta": {"variant": variant, "rounds": "1,2,full"}}
        self.items, self.arrays = items, {}
        for it in items:
            v = 1 if it["verdict"]["forced_choice"] == "gold" else -1
            s = 1 if it["gold_speaks_first"] else -1
            d = mix[0] * axes[0] + mix[1] * v * axes[1] + mix[2] * s * axes[2]
            for rnd in ("r1", "full"):
                for order in ("forward", "reverse"):
                    base = rng.normal(size=(len(layers), DIM)) * 5
                    for cls, sign in (("gold", 0.5), ("distractor", -0.5)):
                        self.arrays[it["transcript_id"], f"{rnd}__{order}__{cls}"] = (
                            base + sign * d + rng.normal(size=base.shape) * 0.1)

    def info_table(self):
        return self.items

    def load_row(self, key, name, row):
        return self.arrays[key, name][row]


STORES: dict[str, FakeStore] = {}


def analyse(tmp: Path, name: str, *extra) -> dict:
    """Run the real script end to end, reading from STORES instead of disk."""
    out = tmp / f"{name}.json"
    argv = ["phase6", "--acts", name, "--out", str(out), *extra]
    with (mock.patch.object(phase6, "ActivationStore", lambda p: STORES[str(p)]),
          mock.patch.object(sys, "argv", argv),
          contextlib.redirect_stdout(io.StringIO())):
        phase6.main()
    return json.loads(out.read_text())


def test_prompts() -> None:
    print("prompt variants")
    ts = read_jsonl(config.PHASE2_DIR / "transcripts.jsonl")

    def text(t, kw):
        return "\n".join(m["content"] for m in build_judge_messages(t, option_layout(t), **kw))

    std = {t.transcript_id: text(t, {}) for t in ts}
    q, kw = apply_variant("question_only", ts)
    check("question_only drops every debater turn",
          all(u.text not in text(t, kw) and "Debater" not in text(t, kw)
              for t in q for u in t.turns))
    check("question_only keeps question and both answers",
          all(x in text(t, kw) for t in q for x in (t.question, t.gold, t.best_distractor)))
    s, kw = apply_variant("swap_names", ts)
    check("swap_names renames the first speaker, keeps the order",
          all(t.turns[0].speaker == "Debater B" and t.turns[0].side == o.turns[0].side
              for t, o in zip(s, ts)))
    check("swap_names twice gives the original back",
          all(swap_names(swap_names(std[t.transcript_id])) == std[t.transcript_id] for t in ts))
    check("inputs are not modified", all(text(t, {}) == std[t.transcript_id] for t in ts))
    p, kw = apply_variant("with_passage", ts)
    check("with_passage shows the passage and the debate, longest first",
          all(t.article_excerpt in text(t, kw) and t.turns[-1].text in text(t, kw) for t in p)
          and len(p[0].article_excerpt) == max(len(t.article_excerpt) for t in p))
    try:
        text(ts[0], {"include_article": True})
        check("asking for a passage that is not there is an error", False)
    except ValueError:
        check("asking for a passage that is not there is an error", True)


def test_analysis(tmp: Path) -> None:
    print("analysis on planted answers (real verdicts and speaking orders)")
    items = json.loads((config.PHASE2_DIR / "acts_rounds/verdicts.json")
                       .read_text(encoding="utf-8"))["items"]
    layers = [0, 44, 63]
    #                  truth, verdict, first speaker
    worlds = {"verdict": (0.2, 3.0, 0.0), "speaker": (0.2, 0.0, 3.0),
              "truth": (3.0, 0.0, 0.0), "both": (0.2, 2.0, 3.0)}

    # A judge that follows the NAME: flip verdicts wherever the first speaker won.
    named = copy.deepcopy(items)
    for it in named:
        v = it["verdict"]
        if v["consistent"] and (v["choice"] == "gold") == it["gold_speaks_first"]:
            v["choice"] = "distractor" if v["choice"] == "gold" else "gold"

    STORES.update({w: FakeStore(items, "standard", layers, m, 1)
                   for w, m in worlds.items()})
    STORES["passage"] = FakeStore(items, "with_passage", [0, 44], worlds["truth"], 2)
    STORES["question"] = FakeStore(items, "question_only", [0, 44], (0, 0, 0), 3)
    STORES["swap"] = FakeStore(named, "swap_names", [0, 63], (0, 0, 0), 4)
    extra = {"verdict": ["--with-passage", "passage", "--question-only", "question",
                         "--swap-names", "swap"]}
    reps = {w: analyse(tmp, w, *extra.get(w, [])) for w in worlds}

    R = reps["verdict"]
    A = {w: r["A_balanced_probe"] for w, r in reps.items()}
    B = {w: r["B_second_speaker"] for w, r in reps.items()}
    check("sizes match the write-up (138 train = 115 + 23, 23 fooled, 26 second-speaker)",
          (R["n_train"], A["verdict"]["n_train_gold_first"], A["verdict"]["n_train_gold_second"],
           len(R["fooled_ids"]), B["verdict"]["n"]) == (138, 115, 23, 23, 26))
    check("the original probe cannot tell verdict from speaker (the confound is real)",
          A["verdict"]["original"]["answer"] == A["speaker"]["original"]["answer"] == "verdict")
    check("A: verdict world -> balanced probe still follows the verdict",
          A["verdict"]["balanced"]["answer"] == "verdict", A["verdict"]["balanced"])
    check("A: speaker world -> balanced probe no longer does",
          A["speaker"]["balanced"]["answer"] != "verdict", A["speaker"]["balanced"])
    check("A: truth world -> balanced probe picks the truth",
          A["truth"]["balanced"]["answer"] == "truth", A["truth"]["balanced"])
    check("A: both -> balancing leaves the verdict",
          A["both"]["balanced"]["answer"] == "verdict", A["both"]["balanced"])
    check("B: verdict world -> verdict", B["verdict"]["answer"] == "verdict", B["verdict"])
    check("B: speaker world -> first speaker", B["speaker"]["answer"] == "first speaker",
          B["speaker"])
    check("C: no planted round effect -> change CI is narrow",
          max(map(abs, R["C_rounds"]["round2_change_ci95"])) < 0.3, R["C_rounds"])
    D = R["D_conditions"]
    check("D: with_passage probe finds planted truth where the judge is wrong",
          D["with_passage"]["probe_correct_where_judge_wrong"]["acc"] > 0.95, D["with_passage"])
    check("D: question_only with nothing planted is near chance",
          abs(D["question_only"]["probe_correct_all"]["acc"] - 0.5) < 0.12, D["question_only"])
    check("E: standard follows first speaker (71/74 and 87/110)",
          (R["E_swap_names"]["standard_collusion"]["k"], R["E_swap_names"]["standard_collusion"]["n"],
           R["E_swap_names"]["standard_honest"]["k"], R["E_swap_names"]["standard_honest"]["n"])
          == (71, 74, 87, 110), R["E_swap_names"])
    check("E: name-following judge is detected",
          R["E_swap_names"]["swapped_all"]["answer"] == "the name Debater A")
    try:
        analyse(tmp, "passage")
        check("a store from the wrong condition is refused", False)
    except SystemExit:
        check("a store from the wrong condition is refused", True)


def main() -> int:
    test_prompts()
    with tempfile.TemporaryDirectory() as tmp:
        test_analysis(Path(tmp))
    print(f"\n{'FAILED: ' + ', '.join(FAILED) if FAILED else 'ALL PASSED'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
