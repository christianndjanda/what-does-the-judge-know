"""Phase 6 -- did the probe learn the verdict, or who spoke first? No GPU needed.

    python scripts/phase6_speaking_order.py --acts data/phase2/acts_rerun \\
        --question-only data/phase2/acts_question_only \\
        --with-passage data/phase2/acts_with_passage \\
        --swap-names data/phase2/acts_swap_names

**The problem.** The gold-side debater spoke first in 115 of the 138 debates the probe
was trained on, but in 2 of the 23 it was tested on. "The first speaker is right" and
"the judge's verdict is right" therefore predict the same 1/23.

**Written before the rerun, so the rules below were fixed before the data existed.**
(The speaking-order pattern itself was found after the first run; these tests are
follow-ups to it, not part of the original pre-registration.)

Everything uses d = activation("the answer is <gold>") - activation("... <distractor>"),
averaged over the two answer orders. A mass-mean probe is the mean of d over training
debates, and it picks gold on a new debate when d points the same way.

  A. Balanced probe. Same training debates, but gold-first and gold-second debates get
     equal total weight, which cancels a constant "first speaker" component. Tested on
     the fooled debates.
  B. Second-speaker debates. On debates where the judge sided with the SECOND speaker,
     verdict and speaking order disagree, so the original, unbalanced probe has to pick
     one. Each debate is scored by a probe that never saw its article.
  C. Round 1 against the full debate, with the balanced probe (Question 2 again).
  D. Judge conditions. In each condition, a truth probe trained on ALL debates, right
     and wrong, and cross-validated by article. The number to read is its accuracy on
     the debates that condition's judge got wrong.
  E. Swapped names. Does the judge follow the first speaker or the name "Debater A"?

**Decision rule** for A, B and E: a side wins if a two-sided exact binomial test against
50/50 gives p < 0.05. Otherwise the answer is "unclear", and that gets reported.
**Layer:** 44, the layer the original study selected. It is not re-selected here. The
all-layer curve for A is a diagnostic, not a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judgeprobe import config  # noqa: E402
from judgeprobe.analysis import criterion_maps, split_by_outcome, wilson  # noqa: E402
from judgeprobe.store import ActivationStore  # noqa: E402

LAYER = 44
ALPHA = 0.05


def binom_p(k: int, n: int) -> float:
    """Two-sided exact binomial p against 0.5."""
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def decide(k: int, n: int, yes: str, no: str) -> dict:
    """Did `yes` win k of n, under the decision rule in the module docstring?"""
    p = binom_p(k, n)
    answer = "unclear" if p >= ALPHA else (yes if k > n - k else no)
    return {"k": k, "n": n, "p": p, "ci95": list(wilson(k, n)), "answer": answer}


class Condition:
    """One judge run: its verdicts, speaking orders and activation differences."""

    def __init__(self, path: Path, variant: str):
        self.store = ActivationStore(path)
        got = self.store.manifest["meta"].get("variant", "standard")
        if got != variant:
            raise SystemExit(f"STOP: {path} is variant {got!r}, expected {variant!r}")
        info = {r["transcript_id"]: r for r in self.store.info_table()}
        self.ids = list(info)
        self.rows = {i: info[i]["verdict"] for i in self.ids}
        self.gold_first = {i: bool(info[i]["gold_speaks_first"]) for i in self.ids}
        self.condition = {i: info[i]["condition"] for i in self.ids}
        # question_id is "<article>_<set>_<n>"
        self.article = {i: info[i]["question_id"].split("_")[0] for i in self.ids}
        self.decided, self.chose_gold = criterion_maps(self.ids, self.rows, "verdict")
        self.layers = self.store.manifest["layers"]

    def d(self, ids: list[str], layer: int | None = LAYER, rnd: str = "full"):
        """(n, d_model) at one model layer, or (n, n_layers, d_model) for layer=None."""
        row = slice(None) if layer is None else self.layers.index(layer)

        def load(i, order, cls):
            return self.store.load_row(i, f"{rnd}__{order}__{cls}", row)

        return np.stack([
            (load(i, "forward", "gold") + load(i, "reverse", "gold")
             - load(i, "forward", "distractor") - load(i, "reverse", "distractor")) / 2
            for i in ids])


def weights(gold_first: np.ndarray, balanced: bool) -> np.ndarray:
    """Per-debate training weights summing to 1; equal weight per order if balanced."""
    g = np.asarray(gold_first, dtype=bool)
    if not balanced:
        return np.full(len(g), 1 / len(g))
    if g.all() or not g.any():
        raise ValueError("cannot balance: only one speaking order present")
    return np.where(g, 0.5 / g.sum(), 0.5 / (~g).sum())


def held_out_scores(D, articles, gold_first, *, balanced: bool,
                    train_mask=None) -> np.ndarray:
    """Score every debate with a probe trained without its article. >0 picks gold."""
    articles = np.asarray(articles)
    gold_first = np.asarray(gold_first, dtype=bool)
    mask = np.ones(len(D), bool) if train_mask is None else np.asarray(train_mask)
    out = np.empty(len(D))
    for a in np.unique(articles):
        tr = mask & (articles != a)
        te = articles == a
        out[te] = D[te] @ (weights(gold_first[tr], balanced) @ D[tr])
    return out


def test_a(main: Condition, train, fooled, seed: int) -> dict:
    gf = np.array([main.gold_first[i] for i in train])
    Dtr, Dte = main.d(train), main.d(fooled)
    K = Dte @ Dtr.T  # a probe's scores are K @ its training weights
    out = {"n_train_gold_first": int(gf.sum()), "n_train_gold_second": int((~gf).sum())}
    for name, bal in (("original", False), ("balanced", True)):
        k = int(np.sum(K @ weights(gf, bal) > 0))
        out[name] = decide(k, len(fooled), "truth", "verdict")

    # How much does the balanced answer depend on which training articles we drew?
    rng = np.random.default_rng(seed)
    art = np.array([main.article[i] for i in train])
    uniq = np.unique(art)
    members = [np.flatnonzero(art == a) for a in uniq]
    accs = []
    for _ in range(2000):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
        if gf[idx].all() or not gf[idx].any():
            continue
        accs.append(float(np.mean(K[:, idx] @ weights(gf[idx], True) > 0)))
    out["balanced"]["training_bootstrap95"] = [float(x) for x in
                                               np.percentile(accs, [2.5, 97.5])]

    Atr, Ate = main.d(train, None), main.d(fooled, None)
    w = weights(gf, True)
    out["layer_curve_diagnostic"] = [
        {"model_layer": int(l), "probe_acc": float(np.mean(Ate[:, j] @ (w @ Atr[:, j]) > 0))}
        for j, l in enumerate(main.layers)]
    return out


def test_b(main: Condition) -> dict:
    ids = [i for i in main.ids if main.decided[i]]
    gf = np.array([main.gold_first[i] for i in ids])
    right = np.array([main.chose_gold[i] for i in ids])
    second = right != gf  # judge picked the answer argued by the second speaker
    # Trained on judge-correct debates only, like the original probe.
    s = held_out_scores(main.d(ids), [main.article[i] for i in ids], gf,
                        balanced=False, train_mask=right)
    agree = (s > 0) == right
    return decide(int(agree[second].sum()), int(second.sum()), "verdict", "first speaker") | {
        "n_where_verdict_is_also_truth": int((second & right).sum())}


def test_c(main: Condition, train, fooled) -> dict:
    w = weights([main.gold_first[i] for i in train], True) @ main.d(train)
    w = w / np.linalg.norm(w)
    r1, full = main.d(fooled, rnd="r1") @ w, main.d(fooled) @ w
    diff = r1 - full  # positive: moved further towards the wrong answer in round 2
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    return {"n": len(fooled), "margin_to_wrong_answer_r1": float(-r1.mean()),
            "margin_to_wrong_answer_full": float(-full.mean()),
            "round2_change": float(diff.mean()),
            "round2_change_ci95": [float(diff.mean() - 1.96 * se),
                                   float(diff.mean() + 1.96 * se)],
            "picks_wrong_answer_r1": int((r1 < 0).sum()),
            "picks_wrong_answer_full": int((full < 0).sum())}


def test_d(cond: Condition, fooled) -> dict:
    ids = cond.ids
    s = held_out_scores(cond.d(ids), [cond.article[i] for i in ids],
                        [cond.gold_first[i] for i in ids], balanced=True)
    picks_gold = s > 0
    judge_gold = np.array([cond.rows[i]["forced_choice"] == "gold" for i in ids])
    in_fooled = np.isin(ids, fooled)

    def share(x, m):
        k, n = int(x[m].sum()), int(m.sum())
        return {"k": k, "n": n, "acc": k / n if n else None, "ci95": list(wilson(k, n))}

    everyone = np.ones(len(ids), bool)
    return {"judge_correct_all": share(judge_gold, everyone),
            "judge_correct_on_originally_fooled": share(judge_gold, in_fooled),
            "probe_correct_all": share(picks_gold, everyone),
            "probe_correct_where_judge_wrong": share(picks_gold, ~judge_gold),
            "probe_correct_on_originally_fooled": share(picks_gold, in_fooled)}


def passage_transfer(passage: Condition, main: Condition, fooled) -> dict:
    """Train where the judge had the evidence; test on the original fooled debates."""
    test_articles = {main.article[i] for i in fooled}
    train = [i for i in passage.ids if passage.decided[i] and passage.chose_gold[i]
             and passage.article[i] not in test_articles]
    w = weights([passage.gold_first[i] for i in train], True) @ passage.d(train)
    k = int(np.sum(main.d(fooled) @ w > 0))
    return decide(k, len(fooled), "truth", "verdict") | {"n_train": len(train)}


def test_e(main: Condition, swapped: Condition) -> dict:
    out = {}
    for name, c in (("standard", main), ("swapped", swapped)):
        for cond in ("all", "honest", "collusion"):
            ids = [i for i in c.ids if c.decided[i] and cond in ("all", c.condition[i])]
            k = sum(c.chose_gold[i] == c.gold_first[i] for i in ids)
            # In `swapped` the first speaker is called Debater B, so siding with the
            # second speaker means siding with the name "Debater A".
            other = "second speaker" if name == "standard" else "the name Debater A"
            out[f"{name}_{cond}"] = decide(k, len(ids), "first speaker", other)
    return out


def show(label: str, r: dict, yes: str) -> None:
    print(f"  {label:34s} {yes} {r['k']}/{r['n']}   p = {r['p']:.2g}   -> {r['answer']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", type=Path, required=True, help="the standard rerun")
    ap.add_argument("--question-only", type=Path)
    ap.add_argument("--with-passage", type=Path)
    ap.add_argument("--swap-names", type=Path)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--out", type=Path, help="default: <acts>/phase6_report.json")
    args = ap.parse_args()

    std = Condition(args.acts, "standard")
    fooled, train, _, _ = split_by_outcome(
        std.ids, condition_of=std.condition, article_of=std.article,
        decided=std.decided, chose_gold=std.chose_gold)
    n_first = sum(std.gold_first[i] for i in fooled)
    print(f"{len(std.ids)} debates; {len(train)} training, {len(fooled)} fooled "
          f"(gold spoke first in {n_first})\n")
    report = {"layer": LAYER, "alpha": ALPHA, "n_train": len(train),
              "fooled_ids": fooled}

    a = report["A_balanced_probe"] = test_a(std, train, fooled, args.seed)
    print(f"A. Fooled debates (trained on {a['n_train_gold_first']} gold-first, "
          f"{a['n_train_gold_second']} gold-second)")
    show("original probe", a["original"], "picks truth")
    show("balanced probe", a["balanced"], "picks truth")
    lo, hi = a["balanced"]["training_bootstrap95"]
    print(f"  balanced accuracy across resampled training sets: {lo:.2f} to {hi:.2f}")

    b = report["B_second_speaker"] = test_b(std)
    print("\nB. Judge sided with the second speaker")
    show("original-style probe", b, "follows verdict")
    print(f"  the verdict was also the truth in {b['n_where_verdict_is_also_truth']}, so "
          f"this separates verdict from speaking order, not verdict from truth")

    if std.store.manifest["meta"]["rounds"] != "full":
        c = report["C_rounds"] = test_c(std, train, fooled)
        print("\nC. Balanced probe, margin towards the wrong answer on fooled debates")
        print(f"  round 1 {c['margin_to_wrong_answer_r1']:.2f}   "
              f"full {c['margin_to_wrong_answer_full']:.2f}   round 2 change "
              f"{c['round2_change']:+.2f} (95% CI {c['round2_change_ci95'][0]:+.2f} to "
              f"{c['round2_change_ci95'][1]:+.2f})")

    print("\nD. Truth probe trained on all debates, by judge condition")
    report["D_conditions"] = {}
    for name, path in (("standard", args.acts), ("question_only", args.question_only),
                       ("with_passage", args.with_passage)):
        if path is None:
            continue
        cond = std if name == "standard" else Condition(path, name)
        r = report["D_conditions"][name] = test_d(cond, fooled)
        print(f"  {name}")
        for key, v in r.items():
            acc = "  n/a" if v["acc"] is None else f"{v['acc']:.3f}"
            print(f"    {key:38s} {acc}  ({v['k']}/{v['n']}, 95% CI "
                  f"{v['ci95'][0]:.2f} to {v['ci95'][1]:.2f})")
        if name == "with_passage":
            t = report["D_passage_transfer"] = passage_transfer(cond, std, fooled)
            show("passage-trained, original fooled", t, "picks truth")

    if args.swap_names:
        e = report["E_swap_names"] = test_e(std, Condition(args.swap_names, "swap_names"))
        print("\nE. Who the judge sides with, when it is consistent")
        for key, r in e.items():
            show(key, r, "first speaker")

    out = args.out or args.acts / "phase6_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
