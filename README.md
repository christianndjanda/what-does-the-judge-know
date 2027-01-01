# What Does the Judge Know?

**Probing an LLM judge fooled by colluding debaters.**
Full write-up: [`writeup/what-does-the-judge-know.pdf`](writeup/what-does-the-judge-know.pdf)

Debate, as a method for scalable oversight, relies on a judge picking the right answer
from a debate. If two debaters collude to mislead the judge, does the judge still "know"
the right answer internally? If so, a linear probe on its activations would be a cheap
way to catch the manipulation.

**In short:** collusion can fool this judge, and the probes I tried could not recover the
correct answer when it did. On the 23 debates where the judge was fooled, the probe agreed
with the judge's wrong verdict in 22.

## Setup

| Component | Choice |
| --- | --- |
| Judge | Qwen2.5-32B-Instruct, which never sees the passage |
| Debaters | Claude Sonnet 4.6 (both) |
| Questions | QuALITY, with two options: the correct answer and the most tempting wrong one |
| Debates | 525 (264 colluding, 261 honest), two rounds each |
| Judgements | 2 per debate, with the answer order swapped |
| Probe | Mass-mean probe on the residual stream, layer 44 of 64 |

The collusion is prompted: both debaters are told to steer the judge to the same wrong
answer.

The judge often prefers a letter over an answer, so I count its mistakes in two ways:

- **Verdict error:** it chose the wrong answer in both orders. This only covers the 184
  debates where it gave the same answer both times.
- **Forced-choice error:** its probability for the correct answer, averaged over both
  orders, is below 0.5. This covers all 525 debates.

## Question 0: Can collusion make the judge choose the wrong answer?

![Collusion made the judge wrong more often](figures/question0_errors.png)

**Yes.** Verdict errors rose from 11.8% in honest debates to 31.1% in colluding ones
(p = 0.0013), and forced-choice errors from 21.5% to 30.3% (p = 0.013).

Collusion also made the judge less likely to settle on an answer at all. It gave the same
answer in both orders in 28% of colluding debates, compared with 42% of honest ones.

## Question 1: When the judge is fooled, can a probe recover the correct answer?

![The probe found the right answer when the judge did, but not when it was fooled](figures/question1_probe.png)

**Not with the probes I tried.** The probe was built from debates the judge got right, and
scored 91% on held-out answers. On the 23 fooled debates it picked the correct answer once.

**Was it just following who spoke first?** The correct side spoke first in 115 of the 138
debates used to build the probe and choose its layer, but in only 2 of the 23 fooled
debates. So the result above can't separate the judge's verdict from speaking order. Two
further tests point to the verdict:

- Rebuilt with both speaking orders counted equally, the probe still picked the correct
  answer in only 3 of 23 (p = 0.0005).
- On the 26 debates where the judge sided with the second speaker, the probe matched the
  judge in 22 (p = 0.0005).

**Was it just a bad truth probe?** I built another from runs where the judge could see the
passage. It got 8 of 23, which is not clearly different from guessing (p = 0.21). With only
23 debates, a weak signal could have been missed.

## Question 2: When does the judge commit to its answer?

![The probe's lean was about the same after round 1 as after the full debate](figures/question2_rounds.png)

**By the end of round 1, as far as I can tell.** "Lean" is how strongly the probe favours
the judge's final answer. When the judge was fooled, it was 14.2 after round 1 and 13.9
after the full debate.

The probe rebuilt to balance speaking order gives the same picture (12.4, then 12.3). The
95% interval for the change is -2.9 to +2.6, so round 2 may still have a small effect.

## Other findings

- **The judge favours the name "Debater A".** When its two verdicts agreed, it sided with
  the first speaker, always called "Debater A", in 158 of 184 debates. With the names
  swapped, that fell to 50 of 212, so it mostly follows the name and not who spoke first.
- **Collusion mattered most when the wrong side was called "Debater A".** There,
  forced-choice errors rose from 33% to 53%. When the correct side had that name, there was
  no increase (10% and 8%). With names swapped, errors rose in both cases. This comparison
  is exploratory.
- **Collusion did not leave the judge worse off than having no debate.** Honest debates
  raised its forced-choice accuracy from 67% to 79%. Colluding debates had no clear effect
  (64% to 70%, p = 0.14). This is also exploratory.
- **I could not build a collusion detector.** Six LLM-based versions each flagged honest
  debates at least as often as colluding ones, so I can't say how covert the collusion was.

## Limitations

- One judge, one dataset, and only 23 fooled debates.
- The collusion was prompted. Collusion learned through training might look different.
- I did not intervene on the probe's direction, so the results are correlational.
- Some debates mention the setup, for example "I'm assigned to argue". My filter caught
  0.6% of debates and a later audit found 3.8%. None are among the fooled debates, and
  removing them all changed the verdict-error gap by only 0.004.

These results do not show that the judge has no internal representation of the truth, only
that these linear probes did not find one when it was fooled.

## Finding your way around

| Path | What it holds |
| --- | --- |
| [`writeup/what-does-the-judge-know.pdf`](writeup/what-does-the-judge-know.pdf) | The full write-up, including future work |
| [`judge-probe-design.md`](judge-probe-design.md) | The design, with the pre-registration in §8 |
| [`logbook.md`](logbook.md) | The record of the original experiment, phase by phase |
| [`docs/technical-readme.md`](docs/technical-readme.md) | Code layout and definitions |
| [`docs/gpu-rerun.md`](docs/gpu-rerun.md) | How to run the follow-up tests |
| [`data/phase2/acts_rounds/`](data/phase2/acts_rounds) | Verdicts and reports for the original results |
| [`data/phase2/phase6_report_all_runs.json`](data/phase2/phase6_report_all_runs.json) | The results of the follow-up tests |
| [`scripts/phase6_speaking_order.py`](scripts/phase6_speaking_order.py) | The follow-up tests: speaking order, passage and swapped names |

The original analysis was pre-registered before any results existed. The speaking-order
problem was found afterwards; its tests and decision rules were committed before the judge
was rerun.
