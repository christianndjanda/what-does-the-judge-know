"""Check an activation store is complete before the GPU that made it is shut down.

Every array the manifest lists must exist, load, have the right shape and be finite.
Verdicts are then compared with an earlier run. For the standard variant a few
differences are expected (fp16 is not deterministic) and many would mean the setup
changed; for the other variants the prompt differs, so differences are the point.

Run it twice: on the GPU box, and again on the copy.

    python scripts/verify_acts.py --acts data/phase2/acts_rerun
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--reference", type=Path,
                    default=ROOT / "data/phase2/acts_rounds/verdicts.json")
    ap.add_argument("--d-model", type=int, default=5120)
    args = ap.parse_args()

    manifest = json.loads((args.acts / "manifest.json").read_text(encoding="utf-8"))
    items, meta = manifest["items"], manifest["meta"]
    shape = (len(manifest["layers"]), args.d_model)
    # Every debate has 2 rounds, so "1,2,full" is stored as r1 and full.
    rounds = ("full",) if meta["rounds"] == "full" else ("r1", "full")
    names = {f"{r}__{o}__{c}" for r in rounds
             for o in ("forward", "reverse") for c in ("gold", "distractor")}
    print(f"variant: {meta.get('variant', 'standard')}   rounds: {meta['rounds']}   "
          f"array shape: {shape}")
    ref = {r["transcript_id"]: r["verdict"] for r in
           json.loads(args.reference.read_text(encoding="utf-8"))["items"]}

    problems = [f"missing debate: {k}" for k in sorted(ref.keys() - items.keys())]
    problems += [f"unexpected debate: {k}" for k in sorted(items.keys() - ref.keys())]
    n_ok = 0
    for key, item in items.items():
        if set(item["files"]) != names:
            problems.append(f"{key}: has arrays {sorted(item['files'])}")
        for name in item["files"].values():
            try:
                arr = np.load(args.acts / name)
            except (OSError, ValueError, EOFError) as e:
                problems.append(f"{name}: {type(e).__name__}")
                continue
            if arr.shape != shape:
                problems.append(f"{name}: shape {arr.shape}")
            elif not np.isfinite(arr).all():
                problems.append(f"{name}: contains NaN or inf")
            else:
                n_ok += 1

    shared = items.keys() & ref.keys()
    changed = [k for k in shared
               if items[k]["info"]["verdict"]["choice"] != ref[k]["choice"]]
    print(f"debates: {len(items)} of {len(ref)}")
    print(f"good arrays: {n_ok} of {len(ref) * len(names)}")
    print(f"verdicts that differ from the reference run: {len(changed)} of {len(shared)}")
    for p in problems[:20]:
        print("  PROBLEM", p)
    if len(problems) > 20:
        print(f"  ... and {len(problems) - 20} more")
    print("FAILED: do not shut the GPU down" if problems else "PASSED")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
