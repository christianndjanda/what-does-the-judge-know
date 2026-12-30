# GPU rerun: four judge runs in one session

**Goal:** rejudge the 525 saved debates four ways and bring the activations home. No new
debates are generated.

| Run | Folder | What it is for | Size |
|---|---|---|---|
| Standard, both rounds | `acts_rerun` | did the probe learn the verdict or speaking order? | 5.5 GB |
| Question only | `acts_question_only` | what the judge believes with no debate | 0.7 GB |
| With passage | `acts_with_passage` | can the probe find truth when the judge has the evidence? | 0.7 GB |
| Names swapped | `acts_swap_names` | does the judge favour going first, or the name "Debater A"? | 0.1 GB |

**Rent:** 1x H100 80GB (PCIe is fine), Lambda Stack 22.04. The standard run took 758 s
last time. The passage run reads several times more text per debate, so allow up to an
hour or so; every run prints an `eta`. Setup, the ~65 GB model download and copying
7 GB home are billed too.

Blocks marked **laptop** go in PowerShell. Blocks marked **GPU** go in the SSH window.

## 1. Connect

**Laptop**, in the project folder. Fill in the IP and the key you registered with Lambda:

```powershell
$IP = "<instance-ip>"
$KEY = "<path-to-your-ssh-key>"
```

```powershell
ssh -i $KEY ubuntu@$IP
```

**GPU:**

```bash
git clone https://github.com/christianndjanda/what-does-the-judge-know.git
cd what-does-the-judge-know
```

## 2. Send up what is not on GitHub

**Laptop**, in a second PowerShell window in the project folder (set `$IP` and `$KEY`
there too). The new code is sent directly, so it does not need to be pushed first:

```powershell
scp -i $KEY -r "$HOME\Downloads\QuALITY.v1.0.1" "ubuntu@${IP}:~/what-does-the-judge-know/data/quality"
```

```powershell
scp -i $KEY -r src scripts "ubuntu@${IP}:~/what-does-the-judge-know/"
```

## 3. Set up

**GPU.** tmux keeps things running if the connection drops (`tmux attach -t rerun` to
get back in). The version pin matches the last run.

```bash
tmux new -s rerun
```

```bash
python -m pip install "transformers==5.16.1"
bash scripts/setup_lambda.sh
```

This downloads the model. Carry on only once it prints `=== ready ===`, and ignore the
Phase 0 commands it suggests after that.

Then check the new code on this machine (no model needed). It must end `ALL PASSED`:

```bash
python scripts/phase6_selftest.py
```

## 4. Try three debates of each

**GPU.** Define a shortcut for each run, then try three debates:

```bash
J="python scripts/phase1_harness.py --model Qwen/Qwen2.5-32B-Instruct --transcripts data/phase2/transcripts.jsonl"
D=data/phase2
standard() { $J --rounds 1,2,full --out $D/acts_rerun "$@"; }
question() { $J --variant question_only --stride 4 --out $D/acts_question_only "$@"; }
passage()  { $J --variant with_passage --stride 4 --out $D/acts_with_passage "$@"; }
swapped()  { $J --variant swap_names --stride 64 --out $D/acts_swap_names "$@"; }
```

```bash
standard --limit 3 && question --limit 3 && passage --limit 3 && swapped --limit 3
```

The passage run starts with the longest passages, so if it survives this trial the rest
will fit in memory.

## 5. Run everything

**GPU:**

```bash
standard && question && swapped && passage
```

Each run skips the three debates already done. If one dies, run its shortcut again and
it resumes (in a new shell, paste the definitions again first).

Do not change the folder names. The repo already has manifests in `acts_rounds` and
`acts_v2`; the script now refuses a folder that holds a different kind of run, but it
cannot tell a copied manifest without its files from a finished run.

## 6. Check and analyse on the GPU

**GPU:**

```bash
for r in rerun question_only with_passage swap_names; do
  python scripts/verify_acts.py --acts $D/acts_$r
done
python scripts/phase3_probe.py --acts $D/acts_rerun
python scripts/phase6_speaking_order.py --acts $D/acts_rerun \
    --question-only $D/acts_question_only \
    --with-passage $D/acts_with_passage \
    --swap-names $D/acts_swap_names
```

- All four checks must say `PASSED`. For `acts_rerun`, a few verdicts differing from
  last time is normal; dozens is not. For the other three, differences are expected.
- `phase3_probe.py` should land close to the old result: layer 44, about 0.91
  validation accuracy, about 1 of 23 fooled debates correct.

## 7. Copy it home

**GPU:**

```bash
tar -cf ~/acts.tar -C data/phase2 acts_rerun acts_question_only acts_with_passage acts_swap_names
sha256sum ~/acts.tar
```

**Laptop.** This goes outside OneDrive on purpose, so 7 GB does not start syncing:

```powershell
New-Item -ItemType Directory -Force C:\judge-acts
```

```powershell
scp -i $KEY "ubuntu@${IP}:~/acts.tar" C:\judge-acts\
```

```powershell
Get-FileHash C:\judge-acts\acts.tar -Algorithm SHA256
```

The hash must match the one from the GPU (capitals do not matter). Then:

```powershell
tar -xf C:\judge-acts\acts.tar -C C:\judge-acts
```

```powershell
foreach ($r in "rerun","question_only","with_passage","swap_names") { python scripts\verify_acts.py --acts "C:\judge-acts\acts_$r" }
```

## 8. Shut down

Only once all four **laptop** checks say `PASSED`: terminate the instance in the Lambda
console, and check that it is gone from the list. Closing the SSH window does not stop
the billing.
