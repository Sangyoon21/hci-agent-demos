# CostGuard: the overnight GPU run (real-data demo)

CostGuard watches overnight training runs while the engineer sleeps. Free rules read loss and GPU stats, the AI
judges only when a rule fires, plain code (the policy) decides, and nothing restarts without the engineer's tap.

**Live demo:** https://sangyoon21.github.io/hci-agent-demos/costguard/ (one HTML file, runs offline, real recorded DeepSeek answers)

The page is a fleet monitor: one tile per server (healthy / warning / error / paused) and a feed of messages to each
server's owner, sent the moment something goes wrong, with one-tap replies (restart with fix, undo, pause now).

## The night in the demo (10:14 PM to 7:14 AM, eight 8x A100 servers at $27.45/hr)

| Server | What really happened (real run + real GPU trace) | What CostGuard does |
|---|---|---|
| `a100-train-2` | lr 0.1 too high: val loss rises from 2.13, then the model collapses to the chance level (3.31); from step 34k, 100% of ReLU units are dead. GPUs stay ~92% busy. | Flags 1:46 AM. Health check rejects the 12 newest checkpoints, picks `step_6000`. Pauses 1:48. Fix `--lr 3e-3 --resume step_6000` was run for real: val 1.81–1.85. |
| `a100-train-1` | Healthy. Full validation pass (217 batches) 12:53–1:26 AM; GPU drops to 0%. | Flags 1:13 AM, AI: it's an eval, keep. A fixed-threshold script would have killed it at 1:08. |
| `a100-train-3` | Finished at 2:03 AM; real GPUs then sit at 0% until 7:36 AM. | Final checkpoint verified, paused 2:35. |
| `a100-train-4` | Real Philly job whose GPUs went to 0% at 11:58 PM and stayed allocated (later ended Failed); log stops. | Flags 12:18 AM (no output, GPUs idle, process alive). Relaunch from `step_20000` repeats only 800 steps. |
| `a100-train-5` | Healthy all night. | Nothing. No rule fires, no AI call. |
| `a100-train-6` | lr 0.03: val loss rises for hours, then goes past chance. | 1:14 AM: AI unsure (confidence 0.6) → notify only. 3:56 AM: at chance → pause. Fix from `step_10000` was run for real: val 1.84–1.93. |
| `a100-train-7` | Healthy, but its sleep budget cap is $150. | Cap reached 3:42 AM → newest healthy checkpoint verified → paused. |
| `a100-train-8` | Second real collapse (seed 5), but locked "do not kill". | Policy blocks the pause; the morning message reports $160 billed after the flag and the healthy checkpoint. |

Without CostGuard: $1,976. With CostGuard: $1,325 ($652 avoided, 7 AI calls, about $0.01 of AI). Engineer controls:
"do not kill" lock and sleep budget cap per server (set before sleeping), Approve / Whitelist / Undo, and
Pause now / Keep for runs the AI was unsure about.

## What's real

| Piece | Status | Source |
|---|---|---|
| Training loss, val loss, grad norm, lr | **Real** | `pipeline/train_charlm.py`: char-level MLP language model (numpy, Adam, fp16-rounded matmuls) on Tiny Shakespeare |
| Checkpoints and their health (NaN, dead units, val loss) | **Real** | every checkpoint file re-loaded and re-evaluated in `pipeline/build_scenario.py` |
| The 1-line fix | **Real** | resumed run `--lr 3e-3 --resume step_6000` |
| Slow eval | **Real** | full validation pass on the real step-16000 checkpoint |
| GPU utilization | **Real** | per-minute `nvidia-smi` from 3 jobs in the Microsoft Philly trace (Jeon et al., ATC'19), via `pipeline/philly_extract.py` |
| Clock mapping | **Chosen** | the runs ran on a CPU in seconds, so their steps are spread evenly over the night (steps/min shown in the demo) |
| Price | **Public list price** | AWS p4de.24xlarge, $27.45/hr on-demand (us-east-1); check before quoting |
| AI answers | **Real, recorded** | each judge prompt sent once to DeepSeek (`deepseek-chat`, temperature 0) by `pipeline/record_ai.py`; answers in `data/ai_recorded.json` and replayed, since a public page can't hold an API key. Plain code decides from verdict + confidence |
| Cloud API, phone message, IAM | **Simulated** | |

We could not make this small model produce a literal NaN (we tried SGD, Adam, fp16-rounded matmuls, ReLU and tanh,
learning rates up to 30). It fails the way small models do: the loss blows up and the network dies. NaN is the
extreme version of the same "still billing, no longer learning" failure.

## Real numbers from the Philly trace (117,325 jobs, Aug–Dec 2017)

* 33% of all GPU-hours went to jobs that ended **Failed**, 33% to jobs that were **Killed**, and 34% to jobs that passed.
* Of 140 overnight 8-GPU jobs (launched 8 PM–midnight, 5–30 h long), **73 (52%)** held all 8 GPUs under 5% busy for
  an hour or more, and **25%** of their GPU-minutes were under 5%. That excludes 14 jobs that read 0% nearly all
  night, which may be monitoring gaps. With them included: 87 of 154 jobs (56%) and 29.5%.

## Rebuild everything

```bash
# 1. raw data (outside the repo, ~1 GB)
mkdir -p ../costguard-datasets/{philly,shakespeare}
curl -L -o ../costguard-datasets/philly/trace-data.tar.gz \
  https://media.githubusercontent.com/media/msr-fiddle/philly-traces/master/trace-data.tar.gz
tar -xzf ../costguard-datasets/philly/trace-data.tar.gz -C ../costguard-datasets/philly \
  trace-data/cluster_job_log trace-data/cluster_machine_list        # gpu_util is streamed, not unpacked
curl -L -o ../costguard-datasets/shakespeare/input.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
pip install numpy pandas

# 2. real GPU traces
python pipeline/philly_extract.py --philly ../costguard-datasets/philly --out ../costguard-datasets/philly/extract

# 3. real training runs (each takes well under a minute on a laptop CPU)
R=../costguard-datasets/runs; C="--optim adam --precision fp16 --ckpt-every 2000 --eval-every 5000"
python pipeline/train_charlm.py $C --act relu --lr 0.1   --steps 100000 --out $R/relu01          # collapses
python pipeline/train_charlm.py $C --act relu --lr 0.003 --steps 60000 --resume $R/relu01/ckpt/step_6000.npz --out $R/relu01_fix_lr0003
python pipeline/train_charlm.py $C --act relu --lr 0.003 --steps 60000  --out $R/relu0003        # slow-eval run
python pipeline/train_charlm.py $C --act tanh --lr 0.003 --steps 60000  --out $R/tanh0003        # finishes early
python pipeline/train_charlm.py $C --act tanh --lr 0.003 --steps 60000 --seed 21 --out $R/tanh0003_s21  # hangs (log cut)
python pipeline/train_charlm.py $C --act relu --lr 0.003 --steps 60000 --seed 7  --out $R/relu0003_s7   # healthy
python pipeline/train_charlm.py $C --act relu --lr 0.003 --steps 60000 --seed 11 --out $R/relu0003_s11  # budget cap
python pipeline/train_charlm.py $C --act relu --lr 0.1 --steps 100000 --seed 5  --out $R/relu01_s5      # locked collapse
python pipeline/train_charlm.py $C --act tanh --lr 0.03  --steps 60000          --out $R/tanh003        # drifts
python pipeline/train_charlm.py $C --act tanh --lr 0.003 --steps 60000 --resume $R/tanh003/ckpt/step_10000.npz --out $R/tanh003_fix

# 4. real AI answers (needs a key in the environment; never commit it)
# dump each flag's prompt from the built page (promptFor in web/template.html) into data/ai_prompts.json,
# e.g. with a headless browser; then:
DEEPSEEK_API_KEY=... python pipeline/record_ai.py

# 5. scenario + page
python pipeline/build_scenario.py --datasets ../costguard-datasets --out data/scenario.json
python web/build.py         # -> web/costguard.html
```

## Files

| Path | What |
|---|---|
| `pipeline/train_charlm.py` | the real training runs |
| `pipeline/philly_extract.py` | Philly job stats + per-minute GPU util for overnight 8-GPU jobs |
| `pipeline/build_scenario.py` | maps runs and GPU traces onto the night, runs the watcher rules, checks checkpoint health |
| `data/scenario.json` | everything the page shows |
| `web/template.html` | the demo: rules → AI → checkpoint check → policy → action, morning message |
| `legacy/` | the earlier idle-machine prototype (Streamlit, live Claude option), kept as it was |
