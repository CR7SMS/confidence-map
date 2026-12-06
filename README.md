# confidence-map: Peer Check

**Does a second model's agreement make an LLM's confidence score more useful?**

An LLM's confidence score decides what gets auto-approved and what goes to a human.
This repo tests **Peer Check**: ask a second ("peer") model the same question and use
whether it agrees as an extra confidence signal, either as a fixed 50/50 average with the
answering model's stated confidence or as one more input to a fitted stack of the
model's own confidence signals.

Paper: *link to the final version goes here once it is out.*

## Main results

All numbers are AUROC differences (higher = the score separates right from wrong
answers better), in the "peer zone" where the two models are within 2 accuracy points
of each other. Intervals are 95% two-way cluster-bootstrap CIs (datasets x answering models).

| Test | Contrast | Result | Report |
|---|---|---|---|
| Main study (6 datasets, 7 models) | Peer Check vs the model's own signals | see Sections B-C | [`reports/v3_results.md`](reports/v3_results.md) |
| Held-out test 2 (12 new datasets, pre-registered) | stack + peer vs stack, frozen weights | +0.019 [-0.014, +0.053], **not confirmed** | [`reports/heldout2_results.md`](reports/heldout2_results.md) |
| Held-out test 3 (12 more new datasets, pre-registered) | stack + peer vs stack, cross-fitted | +0.033 [+0.014, +0.052], **confirmed** | [`reports/heldout3_results.md`](reports/heldout3_results.md) |

Same-budget control (one extra call to the answering model instead of the peer) and
robustness checks: [`reports/heldout3_resample.md`](reports/heldout3_resample.md),
[`reports/heldout3_robustness.md`](reports/heldout3_robustness.md).

## Repository map

| Folder | What is in it |
|---|---|
| [`reports/`](reports/README.md) | Every generated result the paper uses (Markdown + CSV). Start with its README. |
| `preregistration/` | The frozen plans for the three held-out tests and their dataset lists, committed before any API call on those datasets (see git history for the dates). |
| `analysis/` | Scripts that turn stored model outputs into the reports. No API calls. |
| `harness/` | Runs a (task, confidence method, model) combination and stores predictions. |
| `methods/` | Confidence methods: verbalized numeric, token logprobs, self-judge, self-consistency, adversarial critique, resample, and more. |
| `models/` | API clients (OpenAI, Anthropic, Gemini, OpenAI-compatible hosts such as DeepInfra). |
| `tasks/` | Dataset loaders and answer checkers. Public datasets only, downloaded on first use into `data/` (gitignored). |
| `cache/` | Raw model responses, so every result can be rebuilt without calling an API again. |
| `results/` | `runs.csv` (one row per run) and `predictions.parquet` (one row per item; stored with Git LFS, see below). |
| `tests/` | Unit tests (`pytest`). |
| `scripts/` | PowerShell batch scripts used to run the open-weight models. |

## Reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q                 # unit tests
.\.venv\Scripts\python.exe -m analysis.v3_results       # main study  -> reports/v3_results.md
.\.venv\Scripts\python.exe -m analysis.heldout2_prereg  # held-out 2  -> reports/heldout2_results.md
.\.venv\Scripts\python.exe -m analysis.heldout3_prereg  # held-out 3  -> reports/heldout3_results.md
```

The analysis scripts read `results/predictions.parquet` and `cache/` and make no API
calls. `predictions.parquet` (180 MB) is stored with [Git LFS](https://git-lfs.com):
run `git lfs install` once before cloning, or `git lfs pull` after, to get the real
file instead of a small pointer. To run new models, put API keys in `.env`
(gitignored: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`,
`DEEPINFRA_API_KEY`) and use `python -m harness.run --task <task> --method <method> --model <model> --n <n>`.

Earlier exploration (the original method x agent-type matrices, map versions, explore
rounds) has been removed from the working tree to keep it readable; it is still in the
git history.
