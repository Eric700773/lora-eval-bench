# gBench GSM8K Full Evaluation

EasyTune completed the full 1,319-sample GSM8K test split through Google DeepMind gBench Academic Static Eval and the local Qwen3.5-2B OpenAI-compatible Worker.

## Result

| Metric | Correct | Accuracy |
|---|---:|---:|
| Strict match | 434 / 1,319 | **32.9037%** |
| Flexible extraction | 733 / 1,319 | **55.5724%** |

The gBench native summary rounds these values to `32.90%` and `55.57%`. This is a real full-split result, not the earlier 10-sample engineering Gate. gBench reports `leaderboard_comparable=true` for this run.

## Frozen protocol

- gBench release: `v0.5.0`
- gBench commit: `c44210a87c0737d5c5dd87152d2277f48725f201`
- GitHub Release wheel SHA256: `be0fbd02d65ce9555ea6a167fcdba9825e6c96819f90f85825c44e7d111fb859`
- Python: `3.12.13`, isolated WSL environment with a complete dependency lock
- Suite: `gsm8k`
- Upstream protocol: `lm-evaluation-harness@d6de81643928d653435c431bae19945d41d32520`, `gsm8k_cot` v3
- Dataset: `openai/gsm8k`, `main`, `test`
- Dataset revision: `740312add88f781978c0658806c59bc2815b9866`
- Sample count: `1,319`, no limit and no shard
- Prompt: 8 fixed CoT exemplars as alternating user/assistant turns
- Decode: greedy, temperature `0`, seed `1234`, thinking disabled
- Official max tokens: `256`
- Stop: `Q:`, `</s>`, `<|im_end|>`
- Attempts / concurrency: `1 / 1`
- Local runtime: Qwen3.5-2B, NF4 4-bit

The run used the fixed Hugging Face dataset snapshot already present in the shared cache. The dataset revision, scorer revision and native canonical-sync provenance were retained.

## Integrity outcome

- Requested / completed / scorable: `1,319 / 1,319 / 1,319`
- Unique gBench sample keys: `1,319 / 1,319`
- Worker evidence aligned: `1,319 / 1,319`
- Complete rendered Prompt and input token evidence: `1,319 / 1,319`
- Frozen request parameters aligned: `1,319 / 1,319`
- Worker response hashes aligned with gBench traces: `1,319 / 1,319`
- Harness errors: `0`
- Engineering failures: `0`
- Native strict metric / exact item recomputation: `32.90% / 32.9037149356%`
- Parity: passed at gBench's native two-decimal reporting precision

Every evidence record was checked for the actual model ID, messages, temperature, `max_tokens`, stop list, seed and thinking flag before it was accepted as aligned.

## Response health

- Normal stop: `1,086`
- Length stop at the official 256-token cap: `233`
- Empty responses: `0`
- Failed or timed-out requests: `0`
- Over-context prompts: `0`
- Looping responses: `0`
- Genuinely truncated beyond the official protocol: `0`

The 233 official-cap replies were scored on the text received, exactly as the frozen gBench/lm-eval protocol specifies. They are model-behavior outcomes, not infrastructure failures.

## Evidence storage

The ignored local runtime storage retains:

```text
gBench document and 8-shot messages
-> OpenAI-compatible request parameters
-> Qwen rendered prompt
-> complete input token IDs and hashes
-> raw generated token IDs and text
-> OpenAI content and finish reason
-> gBench native sample trace
-> strict/flexible parser outputs
-> reference and per-item score
```

The database stores a compact item index and evidence paths. Full token evidence is read only for an opened item, keeping API and frontend payloads bounded. The entire native gBench timestamp directory, including `metadata.json`, `summary.json`, `eval_summary.csv` and the suite result JSON, remains archived locally.

## Identity

- EasyTune Subject ID: `f9bf9c4ba0a8f90b361ab945823dd00b02cfc45ef8f8476dc608f4d3b99bf32b`
- EasyTune Scaffold ID: `46479c45068a4bd13bf99f217870ce13f5cc865387bb438fecd32564598052b2`
- gBench native Subject ID: `sb_d940e5f0`
- gBench native Full Scaffold ID: `sc_32468e36`

EasyTune's identity contract additionally pins checkpoint, weight, model config, tokenizer, tokenizer config and chat-template hashes. gBench's native metadata explicitly reports that a remote endpoint cannot resolve checkpoint revision or quantization; the EasyTune coverage record supplies those local pins without altering the native artifact.

The 10-sample Gate and Full Run retain the same EasyTune model/protocol contract, while the comparison API separately rejects Gate-vs-Full attribution because their evaluation scopes differ. gBench's own scaffold ID also records the `--eval-limit` difference.

## Runtime

- gBench evaluation duration: `9,094.28` seconds, about 2 hours 31 minutes 34 seconds
- Batch/concurrency: `1`
- Backend execution: controlled asynchronous WSL Worker
- Native process exit code: `0`

## Comparison boundary

This result must not be placed on the same regression curve as the existing lm-eval GSM8K Run. The lm-eval result uses 5-shot, a 512-token generation budget and `#### N` extraction; this gBench result uses 8-shot CoT, an official 256-token cap and `The answer is N.` strict extraction. Subject changes are attributable only while Scaffold and evaluation scope remain fixed.

## Test-set boundary

Official GSM8K test badcases are analysis-only. EasyTune blocks this Run from synthesis and QLoRA. Optimization must use a separate Discovery/Dev dataset and reserve this Full test result for final evaluation.
