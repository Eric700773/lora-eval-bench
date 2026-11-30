# gBench GSM8K Integrity Gate

This package records the 10-sample engineering Gate used to validate EasyTune's Google DeepMind gBench Academic Static Eval integration. It is not a full GSM8K score and is not leaderboard-comparable.

## Frozen protocol

| Field | Value |
|---|---|
| gBench release | `v0.5.0` |
| gBench commit | `c44210a87c0737d5c5dd87152d2277f48725f201` |
| GitHub Release wheel SHA256 | `be0fbd02d65ce9555ea6a167fcdba9825e6c96819f90f85825c44e7d111fb859` |
| Python | `3.12.13` |
| Suite | `gsm8k` |
| Upstream protocol | `lm-evaluation-harness@git d6de81643928d653435c431bae19945d41d32520`, `gsm8k_cot` v3 |
| Dataset | `openai/gsm8k`, `main`, `test` |
| Dataset revision | `740312add88f781978c0658806c59bc2815b9866` |
| Few-shot | `8` fixed CoT exemplars |
| Gate subset | deterministic `--eval-limit 10` sample |
| Decode | greedy, temperature `0`, seed `1234` |
| Official max tokens | `256` |
| Stop | `Q:`, `</s>`, `<|im_end|>` |
| Attempts / concurrency | `1 / 1` |
| Thinking | disabled |

## Gate outcome

- Run: EasyTune Benchmark Run `#11`
- Integrity status: **passed**
- Requested / completed / scorable: `10 / 10 / 10`
- Strict correct: `1/10` (`10.00%`)
- Flexible correct: `3/10` (`30.00%`)
- Model failures under strict scoring: `9`
- Harness errors: `0`
- Engineering failures: `0`
- Leaderboard comparable: **false**, because this is an `--eval-limit` subset

These sample metrics only prove that the native parser, scorer and aggregation ran. They are not an estimate of the full test split.

## Integrity evidence

All Gate items passed:

- effective sample count and unique sample-key checks: `10/10`;
- gBench trace to Qwen Worker evidence alignment: `10/10`;
- complete rendered Prompt and input token evidence: `10/10`;
- complete request protocol match (`model`, messages, temperature, max tokens, stop, seed, thinking): `10/10`;
- Worker content hash to gBench response match: `10/10`;
- native strict accuracy and item-level recomputation parity: `10.00% / 10.00%`;
- Harness Error separation: `0` errors.

Three replies reached the suite's official 256-token cap. gBench scores the text received at that cap, as the frozen upstream protocol does; this is model behavior rather than an infrastructure failure.

## Identity

- EasyTune Subject ID: `f9bf9c4ba0a8f90b361ab945823dd00b02cfc45ef8f8476dc608f4d3b99bf32b`
- EasyTune Scaffold ID: `46479c45068a4bd13bf99f217870ce13f5cc865387bb438fecd32564598052b2`
- gBench native Subject ID: `sb_d940e5f0`
- gBench native Gate Scaffold ID: `sc_021dca93`

The EasyTune Subject additionally pins local checkpoint, weight, model config, tokenizer, tokenizer config and chat-template hashes. Local paths and model artifacts are intentionally omitted from this public package.

## Boundary

Official GSM8K test badcases are analysis-only. EasyTune blocks every dataset marked `official_benchmark` from synthesis and QLoRA. Evaluation-driven optimization requires a separate Discovery/Dev dataset.
