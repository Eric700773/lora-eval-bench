# gBench Static MVP GitHub 同步指南

本文档用于把本轮 gBench Academic Static Eval 优化安全同步到 GitHub。运行产物、SQLite、完整 Prompt/输出、token evidence、模型权重和本地路径不得提交。

## 1. 分支关系

本轮实现建立在 `feature/lm-eval-gsm8k-full` 的 Runner、Worker evidence 和分页能力之上。建议从当前分支创建：

```powershell
git status --short --branch
git switch -c feature/gbench-static-mvp
```

若 `feature/lm-eval-gsm8k-full` 尚未合入 `main`，首次 PR 的 base 选择 `feature/lm-eval-gsm8k-full`。上游分支合入 `main` 后，再执行：

```powershell
git fetch origin
git rebase origin/main
git push --force-with-lease origin feature/gbench-static-mvp
```

不要使用裸 `--force`。

## 2. 提交前验证

```powershell
# 后端：21 项回归（含 6 项 gBench 治理测试）
cd easytune/backend
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 前端严格类型与 production build
cd ..\frontend
pnpm exec tsc --noEmit --pretty false
pnpm build

# 补丁与敏感信息检查
cd ..\..
git diff --check
git status --short
```

预期：后端 `Ran 21 tests ... OK`，Next.js 13 个 route 构建成功。

额外检查待提交文件中不包含本地 runtime 路径、API Key 或逐题内容：

```powershell
git grep -n -I -E "(api[_-]?key|Bearer |app/storage/reports|worker_evidence|adapter_model|model\.safetensors)" -- `
  README.md easytune docs/experiments docs/gbench-static-mvp-plan.md
```

对命中的公开说明逐项判断；不得提交真实凭据或 runtime 文件。

## 3. 建议提交拆分

### Commit 1：后端 Runner、治理与测试

```powershell
git add -- `
  easytune/backend/app/benchmarks/contracts.py `
  easytune/backend/app/benchmarks/custom_runner.py `
  easytune/backend/app/benchmarks/gbench_runner.py `
  easytune/backend/app/benchmarks/lm_eval_runner.py `
  easytune/backend/app/benchmarks/registry.py `
  easytune/backend/app/database.py `
  easytune/backend/app/models.py `
  easytune/backend/app/routers/evaluation.py `
  easytune/backend/app/services/flywheel_service.py `
  easytune/backend/app/services/gbench_import_service.py `
  easytune/backend/app/services/lm_eval_import_service.py `
  easytune/backend/app/workers/gbench_wsl_worker.py `
  easytune/backend/configs/gbench/ `
  easytune/backend/scripts/freeze_gbench_environment.py `
  easytune/backend/scripts/run_gbench_gate.py `
  easytune/backend/tests/fixtures/gbench/ `
  easytune/backend/tests/test_gbench_static.py

git diff --cached --check
git commit -m "feat: integrate gbench gsm8k static evaluation"
```

提交内容：固定 gBench v0.5.0、独立 WSL Worker、Gate/Full、Subject/Scaffold、五态结果、完整证据对齐、比较门禁、官方 test 训练隔离、冻结脚本和回归测试。

### Commit 2：Evaluation 页面

```powershell
git add -- `
  easytune/frontend/app/evaluation/page.tsx `
  easytune/frontend/app/shared.module.scss `
  easytune/frontend/app/ui.ts `
  easytune/frontend/lib/api.ts

git diff --cached --check
git commit -m "feat: expose gbench evidence and comparability"
```

提交内容：framework-aware Gate/Full、运行进度、五态逐题、Subject/Scaffold covers/unpinned、原生指标、合法比较和分页 evidence。

### Commit 3：复现文档与脱敏证据

```powershell
git add -- `
  README.md `
  easytune/README.md `
  docs/gbench-static-mvp-plan.md `
  docs/experiments/gbench-gsm8k-gate/ `
  docs/experiments/gbench-gsm8k-full/ `
  docs/github-sync-gbench-static-mvp.md

git diff --cached --check
git commit -m "docs: publish gbench gsm8k evidence"
```

提交内容：安装/冻结/Worker/API 复现命令、支持边界、Gate 与 1,319 题 Full 脱敏指标及本同步指南。

## 4. 推送

```powershell
git status --short --branch
git log --oneline --decorate -5
git push -u origin feature/gbench-static-mvp
```

## 5. Pull Request 内容

**Title**

```text
feat: integrate gBench GSM8K static evaluation
```

**Body**

```markdown
## Summary

- pin Google DeepMind gBench v0.5.0, commit and GitHub Release wheel SHA256 in an isolated WSL Python 3.12 environment
- add a constrained gBench Worker and `GBenchRunner` for Academic Static GSM8K Gate/Full runs
- persist Subject/Scaffold contracts, covers/unpinned coverage, five-state item outcomes and native artifacts
- align gBench messages, frozen request parameters, Qwen rendered prompts/tokens, raw responses, parser outputs and scores
- prevent official benchmark test data from entering synthesis or QLoRA
- add framework-aware Evaluation UI, pagination, evidence loading and authoritative comparability checks
- publish sanitized Gate and full 1,319-sample evidence

## Full result

- strict match: 434/1319 = 32.9037% (gBench native: 32.90%)
- flexible extraction: 733/1319 = 55.5724% (gBench native: 55.57%)
- Harness Error: 0
- evidence/request/response alignment: 1319/1319
- engineering failures: 0
- gBench `leaderboard_comparable`: true
- runtime: 9,094.28 seconds

## Validation

- `python -m unittest discover -s easytune/backend/tests -v` — 21/21 passed
- `pnpm exec tsc --noEmit --pretty false` — passed
- `pnpm build` — passed, 13 routes generated
- gBench Gate — 10/10 complete, 16 integrity checks passed
- gBench Full — 1319/1319 complete, 16 integrity checks passed

## Protocol boundary

The gBench result is an independent 8-shot/256-token Scaffold. It must not be compared directly with the existing lm-eval 5-shot/512-token GSM8K result. Official test badcases remain analysis-only.

## Out of scope

Golden Set, Function Calling, Tool-use, Agentic Quality, multimodal, Docker suites, serving/throughput/stress and arbitrary suite/model adaptation remain unsupported.
```

## 6. 发布后核对

```powershell
git fetch origin
git diff --stat origin/feature/lm-eval-gsm8k-full...origin/feature/gbench-static-mvp
git log --oneline origin/feature/gbench-static-mvp -5
```

在 GitHub 页面确认：

- PR 中没有 `easytune.db`、`app/storage/reports`、Worker evidence、模型或 adapter 文件；
- `docs/experiments/gbench-gsm8k-full/metrics.json` 的 strict/flexible 指标分别为 `0.3290371493555724` 和 `0.555724033358605`；
- README 明确 gBench 与 lm-eval Scaffold 不可混合比较；
- CI/构建结果与本地验证一致。
