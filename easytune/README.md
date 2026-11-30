# EasyTune 微调傻瓜包

EasyTune 是围绕现有微调框架的产品化控制台。推荐部署方式是前后端分离：前端可以部署到阿里云等公网服务器，后端部署在本机 GPU 机器上，负责数据、训练、推理和模型文件访问。

当前已在 RTX 4060 8GB、Python 3.12 和本地 Qwen3.5-2B 上跑通无 Mock 链路：

```text
Dataset upload -> decontaminated benchmark -> dynamic perturbation
-> clean badcase attribution -> DeepSeek synthesis and review
-> NF4 QLoRA -> adapter regression -> JSON/Markdown report
```

实验性平台能力包括原始/去污染分数、Bootstrap 95% CI、能力切片、配对动态变体、合成数据反污染、真实 adapter 注册与同口径回归。当前仓库中的 30 题、6 条合成样本和 1 epoch 训练用于端到端工程验证，不代表统计显著的通用能力提升。

## 模型方向

第一版只预留两个模型方向：

- `qwen`：按 LLaMA-Factory 训练配置生成 YAML。优先检测系统 `llamafactory-cli`，没有时使用内置 `backend/app/vendor/llamafactory`。
- `rwkv`：按 RWKV-PEFT 生成训练数据和配置。优先检测系统 `rwkv-finetune`，没有时使用内置 `backend/app/vendor/rwkv_peft/train.py`。当前支持 LoRA、QLoRA、State Tuning、Miss/DiSHA、AdaLoRA、Prefix 和全量训练入口。默认 `data_type=sft`；离线 smoke 或不想走 HuggingFace tokenizer 时可选 `data_type=jsonl`，平台会生成 RWKV-PEFT 原生 `{"text": ...}` 数据。
- `rwkv_lightning`：内置 `backend/app/vendor/rwkv_lightning`，用于启动本机 RWKV 推理服务。

当前已经有基础前置检查、runner 检测、GPU 提示和失败摘要。后续可以继续增强：

- Qwen 实习生：继续扩展不同 qwen 尺寸的模板、显存估算和失败解析规则。
- RWKV 实习生：继续完善不同模型尺寸的默认参数、显存估算、GPU 真训 smoke 和训练后推理合并闭环。

## 目录结构

```text
easytune/
  backend/
    app/
      routers/
      services/
      storage/
      vendor/
        llamafactory/
        rwkv_lightning/
        rwkv_peft/
  frontend/
  docker-compose.yml
  README.md
```

`storage/` 会自动创建并保存上传文件、转换数据、配置、输出、日志、报告和模型 registry。仓库只保留 `.gitkeep`，运行生成物不会提交。

## 本地后端启动

```bash
cd easytune/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

真实训练/推理机器需要额外安装可选依赖：

```bash
pip install -r requirements-ml.txt
```

进入「Deploy / Inference」可以查看 `RWKV deps`。如果缺 `torch`、`lightning`、`peft`、`rwkv`、`jsonlines` 等模块，RWKV-PEFT 真实训练会在启动前失败并提示缺失依赖；这是为了避免把 mock 或半启动状态误认为正式训练。

RWKV-PEFT 默认仍可使用 DeepSpeed fused optimizer；小模型 smoke 或不希望编译 DeepSpeed optimizer 时，在创建训练任务里把 `optimizer` 设为 `adamw`。

健康检查：

```bash
curl http://localhost:8000/api/health
```

## lm-evaluation-harness GSM8K Gate

该接入用于验证标准 Benchmark 工程链路，不把 10 题抽样结果当作全量 GSM8K 分数。

固定内容：

```text
Python: 3.12.13
lm-eval: 0.4.13
framework commit: ddd67220430a2470529f25fd5c05a576ca1057a0
Task: gsm8k metadata v3.0
Dataset revision: 740312add88f781978c0658806c59bc2815b9866
Split / few-shot / limit: test / 5 / 10
```

冻结配置和依赖锁位于：

```text
backend/configs/lm_eval/
```

创建独立环境：

```bash
mkdir -p ~/.virtualenvs
uv venv --python 3.12 ~/.virtualenvs/easytune-lm-eval
uv pip install --python ~/.virtualenvs/easytune-lm-eval/bin/python "lm-eval[api]==0.4.13" pytest==8.4.2
~/.virtualenvs/easytune-lm-eval/bin/lm-eval validate --tasks gsm8k
```

除 Qwen Worker 8011 外，再启动独立 lm-eval Worker：

```powershell
wsl.exe -d Ubuntu -- /home/<WSL_USER>/.virtualenvs/easytune-lm-eval/bin/python `
  /mnt/<DRIVE>/<REPO_PATH>/easytune/backend/app/workers/lm_eval_wsl_worker.py `
  --lm-eval-cli /home/<WSL_USER>/.virtualenvs/easytune-lm-eval/bin/lm-eval `
  --allowed-output-root /mnt/<DRIVE>/<REPO_PATH>/easytune/backend/app/storage/reports/lm_eval `
  --host 0.0.0.0 --port 8012
```

运行 10 题 Gate：

```powershell
cd easytune/backend
.\.venv\Scripts\python.exe .\scripts\run_lm_eval_gate.py `
  --output-dir .\app\storage\reports\lm_eval\gsm8k_gate_10
```

导入 EasyTune：

```text
POST /api/benchmarks/runs/import-lm-eval-gate
GET  /api/benchmarks/runs/{run_id}/normalized
GET  /api/benchmarks/runs/{run_id}/items?only_badcases=true
```

Gate 要求 10/10 样本具备完整 messages、模型实际 rendered prompt、完整 input token IDs、raw generated tokens/text、官方 filtered response 和逐题 score；同时要求无截断、无重复模板、无循环输出、Worker response 与 lm-eval raw response 一致、框架聚合指标与逐题重算一致。

### GSM8K 全量模式

全量模式沿用同一冻结协议，完全不传 `--limit`，已完成 test split 的 1319 题真实运行：

```text
Strict match: 0.4897649735
Flexible extraction: 0.6307808946
Evidence aligned: 1319/1319
Engineering failures: 0
Wall time: 9973.344 seconds
```

```http
POST /api/benchmarks/runs/lm-eval/full
Content-Type: application/json

{
  "name": "GSM8K lm-eval Full (1319 samples)",
  "base_model": "local-qwen3.5-2b",
  "max_new_tokens": 512
}
```

长任务由 8012 Worker 后台执行，默认最长 6 小时。状态、恢复和取消：

```text
GET  /api/benchmarks/runs/{run_id}/lm-eval/status
POST /api/benchmarks/runs/{run_id}/lm-eval/resume
POST /api/benchmarks/runs/{run_id}/lm-eval/cancel
```

Full 命令强制启用 lm-eval response cache。Worker 或后端中断后，`resume` 会在同一输出目录重新提交，已缓存响应不会再次调用模型。

全量证据使用两层存储：

- 每请求 evidence JSON 保留完整 messages、rendered prompt、input/output token IDs 和 raw text；
- 聚合结果与数据库只保存 hashes、token 数、证据路径、raw response、parser 和 score。

逐题列表使用分页，只有打开具体题目时才读取完整 evidence：

```text
GET /api/benchmarks/runs/{run_id}/items/page?offset=0&limit=25
GET /api/benchmarks/runs/{run_id}/items/{item_id}/evidence
```

官方 GSM8K test badcase 是 analysis-only，平台拒绝将其直接用于数据合成或 QLoRA。后续优化需要单独配置 Discovery/Dev 数据。

## gBench GSM8K Academic Static Eval

该接入只复用 Google DeepMind gBench 的 Academic Static Eval，并把它作为与 lm-eval 独立的 Scaffold。当前支持内置 `gsm8k` suite 的 Gate 和 Full；不支持 Golden Set、Function Calling、Tool-use、Agentic Quality、多模态、Docker suite、serving/throughput/stress 或任意 suite 自动适配。已完成 10 题 Gate 和 1,319 题 Full：Full strict `434/1319 = 32.9037%`，flexible `733/1319 = 55.5724%`，Harness Error 与工程失败均为 `0`。

固定身份：

```text
gBench release: v0.5.0
gBench commit: c44210a87c0737d5c5dd87152d2277f48725f201
GitHub Release wheel: gbench-0.5.0-py3-none-any.whl
Wheel SHA256: be0fbd02d65ce9555ea6a167fcdba9825e6c96819f90f85825c44e7d111fb859
Suite: gsm8k
Dataset: openai/gsm8k / main / test
Dataset revision: 740312add88f781978c0658806c59bc2815b9866
Scorer protocol: lm-evaluation-harness@d6de81643928d653435c431bae19945d41d32520 / gsm8k_cot v3
```

不要使用裸 `pip install gbench`：PyPI 当前默认版本可能是 `0.5.0.post1`，而 PyPI `0.5.0` wheel 与 GitHub Release wheel 也不是同一个字节制品。运行环境以 manifest 中的 GitHub URL 和上述 SHA256 为准。

### 冻结 WSL Python 3.12 环境

在 WSL 中创建独立环境并安装 GitHub Release wheel。remote endpoint 的 tokenizer 加载还需要显式安装 `transformers`；它不是 gBench 基础包自动提供的 serving stack。

```bash
mkdir -p ~/.virtualenvs ~/.cache/easytune/gbench
python3.12 -m venv ~/.virtualenvs/easytune-gbench
source ~/.virtualenvs/easytune-gbench/bin/activate
python -m pip install --upgrade pip
curl -fL \
  https://github.com/google-deepmind/gbench/releases/download/v0.5.0/gbench-0.5.0-py3-none-any.whl \
  -o ~/.cache/easytune/gbench/gbench-0.5.0-py3-none-any.whl
echo "be0fbd02d65ce9555ea6a167fcdba9825e6c96819f90f85825c44e7d111fb859  $HOME/.cache/easytune/gbench/gbench-0.5.0-py3-none-any.whl" | sha256sum -c -
python -m pip install ~/.cache/easytune/gbench/gbench-0.5.0-py3-none-any.whl transformers==5.9.0
```

从仓库根目录调用冻结脚本。它必须由该 WSL venv 的 Python 执行，会校验 Python 3.12、installed gBench version、manifest commit 和 wheel cache SHA256，然后以 `pip freeze --all` 覆盖完整依赖锁，并回填 manifest 的 Python、平台、lock hash 与验证信息：

```bash
~/.virtualenvs/easytune-gbench/bin/python \
  easytune/backend/scripts/freeze_gbench_environment.py \
  --wheel-cache-path ~/.cache/easytune/gbench/gbench-0.5.0-py3-none-any.whl
```

若同时保留了官方源码 checkout，可追加 `--source-checkout /path/to/gbench`，脚本会要求 `git rev-parse HEAD` 等于固定 commit。冻结文件位于 `backend/configs/gbench/`。提交 lock 前应检查其中没有本机凭据或私有 index URL。

验证 CLI 与 suite：

```bash
~/.virtualenvs/easytune-gbench/bin/gbench --version
~/.virtualenvs/easytune-gbench/bin/gbench --list evals
~/.virtualenvs/easytune-gbench/bin/gbench --eval-provenance
```

### 启动 8013 gBench Worker

先启动 8011 Qwen OpenAI-compatible Worker。gBench runner 当前冻结的 endpoint 是 `http://127.0.0.1:8011/v1`，tokenizer 是 `/mnt/d/interview/local-llm-validation/models/qwen3.5-2b-bf16`；若部署路径不同，必须先更新并重新验证 runner/worker 的共同冻结配置，不能只在命令行临时替换。

从 Windows PowerShell 启动受限 Worker：

```powershell
wsl.exe -d Ubuntu -- /home/<WSL_USER>/.virtualenvs/easytune-gbench/bin/python `
  /mnt/<DRIVE>/<REPO_PATH>/easytune/backend/app/workers/gbench_wsl_worker.py `
  --gbench-cli /home/<WSL_USER>/.virtualenvs/easytune-gbench/bin/gbench `
  --allowed-output-root /mnt/<DRIVE>/<REPO_PATH>/easytune/backend/app/storage/reports/gbench `
  --host 0.0.0.0 --port 8013
```

若 WSL home 不是 runner 默认值，还需在启动 Windows 后端前设置：

```powershell
$env:EASYTUNE_GBENCH_HOME = "/home/<WSL_USER>"
$env:EASYTUNE_GBENCH_WORKER_URL = "http://127.0.0.1:8013"
```

Worker 只接受固定的 GSM8K 8-shot Gate/Full argv，并限制输出目录；它不是通用 shell 执行器。

### Gate / Full API

启动 Gate：

```http
POST /api/benchmarks/runs/gbench/gate
Content-Type: application/json

{
  "name": "GSM8K gBench Gate (limit=10)",
  "base_model": "local-qwen3.5-2b"
}
```

Gate 固定 `eval-limit=10`、8-shot、temperature 0、seed 1234、attempt 1、concurrency 1。它是确定性分层子集，`leaderboard_comparable=false`，不能作为全量成绩。Gate 通过后才运行 Full：

```http
POST /api/benchmarks/runs/gbench/full
Content-Type: application/json

{
  "name": "GSM8K gBench Full (1319 samples)",
  "base_model": "local-qwen3.5-2b"
}
```

状态、重新执行和取消：

```text
GET  /api/benchmarks/runs/{run_id}/gbench/status
POST /api/benchmarks/runs/{run_id}/gbench/resume
POST /api/benchmarks/runs/{run_id}/gbench/cancel
```

`gbench/resume` 仅允许对 `failed` 或 `cancelled` Run 发起新的 retry attempt。gBench v0.5.0 的该接入没有经过验证的逐请求 response cache，因此 retry 会重新执行整个 Gate/Full，并使用新的 evidence 时间边界；它不是 lm-eval Full 的缓存断点恢复。

Windows Python 辅助脚本通过同一 API 创建并轮询 Run，不直接操作应用数据库：

```powershell
cd easytune/backend
.\.venv\Scripts\python.exe .\scripts\run_gbench_gate.py --mode gate
# 仅在 Gate 完整性检查通过后：
.\.venv\Scripts\python.exe .\scripts\run_gbench_gate.py --mode full
```

后端启用 `EASYTUNE_API_TOKEN` 时，脚本默认读取同名环境变量，也可显式传 `--api-token`。

### 证据、身份与比较边界

原生运行目录包含 `metadata.json`、`summary.json`、`eval_summary.csv` 和 `eval_gsm8k_*.json`；逐题 `sample_traces` 位于 suite result JSON 中，并不存在固定的独立 `trace.json`。EasyTune 归档整个原生 timestamp 目录，再关联 8011 Worker 保存的 messages、rendered prompt、input/output token IDs、raw text 和 hash。

每个 Run 保存两轴身份：

- Subject：model checkpoint/revision、weights checksum、tokenizer 与 chat-template hash、NF4 quantization、OpenAI chat serving format；
- Scaffold：gBench commit、`gsm8k_cot-v3-8shot` prompt、scorer/data revision、temperature 0、官方 256-token cap、seed 1234、attempt 1、concurrency 1 和 endpoint。

现有 lm-eval GSM8K 使用 5-shot、512 generation tokens 和 `#### N` 协议；gBench 使用 8-shot CoT、非 thinking 时官方 256-token cap 和 `The answer is N.` strict filter。两者的 Scaffold 不同，分数不能直接用于声明模型提升/下降，也不能画入同一回归曲线。

### 许可

- gBench 主体为 Apache-2.0；分发 wheel、源码或派生物时保留官方 `LICENSE`、`NOTICE` 和其中的第三方 attribution；
- `openai/gsm8k` 数据集为 MIT，数据由 gBench 在运行时下载，不包含在本仓库；归档或再分发数据副本时保留其 MIT copyright/permission notice；
- gBench 的 GSM8K prompt/filter/scorer 逻辑派生自固定的 lm-evaluation-harness commit，归属信息已列入 gBench NOTICE；
- 官方 GSM8K test 题和 badcase 在 EasyTune 中保持 analysis-only，禁止进入合成或 QLoRA 训练飞轮。

## Qwen3.5 评测飞轮

当前验证配置：

```text
Windows backend: Python 3.12
WSL GPU worker: PyTorch 2.10.0+cu126 / Transformers 5.9.0 / PEFT 0.21.3
GPU: NVIDIA GeForce RTX 4060 Laptop GPU 8GB
Base model: D:\interview\local-llm-validation\models\qwen3.5-2b-bf16
Synthesis model: DeepSeek official deepseek-v4-pro
```

先启动 WSL GPU worker：

```powershell
wsl.exe -d Ubuntu -- /mnt/d/interview/local-llm-validation/.venv-transformers/bin/python `
  /mnt/<DRIVE>/<REPO_PATH>/easytune/backend/app/workers/qwen_wsl_worker.py `
  --model-path /mnt/d/interview/local-llm-validation/models/qwen3.5-2b-bf16 `
  --host 0.0.0.0 --port 8011
```

正式数据合成需要在本机 User 环境变量中配置：

```text
EASYTUNE_SYNTHESIS_BASE_URL=https://api.deepseek.com
EASYTUNE_SYNTHESIS_API_KEY=<DeepSeek API Key>
EASYTUNE_SYNTHESIS_MODEL=deepseek-v4-pro
EASYTUNE_REQUIRE_EXTERNAL_SYNTHESIS=true
```

API Key 不应写入仓库。后端提供以下安全预检：

```text
GET  /api/flywheel/synthesis/config
GET  /api/flywheel/synthesis/models
POST /api/flywheel/synthesis/test
```

验证流程：

1. 上传 Benchmark 和参考训练集。
2. `POST /api/benchmarks/runs` 运行原题和动态变体基线。
3. `POST /api/flywheel/analyze-and-synthesize` 进行归因、DeepSeek 合成、质量门禁和反污染。
4. `POST /api/flywheel/{iteration_id}/train` 执行真实 NF4 QLoRA。
5. `POST /api/flywheel/{iteration_id}/regression-eval` 使用真实 adapter 重跑同口径回归。
6. `POST /api/flywheel/{iteration_id}/report` 输出 JSON 和 Markdown 报告。

本次验证产物：

```text
Baseline original: Run 2
Baseline dynamic: Run 3
Adapter original regression: Run 4
Adapter dynamic regression: Run 5
Flywheel iteration: 8
Training job: 1
ModelVersion: 1
Synthesized dataset: 12
Report: app/storage/reports/flywheel_iteration_8.{json,md}
```

结果摘要：原题 clean Pass@1 `0.8929 -> 0.9286`，动态变体 clean Pass@1 `0.8214 -> 0.8571`。两组 95% CI 均有明显重叠，因此只能声明观察到小样本提升，不能声明统计显著。


可选安全配置：

```bash
export EASYTUNE_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
export EASYTUNE_API_TOKEN=change-this-token
```

设置 `EASYTUNE_API_TOKEN` 后，上传数据、创建/启动训练、保存验收记录等写接口需要 `Authorization: Bearer <token>`。前端可以在「Deploy / Inference」页面保存该 token。

可选推理验收环境变量：

```bash
# RWKV Lightning, from built-in vendor
cd easytune/backend/app/vendor/rwkv_lightning
python app.py --model-path /path/to/rwkv-model.pth --port 8001 --password optional-token

export EASYTUNE_INFERENCE_PROVIDER=rwkv_lightning
export EASYTUNE_INFERENCE_BASE_URL=http://127.0.0.1:8001
export EASYTUNE_INFERENCE_API_KEY=optional-token

# Qwen local Transformers
export EASYTUNE_INFERENCE_PROVIDER=qwen_transformers
export EASYTUNE_QWEN_BASE_MODEL=/path/to/qwen-base

# OpenAI-compatible/vLLM/Open WebUI
export EASYTUNE_INFERENCE_PROVIDER=openai_compatible
export EASYTUNE_INFERENCE_BASE_URL=http://localhost:8001/openai/v1
export EASYTUNE_INFERENCE_MODEL=easytune-served-model
export EASYTUNE_INFERENCE_API_KEY=optional-token

# 或 Ollama
export EASYTUNE_INFERENCE_PROVIDER=ollama
export EASYTUNE_INFERENCE_BASE_URL=http://localhost:11434
export EASYTUNE_INFERENCE_MODEL=qwen2.5:7b
```

## 本地前端启动

```bash
cd easytune/frontend
npm install
npm run dev
```

打开：

```text
http://localhost:3000
```

前端部署到阿里云时：

- 构建时可设置 `NEXT_PUBLIC_API_BASE_URL=http://你的本机后端地址:8000`。
- 也可以进入前端页面「Deploy / Inference」，把后端 API 地址保存到当前浏览器。
- 后端默认开放 CORS，实际公网部署建议在反向代理层限制来源和访问令牌。

## Docker Compose 启动

```bash
cd easytune
docker compose up --build
```

访问：

```text
前端：http://localhost:3000
后端：http://localhost:8000
```

## 页面设计

| 页面 | 内容 |
| --- | --- |
| Dashboard | GPU 状态、最近训练任务、失败任务、模型数量、数据集数量 |
| Dataset | 上传 JSONL/CSV、格式检查、样本预览、train/valid 切分、错误样本提示 |
| Create Fine-tune | base model、训练方式、RWKV-PEFT 参数、模板选择、epoch/lr/batch/output |
| Training Monitor | 任务进度、日志、命令、配置、输出目录，后续接 loss 曲线和停止/恢复 |
| Evaluation | 去污染 benchmark、动态变体、Badcase、飞轮状态、base vs adapter 回归和报告 |
| Chat Playground | 调用本机推理后端，做问答对比 |
| Model Registry | checkpoint、adapter、export、版本说明 |
| Deploy / Inference | 前端 API 地址、后端健康、vLLM/Ollama/Transformers/RWKV Lightning 配置 |

## 使用流程

1. 进入「数据集管理」，上传 `.json`、`.jsonl` 或 `.csv`。
2. 查看质检报告，包括空文件、行数、非空行数、空行、行长度、格式识别和质量分。
3. 点击「转换」，生成 `storage/llamafactory_data/dataset_{id}.jsonl` 和 `dataset_info.json`。
4. 进入「创建训练任务」，选择已转换数据集，选择 `qwen` 或 `rwkv`。
5. 提交后查看任务详情页，可见 `command`、`config_path`、`log_path`、`output_dir`。
6. 点击启动。正式模式找不到真实 runner 时会直接失败，不会静默进入 Mock；仅显式设置 `EASYTUNE_ALLOW_MOCK_TRAINING=true` 才允许测试用 Mock。
7. 训练完成后自动生成 ModelVersion、export manifest 和 `storage/registry/model_versions.json`。RWKV-PEFT 的 `rwkv-*.pth` 和同级 `job_x-adapter/` 目录会被识别为模型产物。
8. 进入「人工验收」，选择模型版本；可手填实际答案，也可在配置推理服务后生成实际答案并保存人工评测记录。

## API

```text
POST /api/datasets/upload
GET  /api/datasets
GET  /api/datasets/{id}
POST /api/datasets/{id}/convert
GET  /api/datasets/{id}/dataset-info

POST /api/training-jobs
GET  /api/training-jobs
GET  /api/training-jobs/{id}
POST /api/training-jobs/{id}/start
GET  /api/training-jobs/{id}/logs

GET  /api/model-versions
GET  /api/model-versions/{id}

POST /api/validation-records
POST /api/validation-records/generate
GET  /api/validation-records

GET  /api/health
```

## 后续接入点

- `backend/app/services/dataset_service.py`：继续增强数据清洗、字段映射、采样预览和质检规则。
- `backend/app/services/llamafactory_config_service.py`：继续扩展 qwen/RWKV 不同训练配置模板和默认参数。
- `backend/app/services/training_service.py`：继续增强中断、重试和更细的失败解析。
- `backend/app/services/model_service.py`：后续可接 MLflow 或远端模型仓库。
- `backend/app/services/inference_service.py`：已经支持 OpenAI-compatible/vLLM/Open WebUI/Ollama，后续可加更多推理后端。

## LLaMA-Factory 参考目录

仓库根目录的 `LlamaFactory/` 只作为本地代码参考，不上传 GitHub；根 `.gitignore` 已忽略该目录。
EasyTune 不 import 或读取这个本地目录；qwen 真实训练只检测系统 PATH 里的 `llamafactory-cli`，没有 CLI 时自动走 mock train。
