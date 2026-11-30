# EasyTune gBench 静态评测引擎 MVP 调优方案

## 1. 最终目标

在保留现有 `CustomBenchmarkRunner` 和 `LmEvalRunner` 的基础上，将 Google DeepMind gBench 作为第三个上游评测引擎接入 EasyTune。

本阶段只接入 gBench 的 Academic Static Eval 能力，以 GSM8K 为首个验证任务，完成固定协议、版本治理、结果导入和证据对齐。

目标架构：

```text
EasyTune Control Plane
├─ CustomBenchmarkRunner
├─ LmEvalRunner
└─ GBenchRunner
   └─ 独立 gBench WSL Worker
      └─ gBench Academic Static Eval
         └─ OpenAI-compatible Qwen Worker
```

EasyTune 不复制或维护 gBench 核心源码，而是将固定版本的 gBench 作为上游依赖，通过 `GBenchRunner` 和独立 Worker 调用。

---

## 2. 固定范围

### 本阶段实现

- 固定 gBench `v0.5.0`、Git commit、Wheel SHA256 和依赖锁；
- 建立独立 gBench WSL 虚拟环境；
- 实现 `GBenchRunner`；
- 只支持 gBench Academic Static Eval；
- 首个 suite 固定为 gBench GSM8K；
- 通过当前 EasyTune OpenAI-compatible Qwen Worker 调用本地 Qwen3.5-2B；
- 支持 Gate 模式；
- 保存 gBench 原生结果、trace、metadata 和 provenance；
- 导入 gBench 的 Subject/Scaffold 契约；
- 对齐 gBench request、Worker 实际输入、模型输出、parser 和 score；
- 将结果写入现有 BenchmarkRun 和逐题结果体系；
- 在 Evaluation 页面展示 gBench Run、协议、Subject/Scaffold 和逐题证据；
- 保持官方 test badcase 禁止进入训练飞轮。

### 本阶段不实现

- Golden Set；
- Function Calling；
- Tool-use；
- Agentic Quality；
- 多轮交互式 Benchmark；
- 多模态 Benchmark；
- Docker suite；
- Serving/Throughput/Stress 性能测试；
- 全部 gBench suite；
- 通用多模型端点注册中心；
- 自动适配任意模型和任意 Benchmark。

上述能力只预留扩展接口，后续按需求分阶段接入。

---

## 3. 职责边界

### gBench 负责

- 静态 Benchmark 数据加载；
- Prompt 和 few-shot 协议；
- Decode 规则；
- 答案提取；
- Scorer；
- 指标聚合；
- Suite provenance；
- Dataset/scorer/upstream pins；
- Subject/Scaffold 条件描述；
- Harness Error 和模型失败的基础区分。

### EasyTune 负责

- 模型服务和 OpenAI-compatible endpoint；
- gBench Worker 的启动与状态管理；
- Benchmark Run 和任务进度；
- gBench 原生结果归档；
- 数据库入库与分页查询；
- Worker token 级证据；
- 前端展示；
- 去污染和动态变体；
- Discovery/Dev Badcase 归因；
- 数据合成、QLoRA 和 Adapter 血缘；
- 官方 test 集训练隔离；
- 脱敏报告和 GitHub 发布证据。

---

## 4. 版本与协议治理

### gBench 环境冻结

每次 Run 必须记录：

```text
gBench release
gBench Git commit
Wheel SHA256
Python 版本
完整依赖锁
Suite 名称
Suite revision
Dataset revision
Scorer revision
运行命令
环境变量快照
```

禁止直接追踪 gBench `main`。升级 gBench 时必须创建新的 Scaffold 条件，旧结果不能静默延续。

### Subject / Scaffold 双轴身份

新增统一实验身份：

```text
Subject
├─ model checkpoint
├─ model revision
├─ weights checksum
├─ tokenizer revision
├─ quantization
└─ serving format

Scaffold
├─ framework revision
├─ prompt version
├─ schema version
├─ scoring version
├─ tool permissions
├─ attempts
├─ decode
├─ dataset snapshot
├─ serving environment
└─ load shape
```

数据库新增或扩展：

```text
subject_json
subject_id
subject_coverage_json
scaffold_json
scaffold_id
scaffold_coverage_json
```

每个身份必须同时保存：

```text
covers
unpinned
```

不允许把未冻结字段伪装成已冻结字段。

### Run 对比规则

```text
Subject 变化、Scaffold 不变：允许模型对比
Subject 不变、Scaffold 变化：视为新实验条件
Subject 和 Scaffold 同时变化：禁止直接归因
```

前端和比较 API 必须展示比较是否合法及原因。

---

## 5. gBench GSM8K 协议边界

gBench GSM8K 与现有 EasyTune Run 8 的协议不同，必须作为独立 Scaffold 保存。

### 现有 EasyTune Run 8

```text
Engine: lm-eval
Task: gsm8k
Few-shot: 5
Max generation tokens: 512
Strict answer format: #### N
```

### gBench GSM8K

```text
Engine: gBench
Underlying task: gsm8k_cot
Few-shot: 8
Prompt: fixed CoT exemplars
Decode: greedy
Official max generation tokens: 256
Strict answer format: The answer is N.
```

两个结果不能直接用于声明模型提升或下降，也不能画入同一条回归曲线。

展示方式：

```text
lm-eval / gsm8k / Scaffold A
gBench / gsm8k_cot / Scaffold B
```

---

## 6. 模型接入范围

MVP 只使用当前本地 Qwen3.5-2B OpenAI-compatible Worker。

需要验证的接口：

```text
GET  /v1/models
POST /v1/chat/completions
```

需要验证的字段：

```text
model
messages
temperature
max_tokens
stop
seed
finish_reason
usage
标准错误响应
```

本阶段不实现：

```text
tools
tool_choice
tool_calls
图片输入
音频输入
Agent session
```

因此本阶段不能宣称支持 gBench Function Calling、Agentic 或多模态 suite。

---

## 7. 证据链

每个 gBench 静态样本需要对齐：

```text
gBench 原始 document
→ gBench 构造的 messages/request
→ Worker 实际 rendered prompt
→ input token IDs
→ raw generated token IDs/text
→ OpenAI-compatible content
→ gBench raw response
→ gBench parser/filter
→ reference
→ sample score
```

### gBench 原生证据

原样保存：

```text
metadata
result
trace
provenance
status reason
subject/scaffold contract
```

### EasyTune 补充证据

继续保存：

```text
rendered prompt
chat template hash
完整 input token IDs
input IDs hash
raw generated token IDs
raw generated text
content hash
finish reason
截断诊断
循环诊断
response alignment
```

禁止只保存归一化结果而丢弃 gBench 原生结果。

---

## 8. 运行和失败状态

统一逐题状态：

```text
passed
model_failed
harness_error
not_applicable
withheld
```

判定原则：

```text
模型返回可评分但答案错误：model_failed
模型返回空内容且协议定义为空回答失败：model_failed
HTTP/Worker/容器失败：harness_error
Parser 或 scorer 崩溃：harness_error
Suite 不适用于模型能力：not_applicable
Scorer 未完成或无可评分样本：withheld
```

Harness Error 不能计为模型答错，也不能静默计入 0 分。

运行级结果必须分别报告：

```text
requested
completed
scorable
passed
model_failed
harness_errors
not_applicable
withheld
```

---

## 9. 分阶段实施

### 阶段 1：固定 gBench 环境

- 创建独立 WSL 虚拟环境；
- 安装固定 gBench `v0.5.0`；
- 记录 Git commit 和 Wheel SHA256；
- 导出完整依赖锁；
- 验证 CLI 和 GSM8K suite；
- 检查 Apache 2.0、NOTICE 和 GSM8K 数据许可。

验收：

```text
gBench CLI 可运行
GSM8K suite 可识别
版本、commit、wheel hash 和依赖锁已保存
```

### 阶段 2：实现 gBench Worker

- 新增独立 gBench WSL Worker；
- 只允许固定 Academic Static Eval 命令；
- 禁止 unsafe、remote-code 和未授权 suite；
- 支持异步 Job、状态、取消和受控超时；
- 输出目录限制在 EasyTune runtime storage。

验收：

```text
非法命令被拒绝
固定 GSM8K Gate 命令可提交
状态可查询
```

### 阶段 3：实现 GBenchRunner

- 接入现有 `BenchmarkRunner`；
- 生成固定 gBench 命令；
- 执行 endpoint preflight；
- 收集原生结果；
- 导入 Subject/Scaffold；
- 归一化 Run 和 Item；
- 保留 native result path。

验收：

```text
Runner registry 出现 gbench
Run manifest 包含 gBench provenance
Subject/Scaffold 可读取
```

### 阶段 4：证据对齐

- 关联 gBench trace 与 Worker evidence；
- 校验 messages、response content 和 hashes；
- 检查截断、模板重复和循环输出；
- 区分 Harness Error 与模型失败；
- 校验 gBench 聚合指标与逐题重算一致。

验收：

```text
Gate 样本全部完成证据对齐
工程失败为 0
指标 parity 通过
```

### 阶段 5：gBench GSM8K Gate

- 运行小样本 Gate；
- 使用 gBench 原生 GSM8K 协议；
- 保存原生 metadata/result/trace；
- 生成完整性报告；
- 导入 EasyTune 数据库。

验收：

```text
Gate 通过
失败能够归因为模型失败或 Harness Error
不能与 lm-eval Run 8 混合比较
```

### 阶段 6：前端和文档

- 增加 gBench Framework 选择；
- 展示 suite、版本和运行状态；
- 展示 Subject/Scaffold；
- 展示 covers/unpinned；
- 展示原生指标和逐题证据；
- 显示 Run 对比合法性；
- 更新 README、复现命令和脱敏报告。

验收：

```text
Evaluation 页面可查看 gBench Run
gBench 原生结果和 EasyTune evidence 均可追踪
```

### 阶段 7：可选 Full Run

只有 Gate 完成后才决定是否运行 gBench GSM8K 1,319 题全量。

Full Run 必须使用与 Gate 相同的 Subject/Scaffold，不允许在看到 Gate 结果后修改 Prompt、decode、token 上限或 scorer。

---

## 10. MVP 完成标准

MVP 完成必须同时满足：

1. gBench 使用固定 release、commit 和 wheel hash；
2. gBench 环境与 FastAPI、Qwen Worker 环境隔离；
3. `GBenchRunner` 已注册；
4. 当前 Qwen endpoint 通过 gBench preflight；
5. gBench GSM8K Gate 实际完成；
6. gBench 原生结果和 provenance 完整保存；
7. Subject/Scaffold 与 covers/unpinned 已入库；
8. Gate 样本完成 request/token/output/parser/score 对齐；
9. Harness Error 与模型失败分离；
10. 聚合指标与逐题重算一致；
11. 官方 GSM8K test Run 被禁止进入训练飞轮；
12. 前端可查看 gBench Run 和逐题证据；
13. 后端测试和前端 production build 通过；
14. README 明确 gBench MVP 支持范围和未实现能力。

---

## 11. 最终项目定位

MVP 完成后的准确定位：

> EasyTune 是一个面向大模型能力评测、证据治理与后训练优化的本地控制平台。平台通过 Custom、lm-evaluation-harness 和 gBench Runner 复用不同上游协议，使用 Subject/Scaffold 双轴契约管理实验可比性，并统一保存模型实际输入、原始输出、解析和评分证据；官方 test 集与训练飞轮严格隔离。

本阶段只能声明：

```text
已接入 gBench Academic Static Eval
已以 gBench GSM8K Gate 完成验证
```

不能声明：

```text
支持全部 gBench suite
支持任意模型
支持 Tool-use / Agentic / 多模态
支持全部交互式 Benchmark
```
