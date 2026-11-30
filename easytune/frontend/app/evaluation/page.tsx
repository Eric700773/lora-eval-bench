"use client";

import { useCallback, useEffect, useMemo, useState } from "react";

import {
  BenchmarkItemPage,
  BenchmarkItemRecord,
  BenchmarkItemStatus,
  BenchmarkRun,
  BenchmarkRunComparison,
  EvaluationIdentity,
  EvaluationIdentityCoverage,
  FlywheelIteration,
  NormalizedBenchmarkItem,
  NormalizedBenchmarkRun,
  QwenRuntime,
  SynthesisConfig,
  apiFetch,
  errorMessage
} from "../../lib/api";
import styles from "../shared.module.scss";
import { statusClass } from "../ui";

const OFFICIAL_FRAMEWORKS = new Set(["lm_eval", "gbench"]);
const ITEM_STATUSES: BenchmarkItemStatus[] = ["passed", "model_failed", "harness_error", "not_applicable", "withheld"];

type JsonRecord = Record<string, unknown>;

function score(value: number | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : "--";
}

function signedScore(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "--";
  return `${value > 0 ? "+" : ""}${(value * 100).toFixed(2)} pp`;
}

function pretty(value: unknown): string {
  if (typeof value === "string") return value;
  if (value === undefined) return "--";
  return JSON.stringify(value, null, 2) ?? "--";
}

function record(value: unknown): JsonRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : {};
}

function numberValue(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && value.trim() && Number.isFinite(Number(value))) return Number(value);
  }
  return undefined;
}

function stringValue(...values: unknown[]): string | undefined {
  return values.find((value): value is string => typeof value === "string" && Boolean(value.trim()));
}

function shortId(value: string | null | undefined): string {
  if (!value) return "--";
  return value.length > 12 ? value.slice(0, 12) : value;
}

function runMode(run: BenchmarkRun): string {
  const mode = stringValue(run.benchmark_spec_json?.mode, run.progress_json?.mode);
  if (mode) return mode;
  if (run.framework === "custom") return run.use_dynamic_perturbation ? "dynamic" : "original";
  return "gate";
}

function firstFrameworkMetrics(run: BenchmarkRun | null | undefined): JsonRecord {
  const first = Object.values(run?.metrics_json?.framework_results || {})[0];
  return record(first);
}

function gbenchMetricRatio(native: JsonRecord, ratioKey: string, percentKeys: string[]): number | undefined {
  const ratio = numberValue(native[ratioKey]);
  if (ratio !== undefined) return ratio;
  const percent = numberValue(...percentKeys.map((key) => native[key]));
  return percent === undefined ? undefined : percent / 100;
}

function runMetricPair(run: BenchmarkRun): [number | undefined, number | undefined] {
  if (run.framework === "custom") {
    return [run.metrics_json?.raw_unfiltered?.pass_at_1, run.metrics_json?.clean_decontaminated?.pass_at_1];
  }
  const framework = firstFrameworkMetrics(run);
  const native = record(run.metrics_json?.native_metrics ?? run.metrics_json?.native);
  if (run.framework === "gbench") {
    return [
      gbenchMetricRatio(native, "accuracy_ratio", ["accuracy"]),
      gbenchMetricRatio(native, "flexible_ratio", ["flexible_extract_accuracy", "flexible_accuracy", "flexible"])
    ];
  }
  return [
    numberValue(framework["exact_match,strict-match"], framework.accuracy_ratio, framework.accuracy),
    numberValue(framework["exact_match,flexible-extract"], framework.flexible_ratio, framework.flexible)
  ];
}

function itemStatus(item: Pick<NormalizedBenchmarkItem, "status" | "passed" | "error_type">): BenchmarkItemStatus {
  if (ITEM_STATUSES.includes(item.status)) return item.status;
  if (item.passed) return "passed";
  return item.error_type === "harness_error" ? "harness_error" : "model_failed";
}

function recordItemStatus(item: BenchmarkItemRecord): BenchmarkItemStatus {
  if (item.status && ITEM_STATUSES.includes(item.status)) return item.status;
  if (item.is_passed) return "passed";
  if (item.error_tag && ITEM_STATUSES.includes(item.error_tag as BenchmarkItemStatus)) {
    return item.error_tag as BenchmarkItemStatus;
  }
  return item.error_tag === "harness_error" ? "harness_error" : "model_failed";
}

function IdentityPanel({
  title,
  id,
  identity,
  coverage
}: {
  title: string;
  id: string | null | undefined;
  identity: EvaluationIdentity | null | undefined;
  coverage: EvaluationIdentityCoverage | null | undefined;
}) {
  const covers = coverage?.covers || [];
  const unpinned = coverage?.unpinned || [];
  return (
    <div className={styles.identityPanel}>
      <div className={styles.identityHeader}>
        <span>{title}</span>
        <code title={id || ""}>{shortId(id)}</code>
      </div>
      <dl className={styles.identityFields}>
        {Object.entries(identity || {}).map(([key, value]) => (
          <div key={key}><dt>{key}</dt><dd>{pretty(value)}</dd></div>
        ))}
        {!Object.keys(identity || {}).length && <div><dt>Contract</dt><dd>--</dd></div>}
      </dl>
      <div className={styles.coverageGrid}>
        <div><strong>Covers</strong>{covers.length ? covers.map((value) => <span key={value}>{value}</span>) : <small>--</small>}</div>
        <div className={unpinned.length ? styles.coverageWarning : ""}><strong>Unpinned</strong>{unpinned.length ? unpinned.map((value) => <span key={value}>{value}</span>) : <small>None</small>}</div>
      </div>
    </div>
  );
}

export default function EvaluationPage() {
  const [runs, setRuns] = useState<BenchmarkRun[]>([]);
  const [iterations, setIterations] = useState<FlywheelIteration[]>([]);
  const [runtime, setRuntime] = useState<QwenRuntime | null>(null);
  const [synthesis, setSynthesis] = useState<SynthesisConfig | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [reportMessage, setReportMessage] = useState("");
  const [selectedFramework, setSelectedFramework] = useState("lm_eval");
  const [selectedOfficialRunId, setSelectedOfficialRunId] = useState<number | null>(null);
  const [officialResult, setOfficialResult] = useState<NormalizedBenchmarkRun | null>(null);
  const [officialLoading, setOfficialLoading] = useState(false);
  const [fullPage, setFullPage] = useState<BenchmarkItemPage | null>(null);
  const [fullOffset, setFullOffset] = useState(0);
  const [fullEvidence, setFullEvidence] = useState<Record<number, JsonRecord>>({});
  const [runAction, setRunAction] = useState("");
  const [baselineRunId, setBaselineRunId] = useState<number | null>(null);
  const [candidateRunId, setCandidateRunId] = useState<number | null>(null);
  const [comparison, setComparison] = useState<BenchmarkRunComparison | null>(null);
  const [comparing, setComparing] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [runData, iterationData, runtimeData, synthesisData] = await Promise.all([
        apiFetch<BenchmarkRun[]>("/api/benchmarks/runs"),
        apiFetch<FlywheelIteration[]>("/api/flywheel"),
        apiFetch<QwenRuntime>("/api/health/qwen-runtime"),
        apiFetch<SynthesisConfig>("/api/flywheel/synthesis/config")
      ]);
      setRuns(runData);
      const firstOfficial = runData.find((run) => OFFICIAL_FRAMEWORKS.has(run.framework));
      setSelectedOfficialRunId((current) => current ?? firstOfficial?.id ?? null);
      if (firstOfficial) {
        setSelectedFramework((current) => runData.some((run) => run.framework === current) ? current : firstOfficial.framework);
      }
      const completed = runData.filter((run) => run.status === "completed");
      setBaselineRunId((current) => current ?? completed[1]?.id ?? completed[0]?.id ?? null);
      setCandidateRunId((current) => current ?? completed[0]?.id ?? null);
      setIterations(iterationData);
      setRuntime(runtimeData);
      setSynthesis(synthesisData);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  const officialRuns = useMemo(
    () => runs.filter((run) => run.framework === selectedFramework),
    [runs, selectedFramework]
  );
  const officialFrameworks = useMemo(
    () => Array.from(new Set(["lm_eval", "gbench", ...runs.filter((run) => OFFICIAL_FRAMEWORKS.has(run.framework)).map((run) => run.framework)])),
    [runs]
  );
  const selectedOfficialRun = runs.find((run) => run.id === selectedOfficialRunId) || null;

  useEffect(() => {
    if (selectedOfficialRun?.framework === selectedFramework) return;
    setSelectedOfficialRunId(officialRuns[0]?.id ?? null);
    setFullOffset(0);
    setFullEvidence({});
  }, [officialRuns, selectedFramework, selectedOfficialRun]);

  useEffect(() => {
    const selectedRun = runs.find((run) => run.id === selectedOfficialRunId);
    const isFull = selectedRun && runMode(selectedRun) === "full";
    if (!selectedOfficialRunId || isFull || !selectedRun?.normalized_result_path) {
      setOfficialResult(null);
      setOfficialLoading(false);
      return;
    }
    let cancelled = false;
    setOfficialLoading(true);
    apiFetch<NormalizedBenchmarkRun>(`/api/benchmarks/runs/${selectedOfficialRunId}/normalized`)
      .then((result) => { if (!cancelled) setOfficialResult(result); })
      .catch((err) => { if (!cancelled) setError(errorMessage(err)); })
      .finally(() => { if (!cancelled) setOfficialLoading(false); });
    return () => { cancelled = true; };
  }, [selectedOfficialRunId, runs]);

  useEffect(() => {
    const selectedRun = runs.find((run) => run.id === selectedOfficialRunId);
    if (!selectedRun || selectedRun.status !== "running") return;
    const frameworkPath = selectedRun.framework === "gbench" ? "gbench" : "lm-eval";
    const timer = window.setInterval(() => {
      apiFetch<BenchmarkRun>(`/api/benchmarks/runs/${selectedRun.id}/${frameworkPath}/status`)
        .then((updated) => setRuns((current) => current.map((run) => run.id === updated.id ? updated : run)))
        .catch((err) => setError(errorMessage(err)));
    }, 15000);
    return () => window.clearInterval(timer);
  }, [selectedOfficialRunId, runs]);

  useEffect(() => {
    const selectedRun = runs.find((run) => run.id === selectedOfficialRunId);
    if (!selectedRun || runMode(selectedRun) !== "full") {
      setFullPage(null);
      return;
    }
    if (["completed", "gate_failed"].includes(selectedRun.status)) {
      apiFetch<BenchmarkItemPage>(`/api/benchmarks/runs/${selectedRun.id}/items/page?offset=${fullOffset}&limit=25`)
        .then(setFullPage)
        .catch((err) => setError(errorMessage(err)));
    }
  }, [selectedOfficialRunId, runs, fullOffset]);

  const detailMetrics = officialResult?.metrics ?? selectedOfficialRun?.metrics_json;
  const frameworkMetrics = record(Object.values(detailMetrics?.framework_results || {})[0]);
  const nativeMetrics = record(detailMetrics?.native_metrics ?? detailMetrics?.native);
  const detailFramework = officialResult?.spec.framework ?? selectedOfficialRun?.framework ?? selectedFramework;
  const primaryMetric = detailFramework === "gbench"
    ? gbenchMetricRatio(nativeMetrics, "accuracy_ratio", ["accuracy"])
    : numberValue(frameworkMetrics["exact_match,strict-match"], frameworkMetrics.accuracy_ratio, frameworkMetrics.accuracy);
  const secondaryMetric = detailFramework === "gbench"
    ? gbenchMetricRatio(nativeMetrics, "flexible_ratio", ["flexible_extract_accuracy", "flexible_accuracy", "flexible"])
    : numberValue(frameworkMetrics["exact_match,flexible-extract"], frameworkMetrics.flexible_ratio, frameworkMetrics.flexible);
  const manifest = record(officialResult?.manifest || selectedOfficialRun?.run_manifest_json);
  const environment = record(manifest.environment);
  const storedSpec = record(selectedOfficialRun?.benchmark_spec_json);
  const detailGate = officialResult?.gate_report ?? selectedOfficialRun?.gate_report_json;
  const subject = officialResult?.subject;
  const scaffold = officialResult?.scaffold;
  const storedSubject = record(selectedOfficialRun?.subject_json);
  const storedScaffold = record(selectedOfficialRun?.scaffold_json);
  const subjectId = selectedOfficialRun?.subject_id;
  const subjectContract = subject?.identity ?? record(storedSubject.identity);
  const subjectCoverage = subject
    ? { covers: subject.covers, unpinned: subject.unpinned }
    : selectedOfficialRun?.subject_coverage_json;
  const scaffoldId = selectedOfficialRun?.scaffold_id;
  const scaffoldContract = scaffold?.identity ?? record(storedScaffold.identity);
  const scaffoldCoverage = scaffold
    ? { covers: scaffold.covers, unpinned: scaffold.unpinned }
    : selectedOfficialRun?.scaffold_coverage_json;
  const hasRunSummary = Boolean(detailMetrics || detailGate || subjectId || scaffoldId);
  const hasRunningFrameworkRun = runs.some((run) => run.status === "running" && run.framework === selectedFramework);

  const completedIteration = useMemo(
    () => iterations.find((item) => item.status === "completed" && item.gain_report_json),
    [iterations]
  );
  const gain = completedIteration?.gain_report_json;
  const originalBaseline = runs.find((run) => run.id === completedIteration?.baseline_run_id);
  const originalPost = runs.find((run) => run.id === completedIteration?.post_eval_run_id);
  const dynamicBaseline = runs.find((run) => run.status === "completed" && run.use_dynamic_perturbation === 1 && run.model_version_id === null);
  const dynamicPost = runs.find((run) => run.status === "completed" && run.use_dynamic_perturbation === 1 && run.model_version_id === gain?.model_version_id);
  const completedRuns = runs.filter((run) => run.status === "completed");

  async function startEvaluation(mode: "gate" | "full") {
    setRunAction(`start-${mode}`);
    setError("");
    try {
      const path = selectedFramework === "gbench" ? `/api/benchmarks/runs/gbench/${mode}` : "/api/benchmarks/runs/lm-eval/full";
      const body = selectedFramework === "gbench"
        ? { name: `GSM8K gBench ${mode === "gate" ? "Gate" : "Full"}`, max_new_tokens: 256 }
        : { name: "GSM8K lm-eval Full (1319 samples)", max_new_tokens: 512 };
      const run = await apiFetch<BenchmarkRun>(path, { method: "POST", body: JSON.stringify(body) });
      setRuns((current) => [run, ...current.filter((item) => item.id !== run.id)]);
      setSelectedOfficialRunId(run.id);
      setFullOffset(0);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setRunAction("");
    }
  }

  async function updateEvaluation(action: "resume" | "cancel") {
    if (!selectedOfficialRun) return;
    setRunAction(action);
    setError("");
    const frameworkPath = selectedOfficialRun.framework === "gbench" ? "gbench" : "lm-eval";
    try {
      const run = await apiFetch<BenchmarkRun>(`/api/benchmarks/runs/${selectedOfficialRun.id}/${frameworkPath}/${action}`, { method: "POST" });
      setRuns((current) => current.map((item) => item.id === run.id ? run : item));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setRunAction("");
    }
  }

  async function loadFullEvidence(item: BenchmarkItemRecord) {
    if (!selectedOfficialRun || fullEvidence[item.id]) return;
    try {
      const evidence = await apiFetch<JsonRecord>(`/api/benchmarks/runs/${selectedOfficialRun.id}/items/${item.id}/evidence`);
      setFullEvidence((current) => ({ ...current, [item.id]: evidence }));
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  async function compareRuns() {
    if (!baselineRunId || !candidateRunId) return;
    setComparing(true);
    setComparison(null);
    setError("");
    try {
      setComparison(await apiFetch<BenchmarkRunComparison>(`/api/benchmarks/runs/compare?baseline_run_id=${baselineRunId}&candidate_run_id=${candidateRunId}`));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setComparing(false);
    }
  }

  async function generateReport() {
    if (!completedIteration || !dynamicBaseline || !dynamicPost) return;
    setReportMessage("");
    try {
      const result = await apiFetch<{ markdown_path: string }>(
        `/api/flywheel/${completedIteration.id}/report?dynamic_baseline_run_id=${dynamicBaseline.id}&dynamic_post_run_id=${dynamicPost.id}`,
        { method: "POST" }
      );
      setReportMessage(result.markdown_path);
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  return (
    <>
      <div className={styles.titleRow}>
        <div>
          <span className={styles.eyebrow}>Evaluation Flywheel</span>
          <h1>去污染评测与数据飞轮</h1>
          <p>Custom、lm-evaluation-harness 与 gBench 静态评测的协议、证据和可比性治理</p>
        </div>
        <div className={styles.actions}>
          <button className={styles.secondaryButton} disabled={loading} onClick={() => void load()} type="button">刷新</button>
          <button className={styles.button} disabled={!completedIteration || !dynamicBaseline || !dynamicPost} onClick={() => void generateReport()} type="button">生成报告</button>
        </div>
      </div>

      {error && <div className={styles.error}>{error}</div>}
      {reportMessage && <div className={styles.success}>报告：{reportMessage}</div>}

      <section className={styles.panel}>
        <div className={styles.panelHeader}>
          <div>
            <h2>Official Static Benchmark</h2>
            <p className={styles.muted}>固定协议、Subject/Scaffold 条件与逐题证据链路</p>
          </div>
          <div className={styles.actions}>
            <label className={styles.compactField}><span>Framework</span><select value={selectedFramework} onChange={(event) => setSelectedFramework(event.target.value)}>{officialFrameworks.map((framework) => <option key={framework} value={framework}>{framework}</option>)}</select></label>
            <label className={styles.compactField}><span>Run</span><select disabled={!officialRuns.length || officialLoading} value={selectedOfficialRunId ?? ""} onChange={(event) => { setSelectedOfficialRunId(Number(event.target.value)); setFullOffset(0); setFullEvidence({}); }}><option value="">暂无 Run</option>{officialRuns.map((run) => <option key={run.id} value={run.id}>#{run.id} · {run.task_name} · {runMode(run)}</option>)}</select></label>
          </div>
        </div>
        <div className={styles.actionsBar}>
          {selectedFramework === "gbench" && <button className={styles.secondaryButton} disabled={Boolean(runAction) || hasRunningFrameworkRun} onClick={() => void startEvaluation("gate")} type="button">{runAction === "start-gate" ? "启动中..." : "启动 gBench Gate"}</button>}
          <button className={styles.button} disabled={Boolean(runAction) || hasRunningFrameworkRun} onClick={() => void startEvaluation("full")} type="button">{runAction === "start-full" ? "启动中..." : `启动 ${selectedFramework === "gbench" ? "gBench" : "GSM8K"} 全量`}</button>
          {selectedOfficialRun?.progress_json?.resumable && selectedOfficialRun.status !== "running" && <button className={styles.secondaryButton} disabled={Boolean(runAction)} onClick={() => void updateEvaluation("resume")} type="button">{selectedOfficialRun.framework === "gbench" ? "重新执行" : "从缓存恢复"}</button>}
          {selectedOfficialRun?.status === "running" && <button className={styles.dangerButton} disabled={Boolean(runAction)} onClick={() => void updateEvaluation("cancel")} type="button">取消运行</button>}
        </div>

        {selectedOfficialRun && runMode(selectedOfficialRun) === "full" && (
          <div className={styles.fullProgress}>
            <div><span>Full evaluation</span><strong>{selectedOfficialRun.progress_json?.completed_requests ?? 0} / {selectedOfficialRun.progress_json?.expected_items ?? "--"}</strong><small>{selectedOfficialRun.progress_json?.worker_status || selectedOfficialRun.status} · attempt {selectedOfficialRun.progress_json?.attempt || 1}</small></div>
            <div className={styles.progressTrack}><span style={{ width: `${selectedOfficialRun.progress_json?.percent || 0}%` }} /></div>
            <strong>{(selectedOfficialRun.progress_json?.percent || 0).toFixed(2)}%</strong>
          </div>
        )}

        {selectedOfficialRun && hasRunSummary ? (
          <>
            <div className={styles.gateSummary}>
              <div><span>{selectedOfficialRun.status === "running" ? "Preflight" : "Integrity Gate"}</span><strong className={selectedOfficialRun.status === "running" ? "" : detailGate?.status === "passed" || selectedOfficialRun.status === "completed" ? styles.positiveValue : styles.negativeValue}>{selectedOfficialRun.status === "running" ? "running" : detailGate?.status || selectedOfficialRun.status}</strong></div>
              <div><span>{selectedFramework === "gbench" ? "Accuracy" : "Strict"}</span><strong>{score(primaryMetric)}</strong></div>
              <div><span>Flexible</span><strong>{score(secondaryMetric)}</strong></div>
              <div><span>Harness errors</span><strong>{detailMetrics?.harness_errors ?? detailGate?.engineering_failures ?? "--"}</strong></div>
              <div><span>Model failed</span><strong>{detailMetrics?.model_failed ?? detailGate?.model_failures ?? "--"}</strong></div>
            </div>
            <div className={styles.protocolStrip}>
              <span>{detailFramework} {officialResult?.spec.framework_version || stringValue(storedSpec.framework_version, environment.release, manifest.release) || "--"}</span>
              <span>{officialResult?.spec.task_name || stringValue(storedSpec.task_name) || selectedOfficialRun.task_name} {officialResult?.spec.task_version || stringValue(storedSpec.task_version) || ""}</span>
              <span>{officialResult?.spec.split || stringValue(storedSpec.split) || "--"} · {officialResult?.spec.few_shot ?? numberValue(storedSpec.few_shot) ?? "--"}-shot · {runMode(selectedOfficialRun)}</span>
              <span title={officialResult?.spec.dataset_revision || stringValue(storedSpec.dataset_revision) || ""}>dataset {shortId(officialResult?.spec.dataset_revision || stringValue(storedSpec.dataset_revision))}</span>
              {selectedFramework === "gbench" && <span title={stringValue(manifest.framework_revision, storedSpec.framework_revision) || ""}>commit {shortId(stringValue(manifest.framework_revision, storedSpec.framework_revision))}</span>}
              {selectedFramework === "gbench" && <span title={stringValue(environment.wheel_sha256, manifest.wheel_sha256) || ""}>wheel {shortId(stringValue(environment.wheel_sha256, manifest.wheel_sha256))}</span>}
            </div>
            <div className={styles.identityGrid}>
              <IdentityPanel title="Subject" id={subjectId} identity={subjectContract} coverage={subjectCoverage} />
              <IdentityPanel title="Scaffold" id={scaffoldId} identity={scaffoldContract} coverage={scaffoldCoverage} />
            </div>
            {detailGate?.checks?.length ? <div className={styles.gateChecks}>{detailGate.checks.map((check) => <div key={check.name}><span className={statusClass(check.status)}>{check.status}</span><strong>{check.name}</strong><small title={check.detail || ""}>{check.detail || "--"}</small></div>)}</div> : null}
          </>
        ) : <p className={styles.muted}>{officialLoading ? "正在加载评测证据..." : "完成或导入 Run 后可查看。"}</p>}
      </section>

      {officialResult && (
        <section className={styles.panel}>
          <div className={styles.panelHeader}><div><h2>逐题证据</h2><p className={styles.muted}>document → request → rendered prompt/token → raw response → parser → score</p></div></div>
          <div className={styles.evidenceList}>
            {officialResult.items.map((item) => {
              const status = itemStatus(item);
              const native = record(item.evidence.native);
              return <details key={item.sample_id}>
                <summary><span>#{item.sample_id}</span><strong>{stringValue(item.source_record.question, item.source_record.prompt) || "Untitled sample"}</strong><span className={statusClass(status)}>{status}</span></summary>
                <div className={styles.evidenceMeta}><div><span>Score</span><strong>{item.score}</strong></div><div><span>Prompt tokens</span><strong>{item.model_input.prompt_tokens ?? "--"}</strong></div><div><span>Finish</span><strong>{item.evidence.finish_reason || "--"}</strong></div><div><span>Response aligned</span><strong>{item.evidence.response_content_matched == null ? "--" : item.evidence.response_content_matched ? "Yes" : "No"}</strong></div><div><span>Parsed</span><strong>{pretty(item.parsed_output)}</strong></div></div>
                <div className={styles.evidenceGrid}>
                  <div><h3>Document / Request</h3><pre>{pretty({ document: item.source_record, request: item.framework_request })}</pre></div>
                  <div><h3>Rendered Prompt / Input IDs</h3><pre>{pretty({ messages: item.model_input.messages, rendered_prompt: item.model_input.rendered_prompt, input_ids: item.model_input.input_ids })}</pre></div>
                  <div><h3>Raw Output / Native Response</h3><pre>{pretty({ output: item.raw_output, native_response: native.response ?? item.evidence.gbench_raw_response })}</pre></div>
                  <div><h3>Parser / Reference / Score</h3><pre>{pretty({ parsed: item.parsed_output, reference: item.reference, score: item.score, filters: item.evidence.filters, error: item.error_reason })}</pre></div>
                </div>
                <div className={styles.hashLine}><span>Prompt SHA256</span><code>{item.model_input.rendered_prompt_sha256 || "--"}</code><span>Input IDs SHA256</span><code>{item.model_input.input_ids_sha256 || "--"}</code></div>
              </details>;
            })}
          </div>
        </section>
      )}

      {fullPage && selectedOfficialRun && (
        <section className={styles.panel}>
          <div className={styles.panelHeader}><div><h2>全量逐题结果</h2><p className={styles.muted}>{fullPage.total} 条 · 每页 25 条 · 展开时按需读取完整 evidence</p></div><div className={styles.actions}><button className={styles.secondaryButton} disabled={fullOffset === 0} onClick={() => setFullOffset(Math.max(0, fullOffset - 25))} type="button">上一页</button><button className={styles.secondaryButton} disabled={fullOffset + 25 >= fullPage.total} onClick={() => setFullOffset(fullOffset + 25)} type="button">下一页</button></div></div>
          <div className={styles.evidenceList}>{fullPage.items.map((item) => {
            const status = recordItemStatus(item);
            const evidence = fullEvidence[item.id];
            return <details key={item.id} onToggle={(event) => { if (event.currentTarget.open) void loadFullEvidence(item); }}><summary><span>#{item.sample_index}</span><strong>{item.prompt}</strong><span className={statusClass(status)}>{status}</span></summary><div className={styles.evidenceMeta}><div><span>Score</span><strong>{item.score}</strong></div><div><span>Parsed</span><strong>{pretty(item.parsed_output_json)}</strong></div><div><span>Finish</span><strong>{pretty(item.evidence_json?.finish_reason)}</strong></div><div><span>Error</span><strong>{item.error_reason || "--"}</strong></div><div><span>Evidence</span><strong>{evidence ? "Loaded" : "Loading..."}</strong></div></div>{evidence && <div className={styles.evidenceGrid}><div><h3>Document / Request</h3><pre>{pretty({ document: item.request_json?.document, request: item.request_json })}</pre></div><div><h3>Rendered Prompt / Tokens</h3><pre>{pretty(evidence.model_input || item.model_input_json)}</pre></div><div><h3>Raw Output / Native</h3><pre>{pretty(evidence.model_output || item.raw_output_json)}</pre></div><div><h3>Parser / Reference / Score</h3><pre>{pretty({ parsed: item.parsed_output_json, reference: item.expected_answer, score: item.score, native: evidence.native })}</pre></div></div>}</details>;
          })}</div>
        </section>
      )}

      <section className={styles.panel}>
        <div className={styles.panelHeader}><div><h2>Run Comparison</h2><p className={styles.muted}>Subject/Scaffold 双轴决定是否允许直接归因</p></div></div>
        <div className={styles.comparisonControls}>
          <label className={styles.compactField}><span>Baseline</span><select value={baselineRunId ?? ""} onChange={(event) => { setBaselineRunId(Number(event.target.value)); setComparison(null); }}><option value="">选择 Run</option>{completedRuns.map((run) => <option key={run.id} value={run.id}>#{run.id} · {run.framework} / {run.task_name}</option>)}</select></label>
          <label className={styles.compactField}><span>Candidate</span><select value={candidateRunId ?? ""} onChange={(event) => { setCandidateRunId(Number(event.target.value)); setComparison(null); }}><option value="">选择 Run</option>{completedRuns.map((run) => <option key={run.id} value={run.id}>#{run.id} · {run.framework} / {run.task_name}</option>)}</select></label>
          <button className={styles.button} disabled={comparing || !baselineRunId || !candidateRunId || baselineRunId === candidateRunId} onClick={() => void compareRuns()} type="button">{comparing ? "比较中..." : "比较 Run"}</button>
        </div>
        {comparison && <div className={`${styles.comparisonResult} ${comparison.comparable ? styles.comparisonValid : styles.comparisonBlocked}`}><div><span className={statusClass(comparison.comparable ? "passed" : "withheld")}>{comparison.comparable ? "comparable" : "not comparable"}</span><strong>{comparison.classification}</strong></div><ul>{comparison.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>{comparison.comparable && <div className={styles.comparisonMetrics}>{comparison.clean_pass_at_1 && <div><span>Clean delta</span><strong>{signedScore(comparison.clean_pass_at_1.delta)}</strong></div>}{comparison.raw_pass_at_1 && <div><span>Raw delta</span><strong>{signedScore(comparison.raw_pass_at_1.delta)}</strong></div>}{Object.entries(comparison.native_metric_deltas || {}).map(([name, metric]) => <div key={name}><span>{name}</span><strong>{signedScore(metric.delta)}</strong></div>)}</div>}</div>}
      </section>

      <section className={styles.metricGrid}>
        <div className={styles.metricCard}><span>Runtime</span><strong>{runtime?.available ? "CUDA Ready" : "Offline"}</strong><small>{runtime ? `${runtime.gpu} · ${runtime.model_type}` : "--"}</small></div>
        <div className={styles.metricCard}><span>Baseline Clean</span><strong>{score(gain?.baseline_pass_at_1)}</strong><small>Run #{originalBaseline?.id ?? "--"} · {originalBaseline?.contaminated_count ?? "--"} contaminated</small></div>
        <div className={styles.metricCard}><span>Post Clean</span><strong>{score(gain?.post_pass_at_1)}</strong><small>Run #{originalPost?.id ?? "--"} · ModelVersion #{gain?.model_version_id ?? "--"}</small></div>
        <div className={styles.metricCard}><span>Net Gain</span><strong className={styles.positiveValue}>{signedScore(gain?.net_gain_pass_at_1)}</strong><small>Clean subset {gain?.clean_subset_matched ? "matched" : "unmatched"}</small></div>
        <div className={styles.metricCard}><span>Synthesis</span><strong>{synthesis?.configured ? "Configured" : "Missing"}</strong><small>{synthesis?.model || "--"}</small></div>
      </section>

      <section className={styles.compareGrid}>
        <div className={styles.panel}><div className={styles.panelHeader}><div><h2>能力切片变化</h2><p className={styles.muted}>Clean Pass@1 delta</p></div></div><div className={styles.configList}>{Object.entries(gain?.category_deltas || {}).map(([category, delta]) => <div key={category}><span>{category}</span><strong className={delta >= 0 ? styles.positiveValue : styles.negativeValue}>{signedScore(delta)}</strong></div>)}{!Object.keys(gain?.category_deltas || {}).length && <p className={styles.muted}>暂无完成的回归结果。</p>}</div></div>
        <div className={styles.panel}><div className={styles.panelHeader}><div><h2>飞轮状态</h2><p className={styles.muted}>Iteration #{completedIteration?.id ?? "--"}</p></div></div><div className={styles.configList}><div><span>状态</span><strong>{completedIteration?.status || "--"}</strong></div><div><span>合成数据集</span><strong>#{completedIteration?.synthesized_dataset_id ?? "--"}</strong></div><div><span>训练任务</span><strong>#{completedIteration?.training_job_id ?? "--"}</strong></div><div><span>配置一致</span><strong>{gain?.config_matched ? "Yes" : "No"}</strong></div></div></div>
      </section>

      <section className={styles.panel}>
        <div className={styles.panelHeader}><div><h2>Benchmark Runs</h2><p className={styles.muted}>协议、模式与实验身份统一记录</p></div></div>
        <div className={styles.tableWrap}><table className={styles.table}><thead><tr><th>Run</th><th>Framework / Task</th><th>模式</th><th>Subject</th><th>Scaffold</th><th>Primary</th><th>Secondary</th><th>状态</th></tr></thead><tbody>{runs.map((run) => { const [primary, secondary] = runMetricPair(run); return <tr key={run.id}><td><strong>#{run.id}</strong><br /><small>{run.name}</small></td><td><strong>{run.framework || "custom"}</strong><br /><small>{run.task_name || "custom_dataset"}</small></td><td>{runMode(run)}</td><td title={run.subject_id || ""}><code>{shortId(run.subject_id)}</code></td><td title={run.scaffold_id || ""}><code>{shortId(run.scaffold_id)}</code></td><td>{score(primary)}</td><td>{score(secondary)}</td><td><span className={statusClass(run.status)}>{run.status}</span></td></tr>; })}{!runs.length && <tr><td colSpan={8}>{loading ? "加载中..." : "暂无评测任务"}</td></tr>}</tbody></table></div>
      </section>
    </>
  );
}
