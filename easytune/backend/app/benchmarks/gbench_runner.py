from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.benchmarks.base import BenchmarkRunner
from app.benchmarks.contracts import (BenchmarkSpec, GateCheck, GenerationConfig, IntegrityGateReport,
    ModelInputEvidence, NormalizedItemResult, NormalizedRunResult, RunManifest, ScaffoldContract, SubjectContract)
from app.database import STORAGE_ROOT
from app.models import BenchmarkRun
from app.services.qwen_runtime_service import windows_to_wsl_path

BACKEND_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = BACKEND_DIR / "configs" / "gbench"
MANIFEST_PATH = CONFIG_DIR / "gbench-v0.5.0.manifest.json"
LOCK_PATH = CONFIG_DIR / "requirements-gbench-v0.5.0.lock.txt"
LICENSE_PATH = CONFIG_DIR / "LICENSES.txt"
REPORT_ROOT = STORAGE_ROOT / "reports" / "gbench"
EVIDENCE_ROOT = STORAGE_ROOT / "reports" / "worker_evidence"
MODEL_ENDPOINT = "http://127.0.0.1:8011/v1"
MODEL_ID = "local-qwen3.5-2b"
TOKENIZER = "/mnt/d/interview/local-llm-validation/models/qwen3.5-2b-bf16"
WEIGHTS_SHA256 = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TOKENIZER_CONFIG_SHA256 = "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"
CHAT_TEMPLATE_SHA256 = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
MODEL_CONFIG_SHA256 = "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4"
DEFAULT_GBENCH_HOME = os.getenv("EASYTUNE_GBENCH_HOME", "/home/eric")
GBENCH_CLI = os.getenv("EASYTUNE_GBENCH_CLI", f"{DEFAULT_GBENCH_HOME}/.virtualenvs/easytune-gbench/bin/gbench")
WORKER_URL = os.getenv("EASYTUNE_GBENCH_WORKER_URL", "http://127.0.0.1:8013")


class GBenchRunner(BenchmarkRunner):
    framework = "gbench"

    def __init__(self) -> None:
        self.frozen = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def build_spec(self, run: BenchmarkRun) -> BenchmarkSpec:
        if run.benchmark_spec_json:
            return BenchmarkSpec.model_validate(run.benchmark_spec_json)
        config = run.config_snapshot_json or {}
        mode = str(config.get("mode", "gate"))
        if mode not in {"gate", "full"}:
            raise ValueError(f"Unsupported gBench mode: {mode}")
        return BenchmarkSpec(framework="gbench", framework_version="0.5.0",
            framework_revision=self.frozen["git_commit"], task_name="gsm8k", task_version="gsm8k_cot-v3",
            dataset_revision=self.frozen["dataset_revision"], split="test", few_shot=8,
            limit=10 if mode == "gate" else None, mode=mode, model_id=run.base_model or MODEL_ID,
            model_revision=MODEL_CONFIG_SHA256, tokenizer_revision=TOKENIZER_SHA256,
            chat_template_sha256=CHAT_TEMPLATE_SHA256,
            generation=GenerationConfig(temperature=0.0, max_new_tokens=256, num_rollouts=1,
                enable_thinking=False, load_in_4bit=True, seed=1234,
                stop_sequences=["Q:", "</s>", "<|im_end|>"]),
            task_config={"suite": "gsm8k", "suite_revision": self.frozen["suite_revision"],
                "scorer_revision": self.frozen["scorer_revision"]},
            runner_config={"remote_endpoint": MODEL_ENDPOINT, "tokenizer": TOKENIZER,
                "eval_concurrency": 1, "attempt_count": 1, "max_output_tokens_budget": 65536, "results_root": str(REPORT_ROOT)})

    def subject(self, run: BenchmarkRun, spec: BenchmarkSpec) -> SubjectContract:
        identity = {"model_checkpoint": TOKENIZER, "model_revision": spec.model_revision,
            "weights_checksum": WEIGHTS_SHA256, "model_config_sha256": MODEL_CONFIG_SHA256,
            "tokenizer_revision": spec.tokenizer_revision, "tokenizer_json_sha256": TOKENIZER_SHA256,
            "tokenizer_config_sha256": TOKENIZER_CONFIG_SHA256, "chat_template_sha256": CHAT_TEMPLATE_SHA256,
            "quantization": "nf4", "serving_format": "openai_chat_completions"}
        covers = [key for key, value in identity.items() if value not in (None, "")]
        return SubjectContract(identity=identity, covers=covers,
            unpinned=[key for key, value in identity.items() if value in (None, "")])

    def scaffold(self, spec: BenchmarkSpec) -> ScaffoldContract:
        identity = {"framework_revision": spec.framework_revision, "prompt_version": "gsm8k_cot-v3-8shot",
            "schema_version": 1, "scoring_version": self.frozen["scorer_revision"], "tool_permissions": [],
            "attempts": 1, "decode": {"temperature": 0.0, "official_max_tokens": 256, "seed": 1234},
            "dataset_snapshot": spec.dataset_revision, "serving_environment": MODEL_ENDPOINT,
            "load_shape": {"concurrency": 1}}
        return ScaffoldContract(identity=identity, covers=list(identity), unpinned=[])

    def build_command(self, spec: BenchmarkSpec, output_dir: Path) -> list[str]:
        if spec.task_name != "gsm8k" or spec.few_shot != 8:
            raise ValueError("Only frozen gBench GSM8K 8-shot is supported")
        command = [GBENCH_CLI, "--evals-only", "--remote-endpoint", MODEL_ENDPOINT, "--tokenizer", TOKENIZER,
            "--evals", "gsm8k", "--max-output-tokens", "65536", "--eval-n-shot", "8",
            "--eval-concurrency", "1", "--attempt-count", "1", "--temperature", "0"]
        if spec.mode == "gate": command += ["--eval-limit", "10"]
        command += ["--results-dir", windows_to_wsl_path(str(output_dir))]
        return command

    def preflight(self, db: Session, run: BenchmarkRun, spec: BenchmarkSpec) -> IntegrityGateReport:
        checks = [self._path("manifest", MANIFEST_PATH), self._path("dependency_lock", LOCK_PATH), self._path("licenses", LICENSE_PATH)]
        checks.append(GateCheck(name="frozen_protocol", status="passed" if spec.task_name == "gsm8k" and spec.few_shot == 8 and spec.framework_version == "0.5.0" else "failed"))
        try:
            with urlopen(f"{MODEL_ENDPOINT}/models", timeout=5) as response:
                models_ok = response.status == 200 and bool(json.loads(response.read()).get("data"))
        except Exception as exc:
            models_ok, models_detail = False, str(exc)
        else:
            models_detail = f"{MODEL_ENDPOINT}/models"
        checks.append(GateCheck(name="model_list_contract", status="passed" if models_ok else "failed", detail=models_detail))
        probe = {"model": MODEL_ID, "messages": [{"role": "user", "content": "Reply with OK."}],
            "temperature": 0, "max_tokens": 1, "stop": ["STOP"], "seed": 1234}
        try:
            request = Request(f"{MODEL_ENDPOINT}/chat/completions", data=json.dumps(probe).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request, timeout=60) as response:
                body = json.loads(response.read())
            choice = (body.get("choices") or [{}])[0]
            chat_ok = response.status == 200 and choice.get("finish_reason") in {"stop", "length"} and isinstance(body.get("usage"), dict)
            chat_detail = json.dumps({"finish_reason": choice.get("finish_reason"), "usage": body.get("usage")})
        except Exception as exc:
            chat_ok, chat_detail = False, str(exc)
        checks.append(GateCheck(name="chat_completions_contract", status="passed" if chat_ok else "failed", detail=chat_detail,
            evidence={"request_fields": sorted(probe)}))
        try:
            with urlopen(f"{WORKER_URL}/health", timeout=5) as response:
                worker_ok, worker_detail = response.status == 200, f"{WORKER_URL}/health"
        except Exception as exc:
            worker_ok, worker_detail = False, str(exc)
        checks.append(GateCheck(name="gbench_worker", status="passed" if worker_ok else "failed", detail=worker_detail))
        failed = sum(check.status == "failed" for check in checks)
        return IntegrityGateReport(status="failed" if failed else "passed", checks=checks, engineering_failures=failed)

    def start_async(self, db: Session, run_id: int, resume: bool = False) -> BenchmarkRun:
        run = db.get(BenchmarkRun, run_id)
        if not run: raise HTTPException(status_code=404, detail="BenchmarkRun not found.")
        if resume and run.status not in {"failed", "cancelled"}:
            status_code = 409 if run.status == "running" else 400
            raise HTTPException(
                status_code=status_code,
                detail=f"gBench retry is only allowed for failed or cancelled runs, got {run.status}.",
            )
        if not resume and run.status == "running":
            return run
        spec = self.build_spec(run); output_dir = REPORT_ROOT / f"run_{run.id}"; output_dir.mkdir(parents=True, exist_ok=True)
        gate = self.preflight(db, run, spec)
        subject, scaffold = self.subject(run, spec), self.scaffold(spec)
        command = self.build_command(spec, output_dir)
        manifest = RunManifest(framework="gbench", framework_version="0.5.0", framework_revision=spec.framework_revision,
            task_name="gsm8k", benchmark_spec_hash=spec.spec_hash(), model_identity=subject.identity,
            environment={"dataset_revision": spec.dataset_revision, "wheel_sha256": self.frozen["wheel_sha256"], "wheel_url": self.frozen["wheel_url"]},
            command=command, output_dir=str(output_dir), started_at=datetime.now(UTC))
        run.framework="gbench"; run.task_name="gsm8k"; run.benchmark_spec_json=spec.model_dump(mode="json")
        run.config_hash = spec.spec_hash()
        run.run_manifest_json=manifest.model_dump(mode="json"); run.gate_report_json=gate.model_dump(mode="json")
        run.subject_json=subject.model_dump(mode="json"); run.subject_id=subject.stable_id(); run.subject_coverage_json={"covers":subject.covers,"unpinned":subject.unpinned}
        run.scaffold_json=scaffold.model_dump(mode="json"); run.scaffold_id=scaffold.stable_id(); run.scaffold_coverage_json={"covers":scaffold.covers,"unpinned":scaffold.unpinned}
        if gate.status == "failed": run.status="failed"; run.error_message="gBench preflight failed"; db.commit(); return run
        previous = run.progress_json or {}
        attempt = int(previous.get("attempt", 0)) + 1
        started_timestamp = datetime.now(UTC).timestamp()
        payload={"job_id":f"gbench-{run.id}-{spec.mode}-{attempt}","command":command,"log_path":windows_to_wsl_path(str(output_dir / "gbench.log")),"timeout":21600}
        try:
            job = self._worker("POST", "/jobs", payload)
        except RuntimeError as exc:
            run.status = "failed"
            run.error_message = str(exc)
            run.progress_json = {
                "mode": spec.mode,
                "worker_status": "submission_failed",
                "attempt": attempt,
                "resumable": True,
                "last_error": str(exc),
            }
            db.commit()
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        expected = spec.limit or 1319
        run.progress_json={"job_id":job["job_id"],"worker_status":job["status"],"mode":spec.mode,
            "expected_items":expected,"completed_requests":0,"percent":0.0,"attempt":attempt,
            "resumable":True,"evidence_started_timestamp":started_timestamp,"resume":resume}
        run.status="running"; db.commit(); db.refresh(run); return run

    def refresh_async(self, db: Session, run_id: int) -> BenchmarkRun:
        run=db.get(BenchmarkRun,run_id)
        if not run: raise HTTPException(status_code=404, detail="BenchmarkRun not found.")
        job_id=(run.progress_json or {}).get("job_id")
        if not job_id: raise HTTPException(status_code=400, detail="Run has no gBench worker job.")
        job=self._worker("GET",f"/jobs/{job_id}")
        progress = dict(run.progress_json or {})
        started = float(progress.get("evidence_started_timestamp") or 0)
        expected = int(progress.get("expected_items") or 1319)
        completed = sum(path.stat().st_mtime >= started for path in EVIDENCE_ROOT.glob("*.json"))
        progress.update(worker_status=job["status"], completed_requests=min(completed, expected),
            percent=round(min(completed, expected) / expected * 100, 2))
        run.progress_json=progress
        if job["status"] == "completed":
            preflight = IntegrityGateReport.model_validate(run.gate_report_json or {})
            normalized=self.normalize_native(self.build_spec(run), RunManifest.model_validate(run.run_manifest_json), Path(run.run_manifest_json["output_dir"]), evidence_started=started, evidence_ended=float(job.get("completed_at") or datetime.now(UTC).timestamp()))
            normalized.gate_report.checks = [
                *preflight.checks,
                *(check for check in normalized.gate_report.checks if check.name not in {item.name for item in preflight.checks}),
            ]
            normalized.gate_report.engineering_failures = sum(
                check.status == "failed" for check in normalized.gate_report.checks
            )
            normalized.gate_report.status = "failed" if normalized.gate_report.engineering_failures else "passed"
            from app.services.gbench_import_service import replace_gbench_items
            replace_gbench_items(db,run,normalized); out=Path(run.run_manifest_json["output_dir"]); path=out/"normalized_result.json"; path.write_text(normalized.model_dump_json(indent=2)+"\n",encoding="utf-8")
            run.normalized_result_path=str(path); run.raw_result_path=normalized.raw_result_path; run.metrics_json=normalized.metrics; run.gate_report_json=normalized.gate_report.model_dump(mode="json"); run.run_manifest_json=normalized.manifest.model_dump(mode="json"); run.status="completed" if normalized.gate_report.status=="passed" else "gate_failed"; run.error_message=None if normalized.gate_report.status=="passed" else "gBench integrity gate failed."
            run.progress_json={**progress,"completed_requests":len(normalized.items),"percent":100.0,"resumable":False,"completed_at":datetime.now(UTC).isoformat()}
        elif job["status"] in {"failed","timed_out"}: run.status="failed"; run.error_message=job.get("error")
        db.commit(); db.refresh(run); return run

    def cancel_async(self, db: Session, run_id: int) -> BenchmarkRun:
        run=db.get(BenchmarkRun,run_id); job_id=(run.progress_json or {}).get("job_id") if run else None
        if not job_id: raise HTTPException(status_code=404, detail="Running gBench job not found.")
        job=self._worker("POST",f"/jobs/{job_id}/cancel",{}); run.status="cancelled"; run.progress_json={**(run.progress_json or {}),"worker_status":job["status"]}; db.commit(); db.refresh(run); return run

    def run(self, db: Session, run_id: int) -> BenchmarkRun:
        return self.start_async(db, run_id)

    def normalize(self, db: Session, run_id: int) -> NormalizedRunResult:
        run=db.get(BenchmarkRun,run_id)
        if not run: raise HTTPException(status_code=404, detail="BenchmarkRun not found.")
        if run.normalized_result_path and Path(run.normalized_result_path).exists(): return NormalizedRunResult.model_validate_json(Path(run.normalized_result_path).read_text(encoding="utf-8"))
        return self.normalize_native(self.build_spec(run),RunManifest.model_validate(run.run_manifest_json),Path(run.run_manifest_json["output_dir"]))

    def normalize_native(self, spec: BenchmarkSpec, manifest: RunManifest, output_root: Path,
                          evidence_started: float = 0, evidence_ended: float | None = None) -> NormalizedRunResult:
        candidates = sorted(output_root.rglob("eval_gsm8k_*.json"), key=lambda path: path.stat().st_mtime)
        if not candidates:
            raise FileNotFoundError(f"gBench GSM8K result missing under {output_root}")
        result_path = candidates[-1]
        timestamp_dir = result_path.parent
        metadata_path = timestamp_dir / "metadata.json"
        summary_path = timestamp_dir / "summary.json"
        native = json.loads(result_path.read_text(encoding="utf-8"))
        evidence_index = self._evidence_index(evidence_started, evidence_ended)
        items: list[NormalizedItemResult] = []
        for index, trace in enumerate(native.get("sample_traces") or []):
            harness = trace.get("harness_error")
            replied = trace.get("response_text") is not None
            if harness:
                status = "harness_error"
            elif trace.get("not_applicable"):
                status = "not_applicable"
            elif not replied:
                status = "withheld"
            elif trace.get("is_correct") is True:
                status = "passed"
            else:
                status = "model_failed"
            messages = trace.get("messages") or trace.get("request_messages") or []
            question = str(trace.get("question") or "")
            if not question and messages:
                last_message = messages[-1] if isinstance(messages[-1], dict) else {}
                question = str(last_message.get("content") or "")
            response = str(trace.get("response_text") or "")
            evidence = self._align_evidence(evidence_index, messages, response)
            model_input = dict(evidence.get("model_input") or {})
            model_input.pop("messages", None)
            response_hash = hashlib.sha256(response.encode("utf-8")).hexdigest()
            api_request = evidence.get("api_request") or {}
            request_mismatches: list[str] = []
            expected_request = {
                "temperature": 0.0,
                "max_tokens": int(trace.get("max_tokens_sent") or 256),
                "seed": 1234,
                "stop": spec.generation.stop_sequences,
                "enable_thinking": False,
            }
            if evidence.get("model_id") != MODEL_ID:
                request_mismatches.append("model")
            for field, expected_value in expected_request.items():
                if api_request.get(field) != expected_value:
                    request_mismatches.append(field)
            items.append(NormalizedItemResult(
                sample_id=str(trace.get("sample_key") or trace.get("sample_idx") or index),
                sample_index=int(trace.get("global_idx", trace.get("sample_idx", index))), category="gsm8k",
                source_record=trace.get("document") or {"question": question},
                framework_request={"messages": messages, "max_tokens_sent": trace.get("max_tokens_sent"),
                    "native_request": trace.get("request")},
                model_input=ModelInputEvidence(messages=messages, **model_input),
                raw_output={"response": response, "native_trace": trace}, parsed_output=trace.get("strict_match"),
                reference=trace.get("gold_answer"), score=1.0 if status == "passed" else 0.0,
                passed=status == "passed", status=status, error_type=None if status == "passed" else status,
                error_reason=json.dumps(harness, ensure_ascii=False) if harness else None,
                evidence={"worker_evidence_status": evidence.get("status", "missing"),
                    "worker_evidence_path": evidence.get("path"), "native_status": trace.get("status"),
                    "strict_match_correct": trace.get("strict_match_correct"),
                    "flexible_extract_correct": trace.get("flexible_extract_correct"),
                    "framework_response_sha256": response_hash,
                    "worker_content_sha256": evidence.get("content_sha256"),
                    "response_content_matched": evidence.get("content_sha256") == response_hash,
                    "request_protocol_matched": evidence.get("status") == "aligned" and not request_mismatches,
                    "request_protocol_mismatches": request_mismatches,
                    "worker_request_parameters": {field: api_request.get(field) for field in expected_request},
                    "model_input_complete": bool(model_input.get("rendered_prompt") and model_input.get("input_ids"))}))
            if spec.mode == "full":
                item = items[-1]
                item.framework_request = {
                    "request_type": "chat.completions",
                    "messages_sha256": self._hash(messages),
                    "max_tokens_sent": trace.get("max_tokens_sent"),
                }
                item.model_input.messages = []
                item.model_input.rendered_prompt = None
                item.model_input.decoded_input_with_special_tokens = None
                item.model_input.input_ids = None
                item.raw_output = {"response": response}
        expected_items = 10 if spec.mode == "gate" else 1319
        counts = {name: sum(item.status == name for item in items)
            for name in ("passed", "model_failed", "harness_error", "not_applicable", "withheld")}
        metrics: dict[str, Any] = {
            "requested": expected_items,
            "completed": len(items), "scorable": counts["passed"] + counts["model_failed"],
            "passed": counts["passed"], "model_failed": counts["model_failed"],
            "harness_errors": counts["harness_error"], "not_applicable": counts["not_applicable"],
            "withheld": counts["withheld"],
            "native_metrics": {key: value for key, value in native.items() if key != "sample_traces"},
            "native_artifacts": {"timestamp_dir": str(timestamp_dir), "result": str(result_path),
                "metadata": str(metadata_path) if metadata_path.exists() else None,
                "summary": str(summary_path) if summary_path.exists() else None}}
        scored = [item for item in items if item.status in {"passed", "model_failed"}]
        recomputed = sum(item.score for item in scored) / len(scored) * 100 if scored else None
        official = native.get("accuracy")
        parity = (official is None and recomputed is None) or (
            official is not None and recomputed is not None and round(float(recomputed), 2) == float(official))
        aligned = sum(item.evidence.get("worker_evidence_status") == "aligned" for item in items)
        complete = sum(item.evidence.get("model_input_complete") is True for item in items)
        response_aligned = sum(item.evidence.get("response_content_matched") is True for item in items)
        request_aligned = sum(item.evidence.get("request_protocol_matched") is True for item in items)
        no_harness_required = counts["harness_error"] == 0
        sample_ids = [item.sample_id for item in items]
        sample_count_ok = len(items) == expected_items and int(native.get("total_questions") or -1) == expected_items
        unique_samples_ok = len(set(sample_ids)) == expected_items
        checks = [
            GateCheck(name="native_result_present", status="passed", detail=str(result_path)),
            GateCheck(name="effective_sample_count", status="passed" if sample_count_ok else "failed",
                detail=f"expected={expected_items}, traces={len(items)}, native_total={native.get('total_questions')}"),
            GateCheck(name="unique_sample_keys", status="passed" if unique_samples_ok else "failed",
                detail=f"expected={expected_items}, unique={len(set(sample_ids))}"),
            GateCheck(name="worker_evidence_alignment", status="passed" if aligned == len(items) else "failed",
                detail=f"aligned={aligned}, items={len(items)}"),
            GateCheck(name="model_input_complete", status="passed" if complete == len(items) else "failed",
                detail=f"complete={complete}, items={len(items)}"),
            GateCheck(name="response_hash_alignment", status="passed" if response_aligned == len(items) else "failed",
                detail=f"aligned={response_aligned}, items={len(items)}"),
            GateCheck(name="request_protocol_alignment", status="passed" if request_aligned == len(items) else "failed",
                detail=f"aligned={request_aligned}, items={len(items)}"),
            GateCheck(name="metric_parity", status="passed" if parity else "failed",
                detail=f"native={official}, recomputed={recomputed}"),
            GateCheck(name="no_harness_errors", status="passed" if no_harness_required else "failed",
                detail=f"mode={spec.mode}, harness_errors={counts['harness_error']}"),
        ]
        engineering_failures = sum(check.status == "failed" for check in checks)
        gate = IntegrityGateReport(status="failed" if engineering_failures else "passed", checks=checks,
            model_failures=counts["model_failed"], engineering_failures=engineering_failures,
            infrastructure_errors=[item.error_reason or "harness_error" for item in items if item.status == "harness_error"])
        manifest.raw_result_path = str(result_path)
        manifest.completed_at = datetime.now(UTC)
        manifest.environment.update({"native_timestamp_dir": str(timestamp_dir),
            "native_metadata_path": str(metadata_path) if metadata_path.exists() else None,
            "native_summary_path": str(summary_path) if summary_path.exists() else None})
        subject = SubjectContract(identity=manifest.model_identity,
            covers=[key for key, value in manifest.model_identity.items() if value not in (None, "")],
            unpinned=[key for key, value in manifest.model_identity.items() if value in (None, "")])
        return NormalizedRunResult(spec=spec, manifest=manifest, subject=subject, scaffold=self.scaffold(spec),
            gate_report=gate, metrics=metrics, items=items, raw_result_path=str(result_path))

    def _evidence_index(self, evidence_started: float, evidence_ended: float | None = None) -> dict[tuple[str, str], tuple[Path, dict[str, Any]]]:
        index: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
        for path in EVIDENCE_ROOT.glob("*.json"):
            modified = path.stat().st_mtime
            if evidence_started and modified < evidence_started:
                continue
            if evidence_ended is not None and modified > evidence_ended:
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            key = (self._hash((record.get("api_request") or {}).get("messages")),
                str((record.get("model_output") or {}).get("content_sha256") or ""))
            index[key] = (path, record)
        return index

    def _align_evidence(self, evidence_index: dict[tuple[str, str], tuple[Path, dict[str, Any]]],
                        messages: list[dict[str, Any]], response: str) -> dict[str, Any]:
        key = (self._hash(messages), hashlib.sha256(response.encode("utf-8")).hexdigest())
        matched = evidence_index.get(key)
        if not matched:
            return {"status": "missing"}
        path, record = matched
        return {"status": "aligned", "path": str(path), "model_input": record.get("model_input") or {},
            "content_sha256": (record.get("model_output") or {}).get("content_sha256"),
            "api_request": record.get("api_request") or {},
            "model_id": (record.get("model") or {}).get("id")}

    def _worker(self, method:str,path:str,payload:dict[str,Any]|None=None)->dict[str,Any]:
        body=json.dumps(payload).encode() if payload is not None else None; request=Request(f"{WORKER_URL}{path}",data=body,headers={"Content-Type":"application/json"} if body else {},method=method)
        try:
            with urlopen(request,timeout=30) as response:return json.loads(response.read())
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"gBench worker request failed: HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"gBench worker request failed: {exc}") from exc

    @staticmethod
    def _hash(value:Any)->str:return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    @staticmethod
    def _path(name:str,path:Path)->GateCheck:return GateCheck(name=name,status="passed" if path.exists() else "failed",detail=str(path))
