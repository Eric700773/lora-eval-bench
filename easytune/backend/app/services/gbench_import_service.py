from __future__ import annotations

import json
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.benchmarks.contracts import NormalizedItemResult, NormalizedRunResult
from app.database import STORAGE_ROOT
from app.models import BenchmarkItemResult, BenchmarkRun, Dataset

GBENCH_REPORT_ROOT = (STORAGE_ROOT / "reports" / "gbench").resolve()
GBENCH_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "configs" / "gbench" / "gbench-v0.5.0.manifest.json"


def _validate_frozen_result(normalized: NormalizedRunResult) -> None:
    manifest = json.loads(GBENCH_MANIFEST_PATH.read_text(encoding="utf-8"))
    spec = normalized.spec
    expected_items = 10 if spec.mode == "gate" else 1319
    if (
        spec.framework != "gbench"
        or spec.framework_version != manifest["version"]
        or spec.framework_revision != manifest["git_commit"]
        or spec.task_name != manifest["suite"]
        or spec.dataset_revision != manifest["dataset_revision"]
        or spec.few_shot != 8
        or spec.task_config.get("scorer_revision") != manifest["scorer_revision"]
        or spec.generation.temperature != 0.0
        or spec.generation.max_new_tokens != 256
        or spec.generation.seed != 1234
        or spec.generation.enable_thinking
    ):
        raise HTTPException(status_code=400, detail="gBench result does not match the frozen GSM8K protocol.")
    if normalized.gate_report.status != "passed" or len(normalized.items) != expected_items:
        raise HTTPException(status_code=400, detail="Only complete gBench runs with a passed integrity gate can be imported.")
    if not normalized.subject or not normalized.scaffold or normalized.subject.unpinned or normalized.scaffold.unpinned:
        raise HTTPException(status_code=400, detail="Fully pinned Subject and Scaffold contracts are required.")
    raw_path = Path(str(normalized.raw_result_path or "")).resolve()
    if GBENCH_REPORT_ROOT not in raw_path.parents or not raw_path.is_file():
        raise HTTPException(status_code=400, detail="Native gBench result is outside the controlled report root or missing.")


def replace_gbench_items(db: Session, run: BenchmarkRun, normalized: NormalizedRunResult) -> None:
    db.query(BenchmarkItemResult).filter(BenchmarkItemResult.benchmark_run_id == run.id).delete()
    for item in normalized.items:
        db.add(_to_record(run.id, item))
    db.flush()


def import_gbench_run(db: Session, run_directory: str, name: str) -> BenchmarkRun:
    run_dir = (GBENCH_REPORT_ROOT / run_directory).resolve()
    if run_dir != GBENCH_REPORT_ROOT and GBENCH_REPORT_ROOT not in run_dir.parents:
        raise HTTPException(status_code=400, detail="Invalid gBench run directory.")
    normalized_path = run_dir / "normalized_result.json"
    if not normalized_path.exists():
        raise HTTPException(status_code=404, detail="Normalized gBench result is missing.")
    existing = db.query(BenchmarkRun).filter(BenchmarkRun.normalized_result_path == str(normalized_path)).first()
    if existing:
        return existing
    normalized = NormalizedRunResult.model_validate_json(normalized_path.read_text(encoding="utf-8"))
    _validate_frozen_result(normalized)
    dataset = _dataset(db, normalized)
    subject, scaffold = normalized.subject, normalized.scaffold
    if not subject or not scaffold:
        raise HTTPException(status_code=400, detail="Subject and Scaffold contracts are required.")
    run = BenchmarkRun(name=name, framework="gbench", task_name="gsm8k",
        benchmark_spec_json=normalized.spec.model_dump(mode="json"), run_manifest_json=normalized.manifest.model_dump(mode="json"),
        gate_report_json=normalized.gate_report.model_dump(mode="json"), raw_result_path=normalized.raw_result_path,
        normalized_result_path=str(normalized_path), model_version_id=None, base_model=normalized.spec.model_id,
        adapter_path=None, benchmark_dataset_id=dataset.id, reference_train_dataset_id=None,
        decontamination_enabled=0, contaminated_count=0, use_dynamic_perturbation=0,
        config_snapshot_json={"mode":normalized.spec.mode,"framework":"gbench","suite":"gsm8k"},
        config_hash=normalized.spec.spec_hash(), judge_mode="gbench_official", metrics_json=normalized.metrics,
        subject_json=subject.model_dump(mode="json"), subject_id=subject.stable_id(),
        subject_coverage_json={"covers":subject.covers,"unpinned":subject.unpinned},
        scaffold_json=scaffold.model_dump(mode="json"), scaffold_id=scaffold.stable_id(),
        scaffold_coverage_json={"covers":scaffold.covers,"unpinned":scaffold.unpinned},
        status="completed" if normalized.gate_report.status == "passed" else "gate_failed")
    db.add(run); db.flush(); replace_gbench_items(db, run, normalized); db.commit(); db.refresh(run); return run


def _dataset(db: Session, normalized: NormalizedRunResult) -> Dataset:
    uri=f"gbench://openai/gsm8k@{normalized.spec.dataset_revision}/test"
    existing=db.query(Dataset).filter(Dataset.original_file_path==uri).first()
    if existing:return existing
    dataset=Dataset(name=f"[Official gBench] GSM8K@{normalized.spec.dataset_revision[:12]}", original_file_path=uri,
        converted_file_path=None,file_type="gbench_native",file_size=0,sample_count=1319,formatting="gbench",
        quality_score=100.0,report_json={"framework":"gbench","task":"gsm8k","dataset_revision":normalized.spec.dataset_revision,"split":"test","role":"official_benchmark"},status="frozen")
    db.add(dataset);db.flush();return dataset


def _to_record(run_id:int,item:NormalizedItemResult)->BenchmarkItemResult:
    raw=str(item.raw_output.get("response") or "")
    return BenchmarkItemResult(benchmark_run_id=run_id,sample_index=item.sample_index,framework_sample_id=item.sample_id,
        source_record_json=item.source_record,request_json=item.framework_request,model_input_json=item.model_input.model_dump(mode="json"),
        raw_output_json=item.raw_output,parsed_output_json={"value":item.parsed_output},evidence_json=item.evidence,status=item.status,
        category=item.category,prompt=str(item.source_record.get("question") or ""),perturbed_prompt=None,
        expected_answer=json.dumps(item.reference,ensure_ascii=False) if not isinstance(item.reference,str) else item.reference,
        rollouts_json=[raw],is_contaminated=0,contamination_detail_json={"method":"not_applicable","reason":"official gBench test"},
        verifier_type="gbench_gsm8k_strict_match",score=item.score,is_passed=1 if item.passed else 0,
        judge_detail_json={"framework":"gbench","parsed_output":item.parsed_output,"reference":item.reference,"status":item.status},
        error_tag=item.error_type,error_reason=item.error_reason)
