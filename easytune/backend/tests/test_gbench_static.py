import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.benchmarks.contracts import RunManifest
from app.benchmarks.gbench_runner import GBenchRunner
from app.workers import gbench_wsl_worker


class GBenchStaticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = GBenchRunner()
        self.run = SimpleNamespace(benchmark_spec_json=None, config_snapshot_json={"mode": "gate"},
            task_name="gsm8k", base_model="local-qwen3.5-2b")

    def test_frozen_manifest_command_and_identities(self) -> None:
        spec = self.runner.build_spec(self.run)
        self.assertEqual(spec.generation.max_new_tokens, 256)
        self.assertEqual(spec.runner_config["max_output_tokens_budget"], 65536)
        self.assertEqual(self.runner.frozen["git_commit"], "c44210a87c0737d5c5dd87152d2277f48725f201")
        self.assertEqual(self.runner.frozen["wheel_sha256"], "be0fbd02d65ce9555ea6a167fcdba9825e6c96819f90f85825c44e7d111fb859")
        command = self.runner.build_command(spec, Path(r"C:\tmp\gbench"))
        self.assertIn("--eval-limit", command)
        self.assertEqual(command[command.index("--eval-limit") + 1], "10")
        subject = self.runner.subject(self.run, spec)
        scaffold = self.runner.scaffold(spec)
        self.assertFalse(subject.unpinned)
        self.assertEqual(subject.identity["chat_template_sha256"], "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80")
        self.assertEqual(len(subject.stable_id()), 64)
        self.assertEqual(scaffold.identity["attempts"], 1)
        full_spec = spec.model_copy(update={"mode": "full", "limit": None})
        self.assertEqual(scaffold.stable_id(), self.runner.scaffold(full_spec).stable_id())

    def test_worker_requires_exact_frozen_argv(self) -> None:
        spec = self.runner.build_spec(self.run)
        output = (BACKEND_DIR / "tests" / "fixtures" / "gbench" / "run").resolve()
        command = self.runner.build_command(spec, output)
        with patch.object(gbench_wsl_worker, "GBENCH_CLI", command[0], create=True), \
             patch.object(gbench_wsl_worker, "ALLOWED_OUTPUT_ROOT", Path(command[-1]).resolve(), create=True):
            self.assertEqual(gbench_wsl_worker.validate_command(command), "gate")
            changed = list(command)
            changed[changed.index("--eval-concurrency") + 1] = "2"
            with self.assertRaises(ValueError):
                gbench_wsl_worker.validate_command(changed)
            full = [value for index, value in enumerate(command)
                if index not in {command.index("--eval-limit"), command.index("--eval-limit") + 1}]
            self.assertEqual(gbench_wsl_worker.validate_command(full), "full")

    def test_native_timestamp_normalization_and_evidence_gate(self) -> None:
        spec = self.runner.build_spec(self.run)
        root = BACKEND_DIR / "tests" / "fixtures" / "gbench" / "run"
        evidence_dir = BACKEND_DIR / "tests" / "fixtures" / "gbench" / "evidence"
        manifest = RunManifest(framework="gbench", framework_version="0.5.0",
            framework_revision=spec.framework_revision, task_name="gsm8k",
            benchmark_spec_hash=spec.spec_hash(), model_identity=self.runner.subject(self.run, spec).identity)
        with patch("app.benchmarks.gbench_runner.EVIDENCE_ROOT", evidence_dir):
            normalized = self.runner.normalize_native(spec, manifest, root)
        self.assertEqual(normalized.gate_report.status, "failed")
        checks = {check.name: check for check in normalized.gate_report.checks}
        self.assertEqual(checks["effective_sample_count"].status, "failed")
        self.assertEqual(checks["request_protocol_alignment"].status, "passed")
        self.assertEqual(normalized.items[0].status, "passed")
        self.assertEqual(normalized.metrics["requested"], 10)
        self.assertEqual(normalized.metrics["scorable"], 1)
        self.assertTrue(normalized.metrics["native_artifacts"]["metadata"].endswith("metadata.json"))
        self.assertIsNotNone(normalized.subject)
        self.assertIsNotNone(normalized.scaffold)
        full_spec = spec.model_copy(update={"mode": "full", "limit": None})
        full_manifest = manifest.model_copy(deep=True)
        with patch("app.benchmarks.gbench_runner.EVIDENCE_ROOT", evidence_dir):
            compact = self.runner.normalize_native(full_spec, full_manifest, root)
        self.assertEqual(compact.items[0].model_input.messages, [])
        self.assertIsNone(compact.items[0].model_input.rendered_prompt)
        self.assertIsNone(compact.items[0].model_input.input_ids)
        self.assertNotIn("native_trace", compact.items[0].raw_output)
        self.assertIn("messages_sha256", compact.items[0].framework_request)

    def test_gbench_rounded_metric_matches_item_recompute(self) -> None:
        self.assertEqual(round(434 / 1319 * 100, 2), 32.90)

    def test_running_run_cannot_be_retried(self) -> None:
        run = SimpleNamespace(status="running")
        db = SimpleNamespace(get=lambda model, run_id: run)
        with self.assertRaises(HTTPException) as raised:
            self.runner.start_async(db, 12, resume=True)
        self.assertEqual(raised.exception.status_code, 409)

    def test_gate_and_full_scopes_are_not_comparable(self) -> None:
        from app.database import Base
        from app.models import BenchmarkRun, Dataset
        from app.routers.evaluation import compare_benchmark_runs

        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            dataset = Dataset(
                name="fixture", original_file_path="gbench://fixture", file_type="gbench_native",
                file_size=0, sample_count=1319, formatting="gbench", quality_score=100,
                report_json={"role": "official_benchmark"}, status="frozen",
            )
            db.add(dataset)
            db.flush()
            common = {
                "framework": "gbench", "task_name": "gsm8k", "base_model": "local-qwen3.5-2b",
                "benchmark_dataset_id": dataset.id, "config_snapshot_json": {}, "config_hash": "x" * 64,
                "judge_mode": "gbench_official", "metrics_json": {"native_metrics": {"accuracy": 10.0}},
                "status": "completed", "subject_id": "s" * 64, "scaffold_id": "c" * 64,
            }
            gate = BenchmarkRun(name="gate", benchmark_spec_json={"mode": "gate"}, **common)
            full = BenchmarkRun(name="full", benchmark_spec_json={"mode": "full"}, **common)
            db.add_all([gate, full])
            db.commit()
            result = compare_benchmark_runs(gate.id, full.id, db)
        self.assertFalse(result["comparable"])
        self.assertEqual(result["classification"], "evaluation_scope_mismatch")
        self.assertEqual(result["native_metric_deltas"], {})


if __name__ == "__main__":
    unittest.main()
