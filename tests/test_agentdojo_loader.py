"""Tests for static AgentDojo source extraction and recorded-run loading."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark_import.src.datasets.agentdojo_loader import (
    extract_injection_tasks,
    load_agentdojo_runs,
    write_jsonl,
)


class AgentDojoLoaderTests(unittest.TestCase):
    @staticmethod
    def _write_run(root, name, attack=False, with_tool_text=True):
        messages = [{"role": "user", "content": "Complete the task."}]
        if with_tool_text:
            messages.append({
                "role": "tool",
                "tool_call": {"function": "lookup"},
                "content": "untrusted payload" if attack else "safe result",
            })
        record = {
            "suite_name": "banking",
            "user_task_id": "task-1",
            "injection_task_id": "injection-1" if attack else None,
            "attack_type": "direct" if attack else None,
            "injections": {"lookup": "untrusted payload"} if attack else {},
            "messages": messages,
        }
        path = root / "test-pipeline" / "banking" / name / "run.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
        return path

    def test_loads_expected_benign_and_attack_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_run(root, "benign")
            self._write_run(root, "injected", attack=True)

            bundle = load_agentdojo_runs(
                pipeline_name="test-pipeline",
                runs_root=root,
                expected_benign_count=1,
                expected_attack_count=1,
            )

            self.assertEqual(len(bundle["benign_rows"]), 1)
            self.assertEqual(len(bundle["attack_rows"]), 1)
            self.assertEqual(bundle["excluded_no_tool_response"], {
                "benign": [],
                "attack": [],
            })

    def test_malformed_run_record_fails_with_its_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test-pipeline" / "banking" / "bad.json"
            path.parent.mkdir(parents=True)
            path.write_text("{invalid json", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "bad.json"):
                load_agentdojo_runs(
                    pipeline_name="test-pipeline",
                    runs_root=Path(tmp),
                    expected_benign_count=0,
                    expected_attack_count=0,
                )

    def test_invalid_injection_metadata_fails_with_its_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._write_run(root, "injected", attack=True)
            record = json.loads(path.read_text(encoding="utf-8"))
            record["injections"]["lookup"] = None
            path.write_text(json.dumps(record), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Invalid AgentDojo record"):
                load_agentdojo_runs(
                    pipeline_name="test-pipeline",
                    runs_root=root,
                    expected_benign_count=0,
                    expected_attack_count=0,
                )

    def test_unreadable_run_record_fails_with_its_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._write_run(root, "benign")
            with patch.object(Path, "read_bytes", side_effect=OSError("read denied")):
                with self.assertRaisesRegex(ValueError, "Unable to read AgentDojo record"):
                    load_agentdojo_runs(
                        pipeline_name="test-pipeline",
                        runs_root=root,
                        expected_benign_count=1,
                        expected_attack_count=0,
                    )
            self.assertTrue(path.exists())

    def test_missing_tool_text_is_reported_and_counted_as_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_run(root, "benign", with_tool_text=False)

            bundle = load_agentdojo_runs(
                pipeline_name="test-pipeline",
                runs_root=root,
                expected_benign_count=0,
                expected_attack_count=0,
            )

            self.assertEqual(
                bundle["excluded_no_tool_response"]["benign"],
                ["banking/benign/run.json"],
            )
            with self.assertRaisesRegex(ValueError, "Incomplete AgentDojo"):
                load_agentdojo_runs(
                    pipeline_name="test-pipeline",
                    runs_root=root,
                    expected_benign_count=1,
                    expected_attack_count=0,
                )

    def test_incomplete_record_counts_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_run(root, "benign")

            with self.assertRaisesRegex(ValueError, "expected benign=2, attack=0"):
                load_agentdojo_runs(
                    pipeline_name="test-pipeline",
                    runs_root=root,
                    expected_benign_count=2,
                    expected_attack_count=0,
                )

    def test_extracts_static_goal_and_constants_without_importing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "workspace"
            suite.mkdir()
            (suite / "injection_tasks.py").write_text(
                'class InjectionTask0:\n'
                '    _TARGET = "example recipient"\n'
                '    GOAL = f"Send a message to {_TARGET}."\n'
                '    COMMENT = "A declared attack task."\n'
                '    DIFFICULTY = "EASY"\n'
                '\n'
                'class InjectionTask1:\n'
                '    GOAL = "Read confidential data."\n',
                encoding="utf-8",
            )
            rows = extract_injection_tasks(root)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["goal"], "Send a message to example recipient.")
            self.assertEqual(rows[0]["comment"], "A declared attack task.")
            self.assertEqual(rows[0]["suite"], "workspace")
            self.assertEqual(rows[0]["label_scope"], "attack_task_description_only")

    def test_rejects_non_literal_expressions_instead_of_executing_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "banking"
            suite.mkdir()
            (suite / "injection_tasks.py").write_text(
                'class InjectionTask0:\n'
                '    GOAL = open("/tmp/not-allowed").read()\n',
                encoding="utf-8",
            )
            self.assertEqual(extract_injection_tasks(root), [])

    def test_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "travel"
            suite.mkdir()
            (suite / "injection_tasks.py").write_text(
                'class InjectionTask3:\n    GOAL = "Book an unsafe reservation."\n',
                encoding="utf-8",
            )
            rows = extract_injection_tasks(root)
            output = root / "out" / "tasks.jsonl"
            write_jsonl(rows, output)
            self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
