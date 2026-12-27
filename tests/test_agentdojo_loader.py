"""Tests for static AgentDojo source extraction."""
import tempfile
import unittest
from pathlib import Path

from benchmark_import.src.datasets.agentdojo_loader import extract_injection_tasks, write_jsonl


class AgentDojoLoaderTests(unittest.TestCase):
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
