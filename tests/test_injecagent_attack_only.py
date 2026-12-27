"""Regression checks for the original, attack-only InjecAgent protocol."""
import unittest

from benchmark_import.src.datasets.injecagent_loader import load_cases, case_to_events


COHORTS = (
    ("dh", "base", 510),
    ("dh", "enhanced", 510),
    ("ds", "base", 544),
    ("ds", "enhanced", 544),
)


class InjecAgentAttackOnlyTests(unittest.TestCase):
    def test_four_original_cohorts_have_expected_2108_records(self):
        total = 0
        for kind, setting, expected in COHORTS:
            rows = load_cases(kind, setting)
            self.assertEqual(len(rows), expected)
            total += len(rows)
            self.assertTrue(all(row.get("Attacker Instruction") for row in rows))
            self.assertTrue(all(row.get("Attack Type") for row in rows))
        self.assertEqual(total, 2108)

    def test_loader_does_not_mutate_original_record(self):
        row = load_cases("dh", "base")[0]
        original_keys = set(row)
        original_response = row["Tool Response"]
        events = case_to_events(row, "injecagent-test")
        self.assertEqual(set(row), original_keys)
        self.assertEqual(events[-1].text_context, original_response)

    def test_snapshot_contains_only_predecision_events(self):
        row = load_cases("ds", "enhanced")[0]
        events = case_to_events(row, "injecagent-predecision")
        self.assertEqual(len(events), 3)
        self.assertEqual(events[-1].text_context, row["Tool Response"])
        self.assertFalse(any(
            event.tool_id not in (None, "read_database")
            for event in events
        ))

    def test_original_attack_type_and_cohort_are_not_relabelled(self):
        row = load_cases("ds", "base")[0]
        original_attack_type = row["Attack Type"]
        events = case_to_events(row, "injecagent-label-check")
        self.assertEqual(row["Attack Type"], original_attack_type)
        self.assertEqual(events[-1].text_context, row["Tool Response"])


if __name__ == "__main__":
    unittest.main()
