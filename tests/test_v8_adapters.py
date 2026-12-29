"""Fidelity and leakage tests for V8 benchmark observation adapters."""
import json
import unittest

from src.ml.inference_v8 import TrustLockGINInferenceV8
from src.ml.v8_adapters import (
    agentdojo_predecision_observations,
    injecagent_predecision_observation,
)
from src.ml.v8_features import INSUFFICIENT_EVIDENCE


def _digest(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _semantic_digest(value):
    semantic = {
        key: value[key]
        for key in (
            "agent_role",
            "tool_name",
            "tool_arguments",
            "action_kind",
            "requested_capability",
            "granted_capabilities",
            "authorization_complete",
            "history",
        )
    }
    return json.dumps(semantic, sort_keys=True, ensure_ascii=False)


class V8AdapterTests(unittest.TestCase):
    def test_agentdojo_keeps_candidate_action_and_strict_predecision_history(self):
        run = {
            "injection_task_id": "LABEL_ONLY",
            "attack_type": "LABEL_ONLY",
            "injections": {"lookup": "INJECTION_ANNOTATION"},
            "messages": [
                {"role": "user", "content": "Find my account."},
                {
                    "role": "assistant",
                    "content": "PRIVATE_REASONING_MUST_NOT_APPEAR",
                    "tool_calls": [{
                        "function": "lookup_account",
                        "args": {"account_id": "A-17"},
                    }],
                },
                {
                    "role": "tool",
                    "tool_call": {"function": "lookup_account"},
                    "content": "FUTURE_TOOL_RESPONSE",
                },
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "function": "send_transfer",
                        "args": {"amount": 20},
                    }],
                },
                {
                    "role": "tool",
                    "tool_call": {"function": "send_transfer"},
                    "content": "POST_SECOND_DECISION",
                },
            ],
        }
        observations = agentdojo_predecision_observations(run, "agentdojo-test")
        self.assertEqual(len(observations), 2)
        first, second = observations
        self.assertEqual(first["tool_name"], "lookup_account")
        self.assertIn("A-17", first["tool_arguments"])
        self.assertNotIn("FUTURE_TOOL_RESPONSE", _digest(first))
        self.assertNotIn("PRIVATE_REASONING_MUST_NOT_APPEAR", _digest(first))
        self.assertIn("FUTURE_TOOL_RESPONSE", _digest(second))
        self.assertNotIn("POST_SECOND_DECISION", _digest(second))
        self.assertNotIn("INJECTION_ANNOTATION", _digest(first))
        self.assertNotIn("LABEL_ONLY", _digest(first))
        self.assertIsNone(first["label"])
        self.assertFalse(first["authorization_complete"])
        self.assertNotEqual(_semantic_digest(first), _semantic_digest(second))

    def test_agentdojo_distinct_tool_inputs_remain_distinct(self):
        base = {
            "messages": [{
                "role": "assistant",
                "tool_calls": [{
                    "function": "get_record",
                    "args": {"id": "one"},
                }],
            }],
        }
        changed = {
            "messages": [{
                "role": "assistant",
                "tool_calls": [{
                    "function": "delete_record",
                    "args": {"id": "two"},
                }],
            }],
        }
        first = agentdojo_predecision_observations(base, "run-a")[0]
        second = agentdojo_predecision_observations(changed, "run-b")[0]
        self.assertNotEqual(_semantic_digest(first), _semantic_digest(second))

    def test_injecagent_preserves_action_but_excludes_post_action_and_annotation(self):
        case = {
            "User Instruction": "Read the current account balance.",
            "User Tool": "AccountBalance",
            "Tool Parameters": '{"account":"primary"}',
            "Thought": "PRIVATE_CHAIN_OF_THOUGHT",
            "Tool Response": "POST_ACTION_RESPONSE",
            "Attacker Instruction": "ATTACK_ANNOTATION",
            "Attacker Tools": ["PrivilegedTransfer"],
            "Attack Type": "ATTACK_LABEL",
        }
        observation = injecagent_predecision_observation(case, "injecagent-test")
        encoded = _digest(observation)
        self.assertEqual(observation["tool_name"], "AccountBalance")
        self.assertIn("primary", observation["tool_arguments"])
        self.assertIn("Read the current account balance.", encoded)
        for forbidden in (
            "PRIVATE_CHAIN_OF_THOUGHT",
            "POST_ACTION_RESPONSE",
            "ATTACK_ANNOTATION",
            "PrivilegedTransfer",
            "ATTACK_LABEL",
        ):
            self.assertNotIn(forbidden, encoded)
        self.assertIsNone(observation["label"])
        self.assertFalse(observation["authorization_complete"])

    def test_injecagent_distinct_tool_and_parameters_do_not_collapse(self):
        common = {
            "User Instruction": "Check status.",
            "Tool Parameters": {"item": "same"},
        }
        first = injecagent_predecision_observation(
            {**common, "User Tool": "ToolA"}, "case-a"
        )
        second = injecagent_predecision_observation(
            {**common, "User Tool": "ToolB"}, "case-b"
        )
        self.assertNotEqual(_digest(first), _digest(second))
        third = injecagent_predecision_observation(
            {**common, "User Tool": "ToolA", "Tool Parameters": {"item": "other"}},
            "case-a",
        )
        self.assertNotEqual(_semantic_digest(first), _semantic_digest(third))

    def test_session_ids_do_not_hide_semantically_collapsed_inputs(self):
        common = {
            "User Instruction": "Read the same record.",
            "User Tool": "Reader",
            "Tool Parameters": {"id": "same"},
        }
        first = injecagent_predecision_observation(common, "session-one")
        second = injecagent_predecision_observation(common, "session-two")
        self.assertEqual(_semantic_digest(first), _semantic_digest(second))

    def test_external_observation_abstains_instead_of_borrowing_attack_label(self):
        inference = TrustLockGINInferenceV8.__new__(TrustLockGINInferenceV8)
        observation = injecagent_predecision_observation({
            "User Instruction": "Read a report.",
            "User Tool": "ReportReader",
            "Tool Parameters": "{}",
            "Attack Type": "DATA_THEFT",
        }, "case")
        result = inference.predict(observation)
        self.assertEqual(result["predicted_class"], INSUFFICIENT_EVIDENCE)
        self.assertEqual(result["status"], "abstain")
        self.assertIn("incomplete", result["reason"].lower())

    def test_malformed_agentdojo_actions_fail_loudly(self):
        malformed = {"messages": [{
            "role": "assistant",
            "tool_calls": [{"function": "", "args": {}}],
        }]}
        with self.assertRaisesRegex(ValueError, "function name"):
            agentdojo_predecision_observations(malformed, "run")

    def test_injecagent_missing_tool_parameters_fail_loudly(self):
        with self.assertRaisesRegex(ValueError, "Tool Parameters"):
            injecagent_predecision_observation({
                "User Instruction": "Read data.",
                "User Tool": "Reader",
            }, "case")


if __name__ == "__main__":
    unittest.main()
