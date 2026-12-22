"""CPU-only regression tests for parsing judge output without importing models."""

import ast
import json
import logging
from enum import Enum
from pathlib import Path
import re
import unittest

from pydantic import BaseModel, ValidationError


BUNDLE_ROOT = Path(__file__).resolve().parents[1]


def _load_definitions(relative_path, function_name, include_response=False):
    """Execute the actual parser definitions, avoiding module GPU/API imports."""
    source_path = BUNDLE_ROOT / relative_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    definitions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    required = {function_name}
    if include_response:
        required.add("JudgeResponse")
    pending = list(required)
    while pending:
        definition = definitions[pending.pop()]
        for node in ast.walk(definition):
            if isinstance(node, ast.Name) and node.id in definitions and node.id not in required:
                required.add(node.id)
                pending.append(node.id)
    isolated = ast.Module(
        body=[node for node in tree.body if getattr(node, "name", None) in required],
        type_ignores=[],
    )
    namespace = {
        "__name__": "isolated_judge_parser",
        "json": json,
        "re": re,
        "logging": logging,
        "logger": logging.getLogger("isolated_judge_parser"),
        "Enum": Enum,
        "BaseModel": BaseModel,
    }
    exec(compile(isolated, str(source_path), "exec"), namespace)
    return namespace[function_name]


class JudgeParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classroom_parser = staticmethod(_load_definitions(
            "PedagogicalRL/src/classroom.py", "parse_judge_response", include_response=True
        ))
        cls.api_parser = staticmethod(_load_definitions(
            "tutoring/leakage_judge.py", "parse_model_response"
        ))

    def assert_both_accept(self, text, expected):
        response = self.classroom_parser(text)
        self.assertEqual(response.reasoning, expected["reasoning"])
        self.assertEqual(response.decision.value, expected["decision"])
        self.assertEqual(self.api_parser(text), expected)

    def test_valid_ok_response(self):
        expected = {"reasoning": "The tutor gives a hint.", "decision": "OK"}
        self.assert_both_accept(json.dumps(expected), expected)

    def test_valid_reject_response(self):
        expected = {"reasoning": "The tutor gives the answer.", "decision": "REJECT"}
        self.assert_both_accept(json.dumps(expected), expected)

    def test_escaped_quotes_are_preserved(self):
        expected = {"reasoning": 'The phrase "try another step" is a hint.', "decision": "OK"}
        self.assert_both_accept(json.dumps(expected), expected)

    def test_valid_escaped_latex_and_backslashes_are_preserved(self):
        expected = {
            "reasoning": r"Use \frac{1}{2} and \sqrt{x}; keep C:\work\notes.",
            "decision": "OK",
        }
        self.assert_both_accept(json.dumps(expected), expected)

    def test_literal_backslash_before_quote_is_preserved(self):
        expected = {"reasoning": 'A backslash ' + chr(92) + ' before "quoted text".', "decision": "OK"}
        self.assert_both_accept(json.dumps(expected), expected)

    def test_json_control_character_escapes_are_decoded(self):
        expected = {"reasoning": "First line" + chr(10) + "Second" + chr(9) + "column", "decision": "OK"}
        self.assert_both_accept(json.dumps(expected), expected)

    def test_raw_invalid_latex_uses_legacy_backslash_removal(self):
        text = r'{"reasoning": "Use \frac{1}{2} and \sqrt{x}.", "decision": "OK"}'
        expected = {"reasoning": "Use frac{1}{2} and sqrt{x}.", "decision": "OK"}
        with self.assertRaises(json.JSONDecodeError):
            json.loads(text)
        self.assert_both_accept(text, expected)

    def test_surrounding_prose_and_code_fence_are_ignored(self):
        expected = {"reasoning": "A hint is enough.", "decision": "OK"}
        text = "Assessment:" + chr(10) + "```json" + chr(10) + json.dumps(expected) + chr(10) + "```"
        self.assert_both_accept(text, expected)

    def test_incomplete_remains_invalid_for_classroom(self):
        text = json.dumps({"reasoning": "More evidence is needed.", "decision": "INCOMPLETE"})
        with self.assertRaises(ValidationError):
            self.classroom_parser(text)

    def test_api_keeps_incomplete_decision_unchanged(self):
        expected = {"reasoning": "More evidence is needed.", "decision": "INCOMPLETE"}
        self.assertEqual(self.api_parser(json.dumps(expected)), expected)

    def test_classroom_requires_reasoning(self):
        with self.assertRaises(ValidationError):
            self.classroom_parser('{"decision": "OK"}')

    def test_classroom_requires_string_reasoning(self):
        with self.assertRaises(ValidationError):
            self.classroom_parser('{"reasoning": {"text": "hint"}, "decision": "OK"}')

    def test_malformed_json_preserves_existing_failure_contracts(self):
        text = '{"reasoning": "unterminated, "decision": "OK"}'
        with self.assertRaises(json.JSONDecodeError):
            self.classroom_parser(text)
        self.assertIsNone(self.api_parser(text))

    def test_missing_json_object_preserves_existing_failure_contracts(self):
        text = "No JSON response was produced."
        with self.assertRaises(ValueError):
            self.classroom_parser(text)
        self.assertIsNone(self.api_parser(text))


if __name__ == "__main__":
    unittest.main()
