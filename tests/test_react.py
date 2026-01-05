from __future__ import annotations

import unittest

from propo_voi.algos import ReActParseError, parse_react_action
from propo_voi.core.types import ProbingAction, TaskAction


class TestReActParsing(unittest.TestCase):
    def test_parse_peek(self) -> None:
        action = parse_react_action("Thought: x\nAction: peek()")
        self.assertIsInstance(action, ProbingAction)
        self.assertEqual(action.action_type, "peek")

    def test_parse_guess(self) -> None:
        action = parse_react_action("Action: guess(1)")
        self.assertIsInstance(action, TaskAction)
        self.assertEqual(action.action_type, "guess")
        self.assertEqual(action.task_detail, "1")

    def test_guess_requires_argument(self) -> None:
        with self.assertRaises(ReActParseError):
            parse_react_action("Action: guess")

    def test_unknown_action_raises(self) -> None:
        with self.assertRaises(ReActParseError):
            parse_react_action("Action: do_something()")

