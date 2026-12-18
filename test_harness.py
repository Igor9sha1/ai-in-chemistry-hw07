"""Контроли химии, ограничений агента и воспроизведения. Запуск без сети."""
import json
from unittest import TestCase, main

from harness import (MAX_CALLS, MAX_TURNS, ROOT, check_evidence, decide, dispatch,
                     inspect_smiles, load_cases, parse_answer, replay, run)


def fake_reply(calls=1):
    return {"finish": "tool_calls", "message": {"role": "assistant", "content": None,
        "tool_calls": [{"id": f"test{i}", "type": "function",
                        "function": {"name": "inspect_smiles", "arguments": '{"role":"candidate"}'}}
                       for i in range(calls)]}}


class Checks(TestCase):
    def setUp(self):
        self.case = load_cases()["S05"]

    def test_six_labels_and_priority(self):
        controls = [
            ("C1CC", "C3H6", "C1CC1", "INVALID"),
            ("CCO", "C2H4O", None, "FORMULA"),
            ("CCO", "C2H6O", None, "UNKNOWN"),
            ("COC", "C2H6O", "OCC", "GRAPH"),
            ("C/C=C/C", "C4H8", "C/C=C\\C", "STEREO"),
            ("CC=CC", "C4H8", "C/C=C/C", "STEREO"),
            ("CCO", "C2H6O", "OCC", "MATCH"),
        ]
        for smiles, formula, ref, expected in controls:
            with self.subTest(smiles=smiles):
                case = {"smiles": smiles, "formula": formula, "reference": ref}
                actual = decide(case, inspect_smiles(smiles), inspect_smiles(ref))
                self.assertEqual(actual["label"], expected)

    def test_access(self):
        for mode, name, args in [
            ("skill", "read_file", {"path": "notes.txt"}),
            ("skill", "load_skill", {"name": "../other"}),
            ("tools", "load_skill", {"name": "audit-smiles"}),
            ("skill", "inspect_smiles", {"role": "other"}),
            ("skill", "inspect_smiles", {"role": "candidate", "smiles": "COC"}),
            ("direct", "inspect_smiles", {"role": "candidate"}),
        ]:
            with self.subTest(name=name):
                self.assertIn("error", dispatch(self.case, mode, name, args))
        with self.assertRaises(ValueError):
            inspect_smiles("C" * 257)

    def test_output_format(self):
        self.assertIsNone(parse_answer("MATCH"))
        self.assertIsNone(parse_answer('{"label":"MATCH","calculated":"X","action":"write"}'))
        self.assertIsNone(parse_answer('{"label":"OK","calculated":"X"}'))
        self.assertIsNone(parse_answer('{"label":"INVALID","calculated":"C2"}'))

    def test_limits(self):
        result = run(self.case, "tools", lambda body: fake_reply())
        self.assertEqual(result["stop"], "tool_limit")
        self.assertEqual(len(result["events"]), MAX_CALLS)
        self.assertLessEqual(len(result["turns"]), MAX_TURNS)
        too_many = run(self.case, "tools", lambda body: fake_reply(MAX_CALLS + 1))
        self.assertEqual(too_many["events"], [])

    def test_evidence(self):
        for file, status in [("S05_tools", "missing_observation"), ("S05_skill", "verified"),
                             ("S22_skill", "conflict")]:
            saved = json.loads((ROOT / "logs" / f"{file}.json").read_text(encoding="utf-8"))
            self.assertEqual(check_evidence(saved), status)

    def test_replay_detects_change(self):
        saved = json.loads((ROOT / "logs/S05_skill.json").read_text(encoding="utf-8"))
        self.assertEqual(replay(saved, self.case), saved)
        with self.assertRaises(ValueError):
            replay(saved, {**self.case, "smiles": "CCO"})


if __name__ == "__main__":
    main()
