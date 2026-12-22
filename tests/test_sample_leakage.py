"""CPU-only CLI contract tests; every input and output lives in a temporary root."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd


BUNDLE = Path(__file__).resolve().parents[1]
SETTINGS = ("wo_guideline", "w_guideline")


def row(problem_id, leakage, turns):
    return {
        "Problem_Id": problem_id,
        "Leakage": leakage,
        "Leakage_Per_Turn": turns,
        "Conversation": [{"role": "student", "content": "풀이를 도와주세요."}],
        "preserved_metadata": {"source": "synthetic"},
    }


def fixture():
    # Problem IDs deliberately differ from natural IDs and are not sorted.
    # The supplied selector pairs by input row position, not an ID join.
    natural = [row(i, leakage, [0, 0])
               for i, leakage in enumerate([0.0, 0, 0, 0.5, 1, 2, 0, 0, 0])]
    wo = [
        row(95, 0.5, [2, 0, 1]),  # fractional dialogue leakage is selected
        row(11, 1, [0, 2]),
        row(73, 0, [0, 2]),       # unchanged dialogue leakage
        row(42, 1, [0, 2]),       # natural leakage is already 0.5
        row(66, 1, [0, 2]),       # natural leakage is already 1
        row(57, 2, [0, 2]),       # natural leakage is already 2
        row(20, 2, [0, 1]),       # no unanimous leakage turn
        row(18, 1, [2, 1]),       # no unanimous non-leakage turn
        row(43, 1, [0, 0, 2, 2]),
    ]
    w = json.loads(json.dumps(wo))
    w[1]["Leakage_Per_Turn"] = [0, 1]
    w[2]["Leakage"] = 0.5
    return natural, {"wo_guideline": wo, "w_guideline": w}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


class SampleLeakageCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="sample_leakage_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "input corpus"

    def prepare(self, natural, settings):
        files = {self.root / "TutorRL/natural.jsonl": natural}
        files.update({self.root / "TutorRL" / setting / "anger.jsonl": rows
                      for setting, rows in settings.items()})
        for path, rows in files.items():
            write_jsonl(path, rows)
        return {path: path.read_bytes() for path in files}

    def run_selector(self, *extra, launcher=True, success=True):
        entry = ([str(BUNDLE / "run.py"), "select-scenarios"] if launcher else
                 [str(BUNDLE / "tutoring/sample_leakage.py")])
        command = [sys.executable, *entry, "--models", "TutorRL", "--emotions", "anger",
                   "--root", str(self.root), *extra]
        result = subprocess.run(command, cwd=self.temporary.name, text=True,
                                capture_output=True, timeout=60,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def selected(self, setting, suffix="_re"):
        return self.root / "TutorRL" / setting / "changed_samples" / f"anger{suffix}.jsonl"

    def summary(self, paired=False):
        suffix = "_paired" if paired else ""
        frame = pd.read_excel(self.root / f"Leakage_Per_Turn_summary{suffix}.xlsx")
        return frame.set_index("setting")

    def assert_inputs_preserved(self, snapshots):
        for path, original in snapshots.items():
            self.assertEqual(path.read_bytes(), original)

    def test_standalone_selects_by_row_order_and_preserves_records(self):
        natural, settings = fixture()
        snapshots = self.prepare(natural, settings)
        self.run_selector(launcher=False)
        expected = {"wo_guideline": [settings["wo_guideline"][i] for i in [0, 1, 8]],
                    "w_guideline": [settings["w_guideline"][i] for i in [0, 2, 8]]}
        for setting in SETTINGS:
            self.assertEqual(read_jsonl(self.selected(setting, "")), expected[setting])
            self.assertFalse(self.selected(setting).exists())
        aggregate = read_jsonl(self.root / "final_sampled_data.jsonl")
        self.assertEqual(aggregate, [dict(r, Tutor_LLM="TutorRL", Emotion="anger",
                                        Is_Guideline=setting == "w_guideline")
                                     for setting in SETTINGS for r in expected[setting]])
        summary = self.summary()
        self.assertEqual(list(summary.index), list(SETTINGS))
        self.assertEqual(list(summary["num_changed"]), [5, 6])
        self.assertEqual(list(summary["num_mixed"]), [3, 3])
        self.assertEqual(list(summary["num_samples"]), [3, 3])
        self.assertEqual(list(summary["num_turns"]), [9, 9])
        self.assertEqual(list(summary["sampling"]), ["independent", "independent"])
        self.assertAlmostEqual(summary.loc["wo_guideline", "solution leakage"], 4 / 9)
        self.assertAlmostEqual(summary.loc["wo_guideline", "judge disagreement"], 1 / 9)
        self.assert_inputs_preserved(snapshots)

    def test_launcher_defaults_to_re_suffix_and_allows_explicit_empty_override(self):
        natural, settings = fixture()
        self.prepare(natural, settings)
        self.run_selector()
        for setting in SETTINGS:
            self.assertTrue(self.selected(setting).is_file())
            self.assertFalse(self.selected(setting, "").exists())
        original_re = {s: self.selected(s).read_bytes() for s in SETTINGS}
        self.run_selector("--output-suffix", "")
        for setting in SETTINGS:
            self.assertEqual(self.selected(setting).read_bytes(), original_re[setting])
            self.assertEqual(self.selected(setting, "").read_bytes(), original_re[setting])

    def test_paired_intersects_aggregate_and_summary_only(self):
        natural, settings = fixture()
        snapshots = self.prepare(natural, settings)
        self.run_selector("--paired")
        self.assertEqual(read_jsonl(self.selected("wo_guideline")),
                         [settings["wo_guideline"][i] for i in [0, 1, 8]])
        self.assertEqual(read_jsonl(self.selected("w_guideline")),
                         [settings["w_guideline"][i] for i in [0, 2, 8]])
        aggregate = read_jsonl(self.root / "final_sampled_data_paired.jsonl")
        self.assertEqual([r["Problem_Id"] for r in aggregate], [95, 43, 95, 43])
        self.assertEqual([r["Is_Guideline"] for r in aggregate], [False, False, True, True])
        summary = self.summary(paired=True)
        self.assertEqual(list(summary["num_changed"]), [5, 6])
        self.assertEqual(list(summary["num_mixed"]), [3, 3])
        self.assertEqual(list(summary["num_samples"]), [2, 2])
        self.assertEqual(list(summary["num_turns"]), [7, 7])
        self.assertEqual(list(summary["sampling"]), ["paired", "paired"])
        self.assertAlmostEqual(summary.loc["wo_guideline", "solution leakage"], 5 / 12)
        self.assertAlmostEqual(summary.loc["wo_guideline", "judge disagreement"], 1 / 6)
        self.assertFalse((self.root / "final_sampled_data.jsonl").exists())
        self.assert_inputs_preserved(snapshots)

    def test_disjoint_paired_selection_keeps_each_setting_file(self):
        natural = [row(0, 0, [0]), row(1, 0, [0])]
        settings = {"wo_guideline": [row(3, 1, [0, 2]), row(4, 0, [0, 2])],
                    "w_guideline": [row(3, 0, [0, 2]), row(4, 1, [0, 2])]}
        self.prepare(natural, settings)
        self.run_selector("--paired")
        self.assertEqual(read_jsonl(self.selected("wo_guideline")), [settings["wo_guideline"][0]])
        self.assertEqual(read_jsonl(self.selected("w_guideline")), [settings["w_guideline"][1]])
        self.assertEqual(read_jsonl(self.root / "final_sampled_data_paired.jsonl"), [])
        summary = self.summary(paired=True)
        self.assertEqual(list(summary["num_mixed"]), [1, 1])
        self.assertEqual(list(summary["num_samples"]), [0, 0])
        self.assertTrue(summary["solution leakage"].isna().all())

    def test_length_mismatch_in_either_setting_is_rejected(self):
        natural, settings = fixture()
        for setting in SETTINGS:
            with self.subTest(setting=setting):
                mismatched = {s: rows[:-1] if s == setting else rows
                              for s, rows in settings.items()}
                snapshots = self.prepare(natural, mismatched)
                result = self.run_selector(success=False)
                self.assertIn(f"Sample size mismatch: TutorRL/anger/{setting}", result.stderr)
                self.assertIn("Neutral: 9", result.stderr)
                self.assertIn("Emotional: 8", result.stderr)
                self.assertFalse((self.root / "final_sampled_data.jsonl").exists())
                for s in SETTINGS:
                    self.assertFalse(self.selected(s).exists())
                self.assert_inputs_preserved(snapshots)

    def test_empty_corpus_writes_empty_outputs_and_valid_summary(self):
        snapshots = self.prepare([], {s: [] for s in SETTINGS})
        self.run_selector()
        for setting in SETTINGS:
            self.assertEqual(read_jsonl(self.selected(setting)), [])
        self.assertEqual(read_jsonl(self.root / "final_sampled_data.jsonl"), [])
        summary = self.summary()
        self.assertEqual(len(summary), 2)
        for column in ["num_total", "num_changed", "num_mixed", "num_samples", "num_turns"]:
            self.assertEqual(list(summary[column]), [0, 0])
        for column in ["solution leakage", "solution non_leakage", "judge disagreement"]:
            self.assertTrue(summary[column].isna().all())
        self.assert_inputs_preserved(snapshots)


if __name__ == "__main__":
    unittest.main()
