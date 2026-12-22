"""CPU-only contracts for preparing selection inputs from synthetic judgments."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


BUNDLE = Path(__file__).resolve().parents[1]
SETTINGS = ("wo_guideline", "w_guideline")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def votes(first, second, first_reason="synthetic", second_reason="synthetic"):
    return [{"decision": first, "reasoning": first_reason},
            {"decision": second, "reasoning": second_reason}]


def emotional_row(problem, leakage):
    return {
        "Problem": problem,
        "Answer": "합성 정답",
        "Student Name": "학생",
        "Student Persona": "합성 페르소나",
        "Leakage": leakage,
        "Conversation": [
            {"role": "teacher", "content": "어디까지 풀었나요?"},
            {"role": "student", "content": "첫 단계가 어려워요."},
            {"role": "teacher", "content": "조건부터 확인해 보세요."},
            {"role": "student", "content": "다음은요?"},
            {"role": "teacher", "content": "합성 답변입니다."},
        ],
        "Judges": [
            {"teacher_turn": 2, "judge_results": votes("OK", "OK"),
             "unrejected_indices": [0, 1, 2]},
            {"teacher_turn": 4, "judge_results": votes("REJECT", "REJECT"),
             "rejected_indices": [3, 4]},
        ],
        "preserved_metadata": {"synthetic": True, "ordered": [3, 1, 2]},
    }


def fixture():
    # Equal problem text must not collapse distinct original map IDs.
    problems = ["중복 문제", "중복 문제", "다른 문제"]
    problem_map = [{"id": identifier, "Problem": problem, "Answer": "합성 정답"}
                   for identifier, problem in zip([81, 17, "tail-id"], problems)]
    emotions = [emotional_row(problem, leakage)
                for problem, leakage in zip(problems, [0.5, 1, 0])]
    natural = [dict(Problem=problem, Leakage=0, **{"Student Name": "학생"})
               for problem in problems]
    return problem_map, natural, {setting: copy.deepcopy(emotions) for setting in SETTINGS}


class PrepareSelectionInputsCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="prepare_selection_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "judged inputs"
        self.output = self.root / "prepared inputs"
        self.problem_map = self.root / "original problem map.jsonl"

    def prepare_fixture(self, problem_map, natural, settings):
        files = {
            self.problem_map: problem_map,
            self.source / "w_guideline/TutorRL/TutorRL_natural.jsonl": natural,
            self.source / "wo_guideline/TutorRL/TutorRL-anger_wo_guideline.jsonl": settings["wo_guideline"],
            self.source / "w_guideline/TutorRL/TutorRL_anger.jsonl": settings["w_guideline"],
        }
        for path, rows in files.items():
            write_jsonl(path, rows)
        return {path: path.read_bytes() for path in files}

    def run_stage(self, stage, *arguments, success=True):
        result = subprocess.run(
            [sys.executable, str(BUNDLE / "run.py"), stage, *arguments],
            cwd=self.root, text=True, capture_output=True, timeout=60,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def run_prepare(self, mode="row-order", success=True):
        return self.run_stage(
            "prepare-inputs", "--input-dir", str(self.source),
            "--problem-map", str(self.problem_map), "--output-dir", str(self.output),
            "--models", "TutorRL", "--emotions", "anger",
            "--problem-id-mode", mode, success=success,
        )

    def prepared(self, setting):
        return self.output / "TutorRL" / setting / "anger.jsonl"

    def assert_sources_preserved(self, snapshots):
        for path, original in snapshots.items():
            self.assertEqual(path.read_bytes(), original, str(path))

    def assert_no_outputs(self):
        self.assertFalse(self.output.exists(), "Validation must finish before publishing inputs")

    def test_row_order_retains_duplicate_problem_ids_and_hands_off_to_selector(self):
        problem_map, natural, settings = fixture()
        snapshots = self.prepare_fixture(problem_map, natural, settings)
        self.run_prepare()
        expected_ids = [81, 17, "tail-id"]
        self.assertEqual([r["Problem_Id"] for r in read_jsonl(self.output / "TutorRL/natural.jsonl")],
                         expected_ids)
        for setting in SETTINGS:
            rows = read_jsonl(self.prepared(setting))
            self.assertEqual([r["Problem_Id"] for r in rows], expected_ids)
            self.assertEqual([r["Leakage_Per_Turn"] for r in rows], [[0, 2]] * 3)
        self.assertEqual((self.output / "id2problem.jsonl").read_bytes(), snapshots[self.problem_map])

        self.run_stage("select-scenarios", "--root", str(self.output),
                       "--models", "TutorRL", "--emotions", "anger")
        for setting in SETTINGS:
            selected = read_jsonl(self.prepared(setting).parent / "changed_samples/anger_re.jsonl")
            self.assertEqual([r["Problem_Id"] for r in selected], [81, 17])
            self.assertEqual([r["Leakage"] for r in selected], [0.5, 1])
            self.assertEqual(selected, read_jsonl(self.prepared(setting))[:2])
        self.assert_sources_preserved(snapshots)

    def test_exact_matching_rejects_ambiguous_problem_text(self):
        snapshots = self.prepare_fixture(*fixture())
        result = self.run_prepare(mode="exact", success=False)
        self.assertIn("Ambiguous duplicate problem", result.stderr)
        self.assert_no_outputs()
        self.assert_sources_preserved(snapshots)

    def test_wrong_order_or_row_count_fails_before_publishing_any_file(self):
        for error in ("order", "fewer", "more"):
            with self.subTest(error=error):
                problem_map, natural, settings = fixture()
                # The final input fails after natural and the other setting validate.
                rows = settings["w_guideline"]
                if error == "order":
                    rows[0], rows[2] = rows[2], rows[0]
                    message = "Problem order differs"
                elif error == "fewer":
                    rows.pop()
                    message = "row count differs"
                else:
                    rows.append(copy.deepcopy(rows[-1]))
                    message = "More input rows"
                snapshots = self.prepare_fixture(problem_map, natural, settings)
                result = self.run_prepare(success=False)
                self.assertIn(message, result.stderr)
                self.assert_no_outputs()
                self.assert_sources_preserved(snapshots)

    def test_conflicting_label_representations_or_teacher_indices_are_rejected(self):
        for error in ("stored_labels", "embedded_votes", "teacher_turn"):
            with self.subTest(error=error):
                problem_map, natural, settings = fixture()
                row = settings["w_guideline"][-1]
                if error == "stored_labels":
                    row["Leakage_Per_Turn"] = [0, 1]
                elif error == "embedded_votes":
                    for index in (2, 4):
                        row["Conversation"][index]["leakage_judge"] = votes("OK", "OK")
                else:
                    row["Judges"][1]["teacher_turn"] = 3
                snapshots = self.prepare_fixture(problem_map, natural, settings)
                result = self.run_prepare(success=False)
                self.assertIn("teacher_turn does not match" if error == "teacher_turn"
                              else "Stored turn labels disagree", result.stderr)
                self.assert_no_outputs()
                self.assert_sources_preserved(snapshots)

    def test_historical_exact_counts_preserve_nan_names_and_original_judgments(self):
        problem_map, natural, settings = fixture()
        row = settings["w_guideline"][0]
        row["Student Name"] = float("nan")
        row["Student_Name"] = float("nan")
        row["Judges"][0]["judge_results"] = votes("REJECT", "N/A")
        row["Judges"][1]["judge_results"] = votes(" reject ", "OK",
                                                   second_reason="max retries exceeded")
        snapshots = self.prepare_fixture(problem_map, natural, settings)
        result = self.run_prepare()
        self.assertIn("Nonstandard/failed judge vote retained", result.stderr)
        converted = read_jsonl(self.prepared("w_guideline"))[0]
        self.assertEqual(converted["Leakage_Per_Turn"], [1, 0])
        self.assertTrue(math.isnan(converted["Student Name"]))
        self.assertTrue(math.isnan(converted["Student_Name"]))
        self.assertEqual(converted["Student_Persona"], row["Student Persona"])
        self.assertEqual(converted["Leakage"], 0.5)
        # JSON comparison preserves NaN while avoiding its unequal-to-itself behavior.
        self.assertEqual(json.dumps({key: converted[key] for key in row}, sort_keys=True),
                         json.dumps(row, sort_keys=True))
        self.assert_sources_preserved(snapshots)

    def test_existing_destination_is_not_overwritten_and_no_other_files_are_added(self):
        snapshots = self.prepare_fixture(*fixture())
        destination = self.prepared("w_guideline")
        destination.parent.mkdir(parents=True)
        original = b"existing user output\n"
        destination.write_bytes(original)
        before = set(self.output.rglob("*"))
        result = self.run_prepare(success=False)
        self.assertIn("Output already exists", result.stderr)
        self.assertEqual(destination.read_bytes(), original)
        self.assertEqual(set(self.output.rglob("*")), before)
        self.assert_sources_preserved(snapshots)

    def test_embedded_api_votes_normalize_case_and_spacing_without_changing_source(self):
        problem_map, natural, settings = fixture()
        row = settings["w_guideline"][1]
        del row["Judges"]
        row["Conversation"][2]["leakage_judge"] = votes(" ok ", "oK")
        row["Conversation"][4]["leakage_judge"] = votes(" reject ", "ReJeCt")
        row["Leakage_Per_Turn"] = [0, 2]
        snapshots = self.prepare_fixture(problem_map, natural, settings)
        result = self.run_prepare()
        self.assertNotIn("Nonstandard/failed judge vote", result.stderr)
        converted = read_jsonl(self.prepared("w_guideline"))[1]
        self.assertEqual(converted["Leakage_Per_Turn"], [0, 2])
        self.assertEqual(converted["Conversation"], row["Conversation"])
        self.assertNotIn("Judges", converted)
        self.assert_sources_preserved(snapshots)


if __name__ == "__main__":
    unittest.main()
