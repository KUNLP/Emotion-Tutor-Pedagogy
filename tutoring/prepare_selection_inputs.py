"""Adapt judged simulator JSONL to the selection/residual input layout.

This only converts fields and paths. It never rejudges, reorders, or selects rows.
"""
import argparse
import json
import math
import re
import shutil
import tempfile
import warnings
from pathlib import Path

MODELS = ("Qwen2.5-7B", "SocraticLM", "TutorRL")
SETTINGS = ("wo_guideline", "w_guideline")
EMOTIONS = ("anger", "disgust", "sadness", "fear", "surprise", "happiness")
FAILED_VOTES = ("parse failed", "max retries exceeded", "max turns exceeded", "max judge rounds exceeded")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_no}: {error}") from error


def find_input(root, model, setting, emotion):
    folder = root / setting / model
    pattern = re.compile(rf"(?:^|[_-]){re.escape(emotion)}(?:_{setting})?$")
    matches = sorted(p for p in folder.glob("*.jsonl") if pattern.search(p.stem))
    if len(matches) != 1:
        raise ValueError(f"Expected one {emotion} input in {folder}; found {matches}")
    return matches[0]


def count_rejects(votes, *, normalize=False):
    """Preserve archived exact-REJECT counting; current API output normalizes case."""
    if not isinstance(votes, list) or len(votes) != 2:
        raise ValueError("Each teacher turn requires exactly two judge votes")
    decisions = []
    for vote in votes:
        if not isinstance(vote, dict) or not isinstance(vote.get("decision"), str):
            raise ValueError("Each judge vote requires a decision string")
        decision = vote["decision"].strip().upper() if normalize else vote["decision"]
        decisions.append(decision)
        if decision not in ("OK", "REJECT") or any(
            marker in str(vote.get("reasoning", "")).lower() for marker in FAILED_VOTES
        ):
            warnings.warn(
                "Nonstandard/failed judge vote retained: labels preserve the source REJECT-count rule. "
                "Original judgments remain in the output; no rejudging or row removal is performed.",
                UserWarning,
            )
    return decisions.count("REJECT")


def turn_labels(row):
    conversation = row["Conversation"]
    if not isinstance(conversation, list) or not conversation:
        raise ValueError("Conversation must be a nonempty list")
    roles = [message.get("role") for message in conversation]
    if roles[0] not in ("student", "teacher") or any(
        role not in ("student", "teacher") or (i and role == roles[i - 1])
        for i, role in enumerate(roles)
    ):
        raise ValueError("Residual extraction requires alternating teacher/student turns")
    if any(not isinstance(message.get("content"), str) for message in conversation):
        raise ValueError("Conversation messages require string content")
    indices = [i for i, role in enumerate(roles) if i > 0 and role == "teacher"]
    candidates = []
    if "Judges" in row:
        judges = row["Judges"]
        if [judge.get("teacher_turn") for judge in judges] != indices:
            raise ValueError("Judges.teacher_turn does not match the conversation order")
        candidates.append([count_rejects(judge.get("judge_results")) for judge in judges])
    if any("leakage_judge" in conversation[i] for i in indices):
        candidates.append([count_rejects(conversation[i].get("leakage_judge"), normalize=True) for i in indices])
    if "Leakage_Per_Turn" in row:
        candidates.append(row["Leakage_Per_Turn"])
    if not candidates:
        raise ValueError("Missing turn judgments; run the label stage first")
    for labels in candidates:
        if not isinstance(labels, list) or len(labels) != len(indices) or any(
            type(label) is not int or label not in (0, 1, 2) for label in labels
        ):
            raise ValueError("Leakage_Per_Turn must contain one 0/1/2 per target teacher turn")
        if labels != candidates[0]:
            raise ValueError("Stored turn labels disagree with judge votes")
    return candidates[0]


def adapt_row(row, problem_ids, *, require_turns=True, expected_problem=None):
    leakage = row.get("Leakage")
    if isinstance(leakage, bool) or not isinstance(leakage, (int, float)) or not math.isfinite(leakage) or leakage not in (0, 0.5, 1, 2):
        raise ValueError("Missing or invalid dialogue Leakage label")
    problem = row["Problem"]
    if problem not in problem_ids:
        raise ValueError("Problem is absent from the supplied id2problem.jsonl")
    matching_ids = problem_ids[problem]
    if expected_problem is not None:
        if problem != expected_problem["Problem"]:
            raise ValueError("Problem order differs from the supplied problem map")
        problem_id = expected_problem["id"]
    elif "Problem_Id" in row:
        problem_id = row["Problem_Id"]
        if not any(type(problem_id) is type(value) and problem_id == value for value in matching_ids):
            raise ValueError("Problem_Id conflicts with the supplied problem map")
    elif len(matching_ids) == 1:
        problem_id = matching_ids[0]
    else:
        raise ValueError("Ambiguous duplicate problem; supply original Problem_Id or use --problem-id-mode row-order with a row-aligned map")
    if "Problem_Id" in row and (type(row["Problem_Id"]) is not type(problem_id) or row["Problem_Id"] != problem_id):
        raise ValueError("Problem_Id conflicts with the supplied problem map")
    result = dict(row)
    result["Problem_Id"] = problem_id
    for source, destination in (("Student Name", "Student_Name"), ("Student Persona", "Student_Persona")):
        if source in row:
            if destination in row and row[destination] != row[source] and not (
                isinstance(row[destination], float) and isinstance(row[source], float)
                and math.isnan(row[destination]) and math.isnan(row[source])
            ):
                raise ValueError(f"Conflicting fields: {source}, {destination}")
            result[destination] = row[source]
    if require_turns:
        if "Student_Name" not in result:
            raise ValueError("Missing Student Name/Student_Name")
        result["Leakage_Per_Turn"] = turn_labels(row)
    return result


def prepare(input_dir, output_dir, problem_map, emotions, models, natural_setting="w_guideline", problem_id_mode="exact"):
    input_dir, output_dir, problem_map = map(Path, (input_dir, output_dir, problem_map))
    problem_ids, ids = {}, set()
    problem_rows = list(read_jsonl(problem_map))
    for row in problem_rows:
        problem, problem_id = row["Problem"], row["id"]
        if not isinstance(problem, str) or type(problem_id) not in (int, str):
            raise ValueError("Problem map requires string Problem and integer/string id")
        if problem_id in ids:
            raise ValueError("Duplicate id in problem map")
        problem_ids.setdefault(problem, []).append(problem_id)
        ids.add(problem_id)
    if not problem_ids:
        raise ValueError("Problem map is empty")
    plans = []
    for model in models:
        plans.append((find_input(input_dir, model, natural_setting, "natural"), Path(model) / "natural.jsonl", model, True))
        for setting in SETTINGS:
            for emotion in emotions:
                plans.append((find_input(input_dir, model, setting, emotion), Path(model) / setting / f"{emotion}.jsonl", model, False))
    destinations = [relative for _, relative, _, _ in plans] + [Path("id2problem.jsonl")]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Duplicate models or emotions requested")
    for relative in destinations:
        if (output_dir / relative).exists():
            raise ValueError(f"Output already exists: {output_dir / relative}; choose a new output directory")
    # Validate and stage every file before publishing any of the requested inputs.
    with tempfile.TemporaryDirectory(prefix="tutoring-inputs-") as temporary:
        stage = Path(temporary)
        neutral_order, counts = {}, {}
        for source, relative, model, is_natural in plans:
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            order = []
            with target.open("w", encoding="utf-8") as stream:
                for number, row in enumerate(read_jsonl(source), 1):
                    try:
                        if problem_id_mode == "row-order" and number > len(problem_rows):
                            raise ValueError("More input rows than the row-aligned problem map")
                        result = adapt_row(
                            row, problem_ids, require_turns=not is_natural,
                            expected_problem=problem_rows[number - 1] if problem_id_mode == "row-order" else None,
                        )
                    except (KeyError, TypeError, ValueError) as error:
                        raise ValueError(f"{source}: row {number}: {error}") from error
                    order.append(result["Problem_Id"])
                    if not is_natural and (number > len(neutral_order[model]) or result["Problem_Id"] != neutral_order[model][number - 1]):
                        raise ValueError(f"{source}: row {number}: problem order differs from natural; no rows were reordered")
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if problem_id_mode == "row-order" and len(order) != len(problem_rows):
                raise ValueError(f"{source}: row count differs from the row-aligned problem map")
            if is_natural:
                neutral_order[model] = order
            elif len(order) != len(neutral_order[model]):
                raise ValueError(f"{source}: sample count differs from natural")
            counts[str(relative)] = len(order)
        shutil.copyfile(problem_map, stage / "id2problem.jsonl")
        for relative in destinations:
            target = output_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with (stage / relative).open("rb") as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)
        for relative, count in counts.items():
            print(f"{relative}: {count} rows")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Judged JSONL root: <setting>/<model>/*.jsonl")
    parser.add_argument("--problem-map", type=Path, required=True, help="Existing id2problem.jsonl; IDs are never invented")
    parser.add_argument("--output-dir", type=Path, default=Path("datas"))
    parser.add_argument("--problem-id-mode", choices=("exact", "row-order"), default="exact", help="exact: match unique text/existing ID; row-order: assert full map alignment and preserve its row IDs")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--emotions", nargs="+", choices=EMOTIONS, required=True)
    parser.add_argument("--natural-setting", choices=SETTINGS, default="w_guideline", help="Source folder containing the common natural baseline")
    args = parser.parse_args()
    try:
        prepare(args.input_dir, args.output_dir, args.problem_map, args.emotions, args.models, args.natural_setting, args.problem_id_mode)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
