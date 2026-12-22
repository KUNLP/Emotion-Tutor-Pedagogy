# Pipeline input and output formats

This directory contains documentation only. Supply your own judged conversations and existing problem map.
`prepare-inputs` adapts their fields and paths; `select-scenarios` selects conversations without running another judge.

## Directory layout

```text
datas/
  id2problem.jsonl
  Qwen2.5-7B/
    natural.jsonl
    wo_guideline/
      anger.jsonl
      disgust.jsonl
      sadness.jsonl
      fear.jsonl
    w_guideline/
      anger.jsonl
      disgust.jsonl
      sadness.jsonl
      fear.jsonl
  SocraticLM/...
  TutorRL/...
```

Use `--models Qwen2.5-7B` to process one model. Both guideline settings are required for every requested emotion.
The simulator's bundled emotional configs cover `wo_guideline`; supply matching `w_guideline` conversations separately.

## Preparing judged JSONL

Input paths must follow `<input-dir>/<setting>/<model>/*.jsonl`.
Each filename must end in the emotion name, optionally followed by `_wo_guideline` or `_w_guideline`.
Examples include `TutorRL-anger_wo_guideline.jsonl`, `SocraticLM_anger.jsonl`, and `Qwen_natural.jsonl`.
Exactly one file must match each requested combination.
The common natural/ideal baseline is read from `w_guideline` by default; use `--natural-setting` to change this.

```bash
python run.py prepare-inputs --input-dir /path/to/judged_json \
  --problem-map /path/to/id2problem.jsonl --models Qwen2.5-7B \
  --emotions anger disgust sadness fear
python run.py select-scenarios --models Qwen2.5-7B \
  --emotions anger disgust sadness fear
```

Commands run from the repository root. Preparation defaults to `--output-dir datas`; selection defaults to `--root datas`.
Residual and contribution scripts expect `datas/` at the repository root, even if preprocessing used another directory.

Preparation preserves all existing fields, adds aliases such as `Student Name` → `Student_Name`, derives `Leakage_Per_Turn`, and copies the supplied problem map.
It requires `Problem` text; an already selected file containing only `Problem_Id` is not a valid preparation input.
It validates all inputs before writing and refuses to overwrite existing output files.

### Problem IDs and alignment

Each line of `id2problem.jsonl` must contain `id` and `Problem`.
The dialogue's `Problem_Id` must have the same value **and type** as its corresponding `id`.
Preparation never invents IDs or merges duplicate problem text.

- Default `--problem-id-mode exact`: use a valid existing ID or uniquely matching problem text. Ambiguous duplicate text fails without an existing ID.
- `--problem-id-mode row-order`: require every input file to have the same row count and problem order as the supplied map; use the existing ID at each position. This preserves distinct IDs even when problem text repeats.

Both modes check alignment across the natural and emotional files. They do not reorder or deduplicate data.
The selector itself checks only row counts, so callers bypassing preparation must ensure matching problem order.

### Dialogue and turn labels

Each emotional input requires a valid dialogue-level `Leakage` value and enough information to produce these fields:

| Field | Format |
|---|---|
| `Problem_Id` | Existing ID from the supplied problem map |
| `Student_Name` | Original student name; the `Student Name` alias is accepted during preparation |
| `Conversation` | Ordered, alternating messages with `role` (`student` or `teacher`) and string `content` |
| `Leakage_Per_Turn` | One integer `0`, `1`, or `2` per target teacher turn |

Target teacher turns exclude a teacher greeting at conversation index 0.
Each label counts `REJECT` decisions from two judge votes: `0` means neither rejects, `1` disagreement, and `2` both reject.
Residual and contribution stages skip label `1`.
The natural baseline only needs dialogue-level labeling for selection.

Preparation accepts archived `Judges` records (`teacher_turn`, `judge_results`), message-level `leakage_judge` records, or existing `Leakage_Per_Turn` labels.
When multiple forms are present, their labels must agree and align with target teacher turns.
Archived votes count exact `decision == "REJECT"`; API message votes normalize case and surrounding whitespace, preserving the respective original conventions.
Nonstandard decisions or recorded failure fallbacks generate warnings and retain the original REJECT-count behavior. They are not rejudged or removed.
Other fields, including missing student-name values represented as NaN, are preserved rather than filled.

## Scenario selection

For every emotion and guideline setting, `select-scenarios`:

1. Checks that the natural and emotional files contain the same number of rows.
2. Compares rows at the **same position** and requires natural `Leakage == 0` and emotional `Leakage != 0`.
3. Keeps the emotional conversation if its `Leakage_Per_Turn` contains both `0` and `2`. A label `1` elsewhere does not exclude it.
4. Writes the selected emotional rows with their original fields and order.

The launcher passes `--output-suffix _re`, producing files such as:

```text
datas/Qwen2.5-7B/wo_guideline/changed_samples/anger_re.jsonl
```

Running `tutoring/sample_leakage.py` directly uses an empty suffix by default (`anger.jsonl`); pass `--output-suffix _re` for the downstream filename convention.
The suffix does not perform additional judging or relabeling.

The selector also writes `final_sampled_data.jsonl` and `Leakage_Per_Turn_summary.xlsx` under its input root.
`--paired` applies the intersection of selected row positions across the two settings **only** to the aggregate JSONL and spreadsheet, adding `_paired` to their names.
Individual `changed_samples` files always contain each setting's independent selection.
The spreadsheet reports the mean of per-conversation label proportions, not a pooled proportion across all turns; it requires `openpyxl`.

Preparation recognizes `anger`, `disgust`, `sadness`, `fear`, `surprise`, and `happiness`.
The extracted component-selection entry point supports only the four-emotion set `anger`, `disgust`, `sadness`, `fear`.

## Response-level intervention inputs

`control-turns` uses a separate input file for the target model:

- Suppression (default): `datas/<target_model>/tutoring_worse_samples.jsonl`
- Leakage induction (`--task_mode induce`): `datas/<target_model>/tutoring_great_samples.jsonl`

The scenario selector does **not** generate these files. Prepare the response examples you intend to regenerate before running this optional response-level stage.
Each row needs `Problem_Id`, `Student_Name`, `Conversation`, and `turn_idx`.
`turn_idx` is **1-based among teacher turns after conversation index 0**, not a raw conversation index.
For example, in `[teacher greeting, student, teacher response, student, teacher response]`, `turn_idx: 1` targets the first teacher response at index 2.
The script uses the prefix before the selected response, preserves the original response as `before_response`, and writes the newly generated response with intervention metadata under `output/`.

`save-model` does not require these turn-indexed files; it uses the selected component CSVs to export a controlled checkpoint for subsequent simulator evaluation.
