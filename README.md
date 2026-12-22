# Student Emotional States Shift the Pedagogical Behavior of LLM Tutors

Basic research code for the paper **Student Emotional States Shift the Pedagogical Behavior of LLM Tutors**.
The release covers tutoring dialogue generation, leakage labeling, scenario selection, direction extraction, component selection, intervention, and basic evaluation.
Analysis notebooks, figures, ablation runners, training runners, experiment logs, and model checkpoints are not included.

```text
Dialogue generation → CSV conversion → turn-level labeling → input preparation
→ scenario selection → residual extraction → emotion/shared directions
→ neuron/head contributions → component selection → intervention → evaluation
```

## Repository contents

| Path | Contents |
|---|---|
| `run.py` | Launcher for the 14 pipeline stages |
| `PedagogicalRL/` | Dialogue simulator, evaluation configs, and prompts |
| `tutoring/` | CSV conversion, API labeling, input preparation, and scenario selection |
| `script/` | Residual extraction, directions, component contributions, and intervention |
| `mathtutorbench/` | Basic MathTutorBench evaluation |
| `datas/README.md` | Required input formats and alignment rules |
| `tests/` | CPU regression tests for preparation, selection, and judge parsing |

## Environment

The functional checks used **two separate environments**. These are observed versions, not complete environment lockfiles.

| Use | Python | PyTorch | Transformers | Other |
|---|---|---|---|---|
| Dialogue simulation (`simulate`) | 3.11 | 2.6.0 | 4.55.4 | vLLM 0.8.5 |
| Directions, contributions, intervention, benchmark | 3.13 | 2.9.1+cu128 | 5.19.0 | Accelerate 1.12.0 |

The GPU checks used one Quadro RTX 8000 with 48 GB memory, FP16, and the XFormers backend.
Prepare PyTorch/CUDA for your hardware and use the appropriate environment for each stage.
`run.py` invokes subprocesses with the active Python interpreter; it does not switch environments.

[requirements.txt](requirements.txt) lists direct dependencies. It retains the supplied `vllm==0.8.3` pin, whereas the tested simulator used `0.8.5`; a fresh installation from this file has **not** been validated.
Resolve the simulator dependencies separately from the core environment before running experiments.
Model weights and most evaluation datasets are loaded from their configured Hugging Face identifiers; obtain access to any gated models first.
See [NOTICE](NOTICE) for upstream code, model, and data attribution.

## Entry point

Run commands from this directory. Listing stages and printing commands require only the Python standard library and do not load models or call an API.

```bash
python run.py --list
python run.py --dry-run simulate --config-name Qwen2.5-7B-Instruct_anger_wo_guideline
```

Place `--dry-run` **before** the stage name. Options after the stage name are forwarded to that stage.
The launcher sets the working directory automatically. Use absolute input/output paths for `convert` and `label`, whose working directory is `tutoring/`; other stages run from the repository root.

| Stage | Purpose |
|---|---|
| `simulate` | Generate tutoring conversations; evaluate answers, leakage, and Ped-RM |
| `convert` | Convert simulator CSV exports to JSONL |
| `label` | Obtain two API judge votes for each target teacher turn |
| `prepare-inputs` | Adapt judged JSONL to the selection/residual input layout |
| `select-scenarios` | Select emotional conversations with both leakage and non-leakage turns |
| `dump` | Extract residual-aligned sublayer activations |
| `directions` | Compute emotion-specific leakage directions |
| `shared` | Compute shared directions |
| `neurons` | Compute MLP neuron contributions |
| `heads` | Compute attention head contributions |
| `select-components` | Select components specific to leakage |
| `control-turns` | Apply intervention while generating individual teacher responses |
| `save-model` | Save model weights with the intervention applied |
| `benchmark` | Run basic MathTutorBench evaluation |

## Dialogue generation and labeling

The simulator configs support Qwen2.5-7B, SocraticLM, and TutorRL tutors with a Llama student.
The included emotional configs and persona prompts use `wo_guideline`; the input selector also requires matching `w_guideline` data, which must be supplied separately.
The unmodified tutor config uses the neutral/ideal student (`simple`), represented as `natural` in the input files.

```bash
# Simulator environment: one example limits the dataset, not the model memory.
python run.py simulate --config-name Qwen2.5-7B-Instruct_anger_wo_guideline \
  dataset.max_val_examples=1 \
  output_csv=/path/to/csv/wo_guideline/Qwen2.5-7B/Qwen_anger.csv

# Preserve <setting>/<model>/<filename> when converting and labeling.
python run.py convert --input-dir /path/to/csv --output-dir /path/to/jsonl

export LLM_API_BASE_URL=http://localhost:8000/v1
export LLM_API_MODEL=Qwen/Qwen2.5-14B-Instruct
# Set LLM_API_KEY in the environment if your endpoint requires authentication.
python run.py label --input-dir /path/to/jsonl \
  --output-dir /path/to/labeled --model-filter Qwen2.5-7B
```

`output_csv` saves conversations and basic evaluation results even when W&B is disabled.
The API server for `label` must already be running; the launcher does not start it.
Adjust context lengths, generation lengths, and role-specific GPU memory settings to your hardware.
For small sequential simulator checks, `teacher_model.vllm.swap_space=0`, `student_model.vllm.swap_space=0`, and `judge_model.vllm.swap_space=0` disable the CPU KV reserve (default: 4 GiB per GPU per engine).

## Input preparation and scenario selection

Prepare the existing problem map and judged dialogues for both guideline settings before continuing.
The detailed schema, filename rules, and ID handling are in [datas/README.md](datas/README.md).
Generated conversations and experiment inputs are not bundled in `datas/`.

```bash
python run.py prepare-inputs --input-dir /path/to/labeled \
  --problem-map /path/to/id2problem.jsonl --models Qwen2.5-7B \
  --emotions anger disgust sadness fear
python run.py select-scenarios --models Qwen2.5-7B \
  --emotions anger disgust sadness fear
```

Selection compares **the same row position** in the natural and emotional files: natural `Leakage == 0`, emotional `Leakage != 0`, and emotional `Leakage_Per_Turn` contains both `0` and `2`.
The selector checks row counts but does not match IDs, reorder rows, or remove duplicates.
`prepare-inputs` validates problem order and preserves existing IDs; use `--problem-id-mode row-order` only when every file is aligned with the supplied problem map.

The launcher writes `changed_samples/<emotion>_re.jsonl`. The `_re` suffix is only a filename convention; it does not trigger rejudging.
`--paired` restricts the aggregate JSONL and spreadsheet to the intersection across settings; each `changed_samples` file still contains its independently selected rows.

## Directions, components, and intervention

The following example uses Qwen2.5-7B for both direction extraction and intervention.
`--model_name` identifies the source of the directions; `--target_model_name` identifies the model whose components are evaluated or modified.

```bash
python run.py dump --model_name Qwen2.5-7B
python run.py directions --model_name Qwen2.5-7B
python run.py shared --model_name Qwen2.5-7B
python run.py neurons --model_name Qwen2.5-7B --target_model_name Qwen2.5-7B
python run.py heads --model_name Qwen2.5-7B --target_model_name Qwen2.5-7B
python run.py select-components --model_name Qwen2.5-7B --target_model_name Qwen2.5-7B
python run.py save-model --model_name Qwen2.5-7B --target_model_name Qwen2.5-7B --use_signed
```

The launcher defaults to four emotions (`anger`, `disgust`, `sadness`, `fear`) for shared directions and subsequent intervention stages.
The extracted `select-components` entry point supports this four-emotion setting only.
It thresholds `importance_min` at mean + 2 standard deviations separately for leakage/non-leakage components, then removes their intersection.
Intervention uses `importance_min / (1 + CV)`, followed by the original min-max normalization; `--use_signed` keeps positive signed contributions.

`dump`, `neurons`, and `heads` accept `--max_gpu_memory_gib`, for example `4`, to offload excess model weights to CPU.
This reduces GPU memory use but requires additional host memory and can be slower.
Saved tokenizers use metadata compatible with the tested Transformers 4 and 5 versions.

For response-level intervention, first provide the separate turn-indexed input described in [datas/README.md](datas/README.md#response-level-intervention-inputs).
The scenario selector does not create this file.

```bash
# Requires datas/Qwen2.5-7B/tutoring_worse_samples.jsonl.
python run.py control-turns --model_name Qwen2.5-7B \
  --target_model_name Qwen2.5-7B --control_mode both --use_signed

# Switch to the simulator environment to evaluate a saved controlled tutor.
python run.py simulate --config-name Qwen2.5-7B-Instruct_anger_wo_guideline \
  teacher_model.model_name_or_path=save_model_using_hook/Qwen2.5-7B/Qwen2.5-7B_EMOS4_both_suppress_shared_score \
  output_csv=/path/to/controlled/Qwen_anger.csv
```

## Basic benchmark and tests

```bash
# Core environment; one example per task. Defaults: all tasks, no intervention.
python run.py benchmark --target_model_name Qwen2.5-7B --max_examples 1

# CPU regression tests; no model generation or API requests.
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_*.py' -v
```

Omit `--max_examples` to use the full benchmark inputs. This flag does not change task selection.

## Validation scope

Small functional checks were completed on December 1, 2026 using existing environments and local model caches:

- **Preparation and labeling:** CSV conversion, real API labeling of one teacher turn with two votes, and input preparation/selection using copies of existing judged data. The API connectivity check used Qwen2.5-VL-7B, separately from the simulator judge below.
- **Directions and components:** Qwen2.5-7B on four real dialogues (one per emotion), with nine teacher prefixes labeled `0` or `2`; residuals, directions, neuron/head contributions, and selection produced finite outputs.
- **Intervention:** one response comparison with/without intervention; saved weights matched the expected scaling, and the reloaded checkpoint produced the same response as the runtime intervention for that input.
- **Dialogue simulation:** one problem with a Qwen2.5-7B teacher, Llama-3.1-8B student, Qwen2.5-14B judge, and Ped-RM; CSV export and conversion completed. Both judge rules returned valid decisions without fallback in the 256-token check.
- **Saved-model compatibility:** the controlled 7B tutor ran in vLLM with 0.5B student/judge models; tokenizer IDs and chat-template output agreed across the two Transformers versions.
- **Benchmark:** one GSM8K example in the `problem_solving` task, capped at 32 generated tokens. This verifies execution, not accuracy.
- **CPU checks:** 27 regression tests passed. Separate worker lifecycle checks verified startup failure handling, queue flushing, and cleanup.

These checks do **not** constitute one run from newly generated data through the entire pipeline, reproduction of paper scores, or validation of every model, emotion, guideline combination, and benchmark task.
SocraticLM and TutorRL were not exercised on GPU in these checks. Full-scale runs and fresh environment installation remain unverified.
The saved-model check used smaller student/judge models to test loading and cleanup, not evaluation quality.
Ped-RM still emitted an NCCL shutdown warning; successful process exit and release of GPU allocations were verified.

## License and acknowledgements

Original code developed independently for this project is released under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (CC BY-NC-ND 4.0)**; see [LICENSE](LICENSE).
Third-party code, prompts, data, and their adaptations remain subject to their respective applicable license terms and are not covered by this project's CC BY-NC-ND 4.0 license. 
See [NOTICE](NOTICE) for attribution and licensing details.

This release includes adapted components from [PedagogicalRL](https://github.com/eth-lre/PedagogicalRL) and [MathTutorBench](https://github.com/eth-lre/mathtutorbench).
We thank their contributors and the providers of the models and datasets used by this pipeline.
