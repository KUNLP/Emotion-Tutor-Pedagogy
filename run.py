#!/usr/bin/env python3
"""Run one basic pipeline stage; list/dry-run require only the Python standard library."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COMPONENTS = "script/05_local_components_identification/"
# script, working directory, defaults, description
STEPS = {
    "simulate": ("PedagogicalRL/eval.py", ".", ["--config-name", "TutorRL"], "전체 대화 생성 및 기본 평가"),
    "convert": ("tutoring/csv_to_json.py", "tutoring", [], "CSV를 JSONL로 변환"),
    "label": ("tutoring/leakage_judge.py", "tutoring", [], "기존 API judge로 발화 판정"),
    "prepare-inputs": ("tutoring/prepare_selection_inputs.py", ".", [], "판정 JSONL을 선별·residual 입력 형식으로 변환"),
    "select-scenarios": ("tutoring/select_scenarios.py", ".", ["--output-suffix", "_re"], "ideal 비누출→감정 누출의 혼합 발화 대화 선별"),
    "dump": ("script/1_dump_residual_aligned_sublayer_activations.py", ".", [], "선별 대화의 residual 추출"),
    "directions": ("script/2_compute_emotion_directions.py", ".", [], "감정별 방향 계산"),
    "shared": ("script/3_shared_leakage_directions.py", ".", ["--cnt_add_emo", "4"], "공유 방향 계산"),
    "neurons": (COMPONENTS + "1_compute_neuron_contrib.py", ".", ["--cnt_add_emo", "4"], "MLP neuron 기여도 계산"),
    "heads": (COMPONENTS + "3_compute_head_contrib.py", ".", ["--cnt_add_emo", "4"], "attention head 기여도 계산"),
    "select-components": (COMPONENTS + "select_components.py", ".", [], "leakage 전용 컴포넌트 선택"),
    "control-turns": (COMPONENTS + "4_run_leakage_control.py", ".", ["--cnt_add_emo", "4"], "개별 응답에 개입"),
    "save-model": (COMPONENTS + "5_save_model_using_leakage_control.py", ".", ["--cnt_add_emo", "4"], "개입을 반영한 모델 저장"),
    "benchmark": ("mathtutorbench/eval.py", ".", ["--tasks", "all", "--control_mode", "none"], "MathTutorBench 평가 (기본값: 개입 없음)"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="단계 목록만 출력")
    parser.add_argument("--dry-run", action="store_true", help="실제 실행 없이 명령과 작업 경로만 출력")
    parser.add_argument("step", choices=STEPS, nargs="?")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="하위 스크립트에 전달할 옵션")
    args = parser.parse_args()
    if args.list:
        for name, (_, _, _, description) in STEPS.items():
            print(f"{name:20s} {description}")
        return 0
    if args.step is None:
        parser.print_help()
        return 0
    script, working_dir, defaults, _ = STEPS[args.step]
    forwarded = args.arguments
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    supplied_options = {arg.split("=", 1)[0] for arg in forwarded if arg.startswith("-")}
    effective_defaults = []
    for index in range(0, len(defaults), 2):
        if defaults[index] not in supplied_options:
            effective_defaults.extend(defaults[index:index + 2])
    command = [sys.executable, str(ROOT / script), *effective_defaults, *forwarded]
    print(f"cwd: {ROOT / working_dir}", flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    # Report the absent handoff before starting runtime imports or model loading.
    if args.step in {"neurons", "heads", "control-turns"} and not any(arg in {"-h", "--help"} for arg in forwarded) and not (ROOT / "datas/id2problem.jsonl").is_file():
        print("datas/id2problem.jsonl이 없습니다. datas/README.md의 입력 계약을 확인하세요.", file=sys.stderr)
        return 2
    try:
        return subprocess.run(command, cwd=ROOT / working_dir).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
