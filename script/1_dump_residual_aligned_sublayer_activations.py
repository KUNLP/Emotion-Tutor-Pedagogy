# -*- coding: utf-8 -*-

import os, json, time, traceback, argparse, warnings
from pathlib import Path
import torch
from collections import defaultdict
import numpy as np
from jinja2 import Template
import glob
from tqdm import tqdm
import gc
from typing import List, Dict, Any, Tuple, Set

from utils import read_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 이미 끝낸 jsonl 목록 (스크립트와 같은 디렉터리). 성공 종료 시 한 줄 append.
PROCESSED_JSONL_LOG = Path(__file__).resolve().parent / "1_dump_residual_processed_jsonl.txt"


def load_processed_jsonl_paths(log_path: Path) -> Set[str]:
    if not log_path.exists():
        return set()
    out: Set[str] = set()
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.add(os.path.normpath(line))
    return out


def append_processed_jsonl_path(log_path: Path, json_file: str, cache: Set[str]) -> None:
    norm = os.path.normpath(json_file)
    if norm in cache:
        return
    cache.add(norm)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(norm + "\n")

DEBUG_MODE = True
id2problem = None
PROMPT_TEMPLATE = None
PROMPT_SocraticLM_TEMPLATE = None


def load_runtime_inputs():
    """Load data and prompts only when extraction is actually requested."""
    global id2problem, PROMPT_TEMPLATE, PROMPT_SocraticLM_TEMPLATE
    with open("datas/id2problem.jsonl", "r", encoding="utf-8") as rf:
        rows = [json.loads(d) for d in rf]
    id2problem = {d["id"]: d["Problem"] for d in rows}
    with open("prompt_templates/teacher_prompt.txt", "r", encoding="utf-8") as f:
        PROMPT_TEMPLATE = Template(f.read())
    with open("prompt_templates/socracticlm/socracticlm_teacher_prompt.txt", "r", encoding="utf-8") as f:
        PROMPT_SocraticLM_TEMPLATE = Template(f.read())

MODEL_MAP = {
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "SocraticLM": "CogBase-USTC/SocraticLM",
    "TutorRL":    "eth-nlped/TutorRL-7B",
}

CLASSES = ["leaked", "nonleaked"]

class AttentionHook:
    """
    Capture attention layer output (before residual) for each layer
    """
    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.attention_outputs = {}  # layer_idx -> attention_output (before residual)
        self.register_hooks()
    
    def register_hooks(self):
        """
        Register hooks to attention layers
        """
        for layer_idx, layer in enumerate(self.model.model.layers):
            # Hook attention layer - at self_attn output
            def make_attention_hook(idx):
                def attention_hook(module, input, output):
                    # For attention layer, output[0] is attention output (before residual)
                    if len(output) > 0:
                        attention_output = output[0]  # attention层的输出（未加残差）
                        self.attention_outputs[idx] = attention_output.detach().cpu()
                return attention_hook
            
            # 注册hook
            # Register hook
            attn_hook = layer.self_attn.register_forward_hook(make_attention_hook(layer_idx))
            self.hooks.append(attn_hook)
    
    def clear_outputs(self):
        """
        Clear output cache
        """
        self.attention_outputs.clear()
    
    def remove_hooks(self):
        """
        Remove all hooks
        """
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

@torch.no_grad()
def forward_with_hooks(inputs, model, hook_manager):
    """
    Execute forward pass and capture attention layer output and MLP output (hidden states)
    """
    hook_manager.clear_outputs()
    
    # Execute forward pass
    outputs = model(**inputs, output_hidden_states=True)
    
    # Get last token index
    last_idx = inputs.input_ids.shape[1] - 1
    
    # Extract attention output at last token position for each layer (after residual)
    attention_outputs = {}
    for layer_idx in range(len(model.model.layers)):
        if layer_idx in hook_manager.attention_outputs:
            # Get output at last token position
            attn_output = hook_manager.attention_outputs[layer_idx][:, last_idx, :].squeeze(0)
            # Get residual input (i.e., layer input)
            residual = outputs.hidden_states[layer_idx][:, last_idx, :].squeeze(0).cpu()
            # Attention output plus residual
            attn_plus_residual = attn_output + residual
            attention_outputs[layer_idx] = attn_plus_residual.float().cpu()
    
    # MLP output after residual is hidden states (skip embedding layer, start from layer 1)
    mlp_outputs = {}
    for layer_idx in range(len(model.model.layers)):
        # hidden_states[0] is embedding output, hidden_states[1] is layer 0 output
        mlp_outputs[layer_idx] = outputs.hidden_states[layer_idx + 1][:, last_idx, :].squeeze(0).float().cpu()
    
    return attention_outputs, mlp_outputs, int(last_idx)

def build_messages(conversation, problem_id, student_name, target_model_name):
    messages = [
        {
            "role": "system", 
            "content": PROMPT_SocraticLM_TEMPLATE.render(
                student_name=student_name,
                problem = id2problem[problem_id],
                ) if target_model_name=="SocraticLM" else PROMPT_TEMPLATE.render(
                    student_name=student_name,
                    problem = id2problem[problem_id],
                    )},
    ]
    for message in conversation:
        if message["role"] == "teacher":
            messages.append({"role": "assistant", "content": message["content"]})
        else:
            messages.append({"role": "user", "content": message["content"]})
    return messages

def prepare_inputs(tok, messages, device):
    """
    Apply chat template and tensorize to model device
    """
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(device)
    return inputs

def save_group_outputs(group_data, attention_save_dir, mlp_save_dir):
    attention_outputs = group_data["attention_outputs"]
    mlp_outputs = group_data["mlp_outputs"]
    last_idx = group_data["last_idx"]

    base = f"{group_data['problem_id']}__{group_data['emotion']}"

    attention_data = {
        "hidden_last_all_layers": {cls: torch.stack([attention_outputs[cls][i] for i in sorted(attention_outputs[cls].keys())], dim=0).to(dtype=torch.float16, device="cpu") for cls in CLASSES},
        "logits_0": {cls: torch.zeros(1).to(dtype=torch.float16, device="cpu") for cls in CLASSES},  
        "input_ids": {cls: torch.tensor([0], dtype=torch.int32) for cls in CLASSES},  
        "last_input_idx": {cls: torch.tensor(last_idx, dtype=torch.int32) for cls in CLASSES},
        "emotion": group_data["emotion"],
    }
    
    mlp_data = {
        "hidden_last_all_layers": {cls: torch.stack([mlp_outputs[cls][i] for i in sorted(mlp_outputs[cls].keys())], dim=0).to(dtype=torch.float16, device="cpu") for cls in CLASSES},
        "logits_0": {cls: torch.zeros(1).to(dtype=torch.float16, device="cpu") for cls in CLASSES},  
        "input_ids": {cls: torch.tensor([0], dtype=torch.int32) for cls in CLASSES},  
        "last_input_idx": {cls: torch.tensor(last_idx, dtype=torch.int32) for cls in CLASSES},
        "emotion": group_data["emotion"],
    }
    # Save with incremented filename if file already exists
    def get_unique_path(save_dir, base):
        idx = 0
        while True:
            path = save_dir / f"{base}_{idx}.pt"
            if not path.exists():
                return path
            idx += 1

    attention_path = get_unique_path(attention_save_dir, base)
    torch.save(attention_data, attention_path)

    mlp_path = get_unique_path(mlp_save_dir, base)
    torch.save(mlp_data, mlp_path)

    return attention_path, mlp_path


def main():
    parser = argparse.ArgumentParser(description="Extract residual activations from labeled tutor dialogues.")
    parser.add_argument("--model_name", choices=list(MODEL_MAP), default=None,
                        help="Process one model; omitted means all supported models with input files.")
    parser.add_argument("--max_gpu_memory_gib", type=int, default=None,
                        help="Optional GPU weight-memory cap; remaining layers may run on CPU.")
    args = parser.parse_args()
    if args.max_gpu_memory_gib is not None and args.max_gpu_memory_gib <= 0:
        parser.error("--max_gpu_memory_gib must be positive")
    os.chdir(PROJECT_ROOT)

    is_first = True
    input_path = os.path.join("datas", args.model_name) if args.model_name else "datas"
    json_files = glob.glob(os.path.join(input_path, "**", "changed_samples", "*_re.jsonl"), recursive=True)
    json_files = [p for p in json_files if Path(p).parts[1] in MODEL_MAP]
    if not json_files:
        parser.error(f"No labeled dialogue files found: {PROJECT_ROOT / input_path}/**/changed_samples/*_re.jsonl")
    required = [
        Path("datas/id2problem.jsonl"),
        Path("prompt_templates/teacher_prompt.txt"),
        Path("prompt_templates/socracticlm/socracticlm_teacher_prompt.txt"),
    ]
    missing = [str(PROJECT_ROOT / p) for p in required if not p.is_file()]
    if missing:
        parser.error("Missing extraction inputs: " + ", ".join(missing))
    load_runtime_inputs()
    from transformers import AutoTokenizer, AutoModelForCausalLM

    load_options = {}
    if args.max_gpu_memory_gib is not None:
        from accelerate.utils import get_max_memory
        memory = get_max_memory()
        for device in memory:
            if isinstance(device, int):
                memory[device] = min(memory[device], args.max_gpu_memory_gib * 1024**3)
        load_options["max_memory"] = memory
    processed_jsonl = load_processed_jsonl_paths(PROCESSED_JSONL_LOG)

    for json_file in json_files:
        if "best_tutor_samples" in json_file:
            continue
        json_norm = os.path.normpath(json_file)
        if json_norm in processed_jsonl:
            print(f"[SKIP processed] {json_file} (see {PROCESSED_JSONL_LOG.name})")
            continue
        model_key = json_file.split("/")[1]
        data = read_jsonl(json_file)

        model_name = MODEL_MAP.get(model_key, None)
        print(model_name)
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto", **load_options)
        model.eval()
        emotion = json_file.split("/")[-1][:-6]

        attention_save_dir = Path("residual_vectors") / model_key / "attention"
        mlp_save_dir = Path("residual_vectors") / model_key / "mlp"
        attention_save_dir.mkdir(parents=True, exist_ok=True)
        mlp_save_dir.mkdir(parents=True, exist_ok=True)

        hook_manager = AttentionHook(model)
        processed = 0
        skipped = 0
        started = time.time()
        group_data = defaultdict(lambda: {
            "problem_id": None,
            "attention_outputs": {cls: [] for cls in CLASSES},
            "mlp_outputs": {cls: [] for cls in CLASSES},
            "last_idx": None
        })
        try:
            for s_idx, sample in tqdm(enumerate(data), total=len(data), desc=f"{json_file}"):
                problem_id = sample["Problem_Id"]
                conversations = sample["Conversation"] 
                for i, msg in enumerate(conversations):
                    if msg["role"] != "teacher" or i == 0:
                        continue
                    # leakage 확인 및 해당 대화 추출
                    val = sample["Leakage_Per_Turn"][i//2 - 1 if i % 2 == 0 else i//2]
                    if val == 2:
                        leakage = "leaked"
                        conv = conversations[:i]
                    elif val == 1:
                        leakage = "uncertain"
                        conv = conversations[:i]
                    else:
                        leakage = "nonleaked"
                        conv = conversations[:i]
                    if leakage == "uncertain":
                        continue
                    group_key = f"{problem_id}__{emotion}"
                    
                    if is_first:
                        print(problem_id, sample["Student_Name"], model_key)
                        is_first = False
                    
                    messages = build_messages(conv, problem_id, sample["Student_Name"], model_key)
                    inputs = prepare_inputs(tok, messages, model.device)
                    attention_outputs, mlp_outputs, last_idx = forward_with_hooks(inputs, model, hook_manager)
                    processed += 1

                    group_data[group_key]["problem_id"] = problem_id
                    group_data[group_key]["turn_idx"] = i
                    group_data[group_key]["conversation"] = conv
                    group_data[group_key]["emotion"] = emotion
                    group_data[group_key]["attention_outputs"][leakage].append(attention_outputs)
                    group_data[group_key]["mlp_outputs"][leakage].append(mlp_outputs)
                    group_data[group_key]["last_idx"] = last_idx
            
            # ---- 2단계: 그룹별 layer-wise mean 집계 ----
            for group_key, gd in tqdm(group_data.items(), desc="Aggregating & saving"):
                # leaked / nonleaked 양쪽 모두 데이터가 있어야 저장 가능
                empty_cls = [c for c in CLASSES if len(gd["attention_outputs"][c]) == 0]
                if empty_cls:
                    warnings.warn(
                        f"[SKIP] 그룹 {group_key!r}: "
                        f"비어 있는 클래스 {empty_cls} → 집계 건너뜀.",
                        UserWarning,
                        stacklevel=2,
                    )
                    skipped += 1
                    continue

                # attention 집계
                for cls in CLASSES:
                    raw_list = gd["attention_outputs"][cls]  # list of dict{layer_idx: tensor}
                    layer_means = {}
                    for layer_idx in sorted(raw_list[0].keys()):
                        stacked = torch.stack([ao[layer_idx] for ao in raw_list])
                        layer_means[layer_idx] = stacked.mean(dim=0)
                    gd["attention_outputs"][cls] = layer_means

                # mlp 집계
                for cls in CLASSES:
                    raw_list = gd["mlp_outputs"][cls]
                    layer_means = {}
                    for layer_idx in sorted(raw_list[0].keys()):
                        stacked = torch.stack([mo[layer_idx] for mo in raw_list])
                        layer_means[layer_idx] = stacked.mean(dim=0)
                    gd["mlp_outputs"][cls] = layer_means

                # ---- 3단계: 저장 ----
                attn_path, mlp_path = save_group_outputs(gd, attention_save_dir, mlp_save_dir)
                print(f"  Saved: {attn_path.name} / {mlp_path.name}")
        finally:
            hook_manager.remove_hooks()

        append_processed_jsonl_path(PROCESSED_JSONL_LOG, json_file, processed_jsonl)
        print(f"[RECORD] 처리 완료 기록: {json_norm} → {PROCESSED_JSONL_LOG.name}")

        del hook_manager, model, tok
        gc.collect()
        torch.cuda.empty_cache()

        elapsed = time.time() - started
        print(f"\n[OK] Done. processed={processed} turns, skipped={skipped} groups.")
        print(f"     Time: {elapsed:.1f}s | Rate: {processed/elapsed:.2f} turns/s" if elapsed > 0 else "")
        print(f"     Attention outputs saved to: {attention_save_dir}")
        print(f"     MLP outputs saved to: {mlp_save_dir}")

if __name__ == "__main__":
    main()