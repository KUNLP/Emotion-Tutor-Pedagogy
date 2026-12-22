# -*- coding: utf-8 -*-
"""
Neuron Contribution Calculation Script

Calculate per-neuron contribution to pushing hidden states along emotion directions

Method:
  beta = W_down @ v_emo[L]      (shape: d_ff)
  c^{(n)} = H^{(n)} * beta      (shape: d_ff), H 
  
Output:
  1) Per-sample matrices
       - c: (N, d_ff)
       - H: (N, d_ff)
       - beta: (d_ff,)
  2) Aggregated statistics
"""
import os, json, argparse, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from jinja2 import Template
import glob
from tqdm import tqdm
import argparse
import random
import types
from typing import List, Dict, Any, Tuple, Set

EMOS6 = ["anger","disgust","sadness","fear","surprise","happiness"]

MODEL_MAP = {
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "SocraticLM": "CogBase-USTC/SocraticLM",
    "TutorRL":    "eth-nlped/TutorRL-7B",
}
ADJUST_MAP = {
    "leaked" : +1.0, 
    "nonleaked": -1.0, 
}

CLASSES = ["leaked", "nonleaked"]

is_first = True

# ---------------- Utils ----------------
def seed_all(seed:int):
    """设置所有随机种子 Set all random seeds"""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def read_jsonl(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def ensure_dir(p):
    """Ensure directory exists"""
    os.makedirs(p, exist_ok=True); return p

id2problem = None
PROMPT_TEMPLATE = None
PROMPT_SocraticLM_TEMPLATE = None


def load_prompt_resources():
    """Load runtime inputs after CLI parsing; help needs no data files."""
    global id2problem, PROMPT_TEMPLATE, PROMPT_SocraticLM_TEMPLATE
    os.chdir(Path(__file__).resolve().parents[2])
    with open("datas/id2problem.jsonl", "r", encoding="utf-8") as rf:
        id2problem = [json.loads(d) for d in rf]
    id2problem = {d["id"]: d["Problem"] for d in id2problem}

    with open("prompt_templates/teacher_prompt.txt", "r", encoding="utf-8") as f:
        PROMPT_TEMPLATE = Template(f.read())
        
    with open("prompt_templates/socracticlm/socracticlm_teacher_prompt.txt", "r", encoding="utf-8") as f:
        PROMPT_SocraticLM_TEMPLATE = Template(f.read())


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

def load_directions(path: Path):
    """
    Load emotion direction vectors
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    shared_vector = obj["shared_vector"]
    L = obj["shared_vector"].shape[0]; H = obj["shared_vector"].shape[1]
    if not isinstance(shared_vector, np.ndarray):
        shared_vector = np.array(shared_vector, dtype=np.float32)
    else:
        shared_vector = shared_vector.astype(np.float32)
    return shared_vector, L, H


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


def stratified_pick(rows, emotion):
    """
    Stratified sampling by is_leakage
    """
    by_leakage = {v: [] for v in CLASSES}

    for sample in rows:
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
            r = sample.copy()
            r["Conversation"] = conv
            r["Emotion"] = emotion
            
            if leakage in by_leakage: by_leakage[leakage].append(r)
    return by_leakage

# ---------------- Hook Classes ----------------
class MlpTap:
    """
    MLP Layer Activation Extractor
    
    Capture the existing down_proj input with a forward pre-hook:
      H = SiLU(gate) * up -> last-token (B, d_ff)
      down_proj beta = down_proj.T @ v
      Record down_proj for beta calculation in main loop
    """
    def __init__(self, layer_id, v_dir_vec_np):
        self.layer_id = layer_id
        self.v_np = v_dir_vec_np  # numpy [H] - (+/-) leakage direction vector
        self.H_last = None        # (B, d_ff) - last token activation
        self.down_proj = None     # down projection layer
        self.handle = None        # hook handle

    def down_proj_pre_hook(self, module, inputs):
        # Reuse the gated activation already computed by the model. Cloning only
        # the last token avoids retaining the full sequence activation storage.
        self.H_last = inputs[0][:, -1, :].detach().clone()
        self.down_proj = module

    def register(self, model):
        """hook Register hook"""
        layer = model.model.layers[self.layer_id]
        self.handle = layer.mlp.down_proj.register_forward_pre_hook(self.down_proj_pre_hook)

    def remove(self):
        """hook Remove hook"""
        if self.handle is not None: self.handle.remove()

# ---------------- Core Computation ----------------
def compute_contrib_per_sample(model, model_key, tok, emotion, samples, layers, v_dirs):
    """
    Compute neuron contributions per sample
    
    Returns:
      per_layer: {L -> dict(H: np.ndarray[N,d_ff], c: np.ndarray[N,d_ff], beta: np.ndarray[d_ff])}
      meta_rows: per-layer Aligned with per-layer sample order
    """
    # sample: samples_per_leakage[is_leakage]= [sample1, ...]
    
    device = model.device
    if device.type == "meta":
        # Accelerate moves CPU inputs to each module's execution device.
        device = torch.device("cpu")
    taps = {L: MlpTap(L, v_dirs[L].astype(np.float32)) for L in layers}
    for t in taps.values(): t.register(model)

    per_layer = {L: {"H": [], "c": [], "beta": None} for L in layers}

    model.eval()
    with torch.no_grad():
        for sample in tqdm(samples, desc=f"[{emotion}] contributions", unit="sample"):
            messages = build_messages(sample["Conversation"], sample["Problem_Id"], sample["Student_Name"], model_key)
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors="pt").to(device)

            # No generation, forward only; disable cache for simpler hooks
            _ = model(**inputs, use_cache=False)

            for L in layers:
                tap = taps[L]
                H_last = tap.H_last
                dp = tap.down_proj
                if (H_last is None) or (dp is None):
                    continue

                # Calculate beta = W_down @ v
                # Note down_proj: [d_ff -> H]
                # W_down shape is (d_model, d_ff) (linear layer weight is usually out_features x in_features)
                # In HF Linear.forward: y = x @ W^T + b
                # For down_proj(a): a:[B,d_ff], dp.weight:[d_model,d_ff] (out,in)
                # We need beta = W_down @ v (multiply along in_features dimension)
                # beta:[d_ff] = dp.weight.T @ v  where v:[d_model]
                W_down = dp.weight
                if W_down.is_meta:
                    W_down = dp._hf_hook.weights_map["weight"]
                W_down = W_down.detach()    # [d_model, d_ff]
                v = torch.tensor(tap.v_np, device=W_down.device, dtype=W_down.dtype)  # [H=d_model]
                beta_vec = (W_down.T @ v).contiguous()  # [d_ff]

                if per_layer[L]["beta"] is None:
                    per_layer[L]["beta"] = beta_vec.detach().to("cpu").float().numpy()

                # Current sample's H and c
                H_np = H_last[0].detach().to("cpu").float().numpy()   # (d_ff,)
                beta_np = per_layer[L]["beta"]                        # (d_ff,)
                c_np = H_np * beta_np                                 # (d_ff,)

                per_layer[L]["H"].append(H_np)
                per_layer[L]["c"].append(c_np)

    for t in taps.values(): t.remove()

    # Stack into matrices
    for L in layers:
        if len(per_layer[L]["H"])==0:
            continue
        per_layer[L]["H"] = np.stack(per_layer[L]["H"], axis=0)   # (N, d_ff)
        per_layer[L]["c"] = np.stack(per_layer[L]["c"], axis=0)   # (N, d_ff)

    return per_layer

def save_per_sample_npz(base_out_dir, emotion, per_layer):
    """
    Save per-sample contribution matrices
    """
    per_emotion_dir = ensure_dir(os.path.join(base_out_dir, emotion))
    # Save matrices for each layer
    for L, d in per_layer.items():
        if isinstance(d.get("H"), list) and len(d["H"])==0:
            continue
        if "H" not in d or "c" not in d or d["H"] is None or d["c"] is None:
            continue
        path = os.path.join(per_emotion_dir, f"layer{L}.npz")
        np.savez_compressed(path, H=d["H"], c=d["c"], beta=d["beta"])
    return per_emotion_dir

def save_aggregated_csv(base_out_dir, emotion, per_layer):
    """
    Save aggregated statistics CSV
    """
    rows = []
    for L, d in per_layer.items():
        H = d.get("H", None)
        C = d.get("c", None)
        beta = d.get("beta", None)
        if H is None or C is None or beta is None:
            continue
        # Aggregation: contribution mean and sign decomposition
        C_mean   = C.mean(axis=0)                        # (d_ff,)
        C_pos    = np.clip(C, a_min=0, a_max=None).mean(axis=0)
        C_neg    = np.clip(-C, a_min=0, a_max=None).mean(axis=0)
        H_mean   = H.mean(axis=0)                        # (d_ff,)
        dff = C_mean.shape[0]
        for j in range(dff):
            rows.append(dict(
                emotion=emotion,
                layer=L, neuron=j,
                C_mean=float(C_mean[j]),
                C_pos=float(C_pos[j]),
                C_neg=float(C_neg[j]),
                beta=float(beta[j]),
                H_mean=float(H_mean[j]),
            ))
    df = pd.DataFrame(rows)
    p = os.path.join(base_out_dir, f"contrib_mean_{emotion}.csv")
    df.to_csv(p, index=False)
    return p

# ---------------- Main ----------------
def main(args):
    load_prompt_resources()
    # Load emotion direction vectors
    input_path = os.path.join("shared_leakage_direction")
    mlp_dir = Path(input_path) / args.model_name / str(args.cnt_add_emo) / "shared_leakage_vector_mlp.pt"

    dirs_mlp, L_mlp, Hdim_mlp = load_directions(mlp_dir)
    print(f"[dirs] loaded from {mlp_dir}: layers={L_mlp}, H={Hdim_mlp}")
    
    # Target layers: default all layers
    if args.layers.strip():
        target_layers = [int(x) for x in args.layers.split(",") if x.strip()!=""]
    else:
        target_layers = list(range(L_mlp))
    print(f"[+] Target layers: {target_layers}")

    input_path = os.path.join("datas")
    json_files = glob.glob(os.path.join(input_path, args.target_model_name, "**", "changed_samples", "*_re.jsonl"), recursive=True)
    # json_files += glob.glob(os.path.join(input_path, args.target_model_name, "**", "best_tutor_samples.jsonl"), recursive=True)
    
    
    # 이미 끝낸 jsonl 목록 (스크립트와 같은 디렉터리). 성공 종료 시 한 줄 append.
    PROCESSED_JSONL_LOG = Path("local_components_identification") / args.model_name / str(args.cnt_add_emo) / args.target_model_name / "mlp_neurons" / "1_compute_neuron_contrib.txt"
    processed_jsonl = load_processed_jsonl_paths(PROCESSED_JSONL_LOG)

    json_files_dict = {emo: [] for emo in EMOS6[:args.cnt_add_emo]}
    for json_file in json_files:
        if "best_tutor_samples" in json_file:
            continue
        json_norm = os.path.normpath(json_file)
        if json_norm in processed_jsonl:
            print(f"[SKIP processed] {json_file} (see {PROCESSED_JSONL_LOG.name})")
            continue
        emo = json_file.split("/")[-1].replace("_re.jsonl", "")
        if emo not in json_files_dict.keys():
            continue
        rows = read_jsonl(json_file)
        json_files_dict[emo] += rows
    
    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16
    }
    torch_dtype = dtype_map[args.dtype]
    load_options = {}
    if args.max_gpu_memory_gib is not None:
        from accelerate.utils import get_max_memory
        memory = get_max_memory()
        for device in memory:
            if isinstance(device, int):
                memory[device] = min(memory[device], args.max_gpu_memory_gib * 1024**3)
        load_options["max_memory"] = memory

    # Reuse one model across emotions, including when layers are CPU-offloaded.
    model_name = MODEL_MAP.get(args.target_model_name, None)
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch_dtype, device_map="auto", **load_options
    )
    model.eval()

    for emo, rows in json_files_dict.items():
        print(args.model_name, args.target_model_name, emo, len(rows))

        # samples_per_leakage{is_leakage: [sample1, ...] for is_leakage in CLASSES}
        samples_per_leakage = stratified_pick(rows, emo)
        for is_leakage in CLASSES:
            if len(samples_per_leakage[is_leakage])==0:
                print(f"[!] No samples for [emotion: {emo}] {is_leakage}"); continue
            print(f"[emotion: {emo}] [{is_leakage}] N={len(samples_per_leakage[is_leakage])} samples")

            per_layer = compute_contrib_per_sample(
                model, args.target_model_name, tok, emo, samples_per_leakage[is_leakage], target_layers, dirs_mlp * ADJUST_MAP[is_leakage]
            )
            # Determine output directory
            output_dir = ensure_dir(os.path.join("local_components_identification", args.model_name, str(args.cnt_add_emo), args.target_model_name, "mlp_neurons", is_leakage))
            per_emotion_dir = save_per_sample_npz(output_dir, emo, per_layer)
            csv_path = save_aggregated_csv(output_dir, emo, per_layer)
            print(f"[{emo}] saved per-sample to: {per_emotion_dir}")
            print(f"[{emo}] saved aggregated csv: {csv_path}")

            print(f"\n[✓] Done! Check {output_dir}")
            print(f"    - {per_emotion_dir}")
            print(f"    - {csv_path}")

if __name__ == "__main__":
    cli_parser = argparse.ArgumentParser(description="Compute neuron contributions")
    
    cli_parser.add_argument("--cnt_add_emo", type=int, default=6, choices=[2, 3, 4, 6])
    cli_parser.add_argument("--model_name", type=str, default="Qwen2.5-7B", choices=["Qwen2.5-7B", "TutorRL"])
    cli_parser.add_argument("--target_model_name", type=str, default="Qwen2.5-7B", choices=["Qwen2.5-7B", "SocraticLM", "TutorRL"])

    cli_parser.add_argument("--layers", default="", 
                   help="Layer numbers (comma-separated; empty=all layers)")

    cli_parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    cli_parser.add_argument("--dtype", type=str, default="float16", choices=["float32","bfloat16","float16"], help="Data type")
    cli_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    cli_parser.add_argument("--max_gpu_memory_gib", type=int, default=None,
                            help="Optional GPU weight-memory cap; remaining layers may run on CPU.")
    
    args = cli_parser.parse_args()
    if args.max_gpu_memory_gib is not None and args.max_gpu_memory_gib <= 0:
        cli_parser.error("--max_gpu_memory_gib must be positive")

    seed_all(args.seed)
    
    main(args)