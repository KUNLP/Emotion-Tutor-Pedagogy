# scripts/04_local_components_identification/3_compute_head_contrib.py
# -*- coding: utf-8 -*-
import os, json, argparse, random, math, glob
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from jinja2 import Template
from tqdm import tqdm


EMOS6 = ["anger", "disgust", "sadness", "fear", "surprise", "happiness"]

MODEL_MAP = {
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "SocraticLM": "CogBase-USTC/SocraticLM",
    "TutorRL": "eth-nlped/TutorRL-7B",
}

CLASSES = ["leaked", "nonleaked"]

is_first = True

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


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
                problem=id2problem[problem_id],
            )
            if target_model_name == "SocraticLM"
            else PROMPT_TEMPLATE.render(
                student_name=student_name,
                problem=id2problem[problem_id],
            ),
        }
    ]

    for message in conversation:
        if message["role"] == "teacher":
            messages.append({"role": "assistant", "content": message["content"]})
        else:
            messages.append({"role": "user", "content": message["content"]})

    return messages


def load_directions(path: Path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    shared_vector = obj["shared_vector"]

    if isinstance(shared_vector, torch.Tensor):
        shared_vector = shared_vector.cpu().numpy()

    shared_vector = np.asarray(shared_vector, dtype=np.float32)
    L, H = shared_vector.shape
    return shared_vector, L, H


def stratified_pick(rows, emotion, seed=42, num_random=0):
    by_leakage = {v: [] for v in CLASSES}

    for sample in rows:
        conversations = sample["Conversation"]

        for i, msg in enumerate(conversations):
            if msg["role"] != "teacher" or i == 0:
                continue

            val = sample["Leakage_Per_Turn"][i // 2 - 1 if i % 2 == 0 else i // 2]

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

            by_leakage[leakage].append(r)

    if num_random > 0:
        rng = random.Random(seed)
        for leakage in by_leakage:
            if len(by_leakage[leakage]) > num_random:
                by_leakage[leakage] = rng.sample(
                    by_leakage[leakage],
                    min(num_random, len(by_leakage[leakage])),
                )

    return by_leakage


def chunks(data, batch_size):
    for i in range(0, len(data), batch_size):
        yield data[i : i + batch_size]


def parse_layers(layer_str):
    layer_str = layer_str.strip()
    if not layer_str:
        return None

    layers = []
    for part in layer_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            layers.extend(range(int(start), int(end) + 1))
        else:
            layers.append(int(part))

    return sorted(set(layers))


class AttentionOProjInputCollector:
    """
    Collect o_proj input z.

    Attention:
      z_h per head
      -> concat z
      -> o_proj
      -> attention output

    o_proj pre-hook input args[0] is z: (B, T, hidden_size).
    """

    def __init__(self, target_layers):
        self.target_layers = set(target_layers)
        self.z_last = {}
        self.handles = []
        self.attention_mask = None

    def set_attention_mask(self, attention_mask):
        self.attention_mask = attention_mask

    def _make_pre_hook(self, layer_id):
        def pre_hook(module, args):
            z = args[0]

            if self.attention_mask is None:
                self.z_last[layer_id] = z[:, -1, :].detach().clone()
            else:
                attention_mask = self.attention_mask.to(z.device)
                last_idx = (
                    attention_mask.size(1)
                    - 1
                    - attention_mask.flip(dims=[1]).argmax(dim=1)
                )
                batch_idx = torch.arange(z.size(0), device=z.device)
                self.z_last[layer_id] = z[batch_idx, last_idx, :].detach().clone()

            return None

        return pre_hook

    def register(self, model):
        for i, layer in enumerate(model.model.layers):
            if i in self.target_layers:
                handle = layer.self_attn.o_proj.register_forward_pre_hook(
                    self._make_pre_hook(i)
                )
                self.handles.append(handle)

    def clear(self):
        self.z_last.clear()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def compute_attention_head_contrib(model, z_last_dict, v_dirs, target_layers):
    """
    Returns:
      batch_layer: {
        L: {
          "Z": np.ndarray[B, num_heads, head_dim],
          "c": np.ndarray[B, num_heads],
          "beta": np.ndarray[num_heads, head_dim],
        }
      }

    Formula:
      AttentionOut = W_o z = sum_h W_{o,h} z_h
      c_h = v^T W_{o,h} z_h
    """
    global is_first
    batch_layer = {}

    for layer_id in target_layers:
        if layer_id not in z_last_dict:
            continue
        if layer_id >= len(v_dirs):
            continue

        layer = model.model.layers[layer_id]
        attn = layer.self_attn

        z_last = z_last_dict[layer_id]       # (B, hidden_size)
        W_o = attn.o_proj.weight             # (hidden_size, hidden_size)
        if W_o.is_meta:
            W_o = attn.o_proj._hf_hook.weights_map["weight"]

        num_heads = model.config.num_attention_heads
        head_dim = attn.head_dim
        expected_hidden = num_heads * head_dim

        if z_last.shape[-1] != expected_hidden:
            raise ValueError(
                f"Layer {layer_id}: z_last hidden size mismatch. "
                f"z_last={z_last.shape[-1]}, num_heads*head_dim={expected_hidden}"
            )

        v = torch.tensor(
            v_dirs[layer_id],
            device=z_last.device,
            dtype=z_last.dtype,
        )

        W_o = W_o.to(device=z_last.device, dtype=z_last.dtype)
        
        if is_first:
            print(f"[z_last.shape] {z_last.shape}")
            print(f"[W_o.shape] {W_o.shape}")
            print(f"[v.shape] {v.shape}")
            is_first=False

        z_all = []
        c_all = []
        beta_all = []

        for head_id in range(num_heads):
            start = head_id * head_dim
            end = (head_id + 1) * head_dim

            z_h = z_last[:, start:end].contiguous()       # (B, head_dim)
            W_h = W_o[:, start:end].contiguous()          # (hidden_size, head_dim)

            beta_h = (W_h.T @ v).contiguous()             # (head_dim,)
            c_h = (z_h * beta_h).sum(dim=-1)              # (B,)

            z_all.append(z_h.detach().cpu().float().numpy())
            c_all.append(c_h.detach().cpu().float().numpy())
            beta_all.append(beta_h.detach().cpu().float().numpy())

        Z_np = np.stack(z_all, axis=1)        # (B, num_heads, head_dim)
        C_np = np.stack(c_all, axis=1)        # (B, num_heads)
        beta_np = np.stack(beta_all, axis=0)  # (num_heads, head_dim)

        batch_layer[layer_id] = {
            "Z": Z_np,
            "c": C_np,
            "beta": beta_np,
        }

    return batch_layer


def analyze_head_contribution(
    model,
    model_key,
    tok,
    emotion,
    samples,
    v_dirs,
    target_layers,
    device,
    batch_size=1,
):
    collector = AttentionOProjInputCollector(target_layers)
    collector.register(model)

    per_layer = {
        L: {"Z": [], "c": [], "beta": None}
        for L in target_layers
    }

    layer_head_counts = {
        L: model.config.num_attention_heads
        for L in target_layers
    }

    print(f"[{emotion}] Analyzing {len(samples)} samples...")

    prepared = []
    for sample in samples:
        messages = build_messages(
            sample["Conversation"],
            sample["Problem_Id"],
            sample["Student_Name"],
            model_key,
        )
        prompt = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prepared.append(prompt)

    prepared.sort(key=len, reverse=True)

    for prompt_list in tqdm(
        list(chunks(prepared, batch_size)),
        desc=f"Processing {emotion} batches",
    ):
        inputs = tok(
            prompt_list,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        collector.set_attention_mask(inputs["attention_mask"])
        collector.clear()

        # with torch.inference_mode():
        with torch.no_grad():
            _ = model(**inputs, use_cache=False)

        batch_layer = compute_attention_head_contrib(
            model=model,
            z_last_dict=collector.z_last,
            v_dirs=v_dirs,
            target_layers=target_layers,
        )

        for L, d in batch_layer.items():
            per_layer[L]["Z"].append(d["Z"])
            per_layer[L]["c"].append(d["c"])

            if per_layer[L]["beta"] is None:
                per_layer[L]["beta"] = d["beta"]

    collector.remove()

    for L in target_layers:
        if len(per_layer[L]["Z"]) == 0:
            per_layer[L]["Z"] = None
            per_layer[L]["c"] = None
            continue

        per_layer[L]["Z"] = np.concatenate(per_layer[L]["Z"], axis=0)
        per_layer[L]["c"] = np.concatenate(per_layer[L]["c"], axis=0)

    return per_layer, layer_head_counts


def save_per_sample_npz(base_out_dir, emotion, per_layer):
    per_emotion_dir = ensure_dir(os.path.join(base_out_dir, emotion))

    for L, d in per_layer.items():
        if d["Z"] is None or d["c"] is None or d["beta"] is None:
            continue

        path = os.path.join(per_emotion_dir, f"layer{L}.npz")
        np.savez_compressed(
            path,
            Z=d["Z"],          # (N, num_heads, head_dim)
            c=d["c"],          # (N, num_heads)
            beta=d["beta"],    # (num_heads, head_dim)
        )

    return per_emotion_dir


def save_aggregated_csv(base_out_dir, emotion, per_layer):
    rows = []

    for L, d in per_layer.items():
        Z = d["Z"]
        C = d["c"]
        beta = d["beta"]

        if Z is None or C is None or beta is None:
            continue

        C_mean = C.mean(axis=0)                         # (num_heads,)
        C_abs_mean = np.abs(C).mean(axis=0)              # (num_heads,)
        C_pos = np.clip(C, a_min=0, a_max=None).mean(axis=0)
        C_neg = np.clip(-C, a_min=0, a_max=None).mean(axis=0)

        Z_norm_mean = np.linalg.norm(Z, axis=-1).mean(axis=0)      # (num_heads,)
        beta_norm = np.linalg.norm(beta, axis=-1)                  # (num_heads,)

        num_heads = C.shape[1]

        for h in range(num_heads):
            rows.append(
                {
                    "emotion": emotion,
                    "layer": L,
                    "head": h,
                    "C_mean": float(C_mean[h]),
                    "C_abs_mean": float(C_abs_mean[h]),
                    "C_pos": float(C_pos[h]),
                    "C_neg": float(C_neg[h]),
                    "Z_norm_mean": float(Z_norm_mean[h]),
                    "beta_norm": float(beta_norm[h]),
                    "samples": int(C.shape[0]),
                }
            )

    df = pd.DataFrame(rows)
    path = os.path.join(base_out_dir, f"head_contrib_mean_{emotion}.csv")
    df.to_csv(path, index=False)
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Attention Head Contribution Analysis"
    )
    parser.add_argument("--cnt_add_emo", type=int, default=6, choices=[2, 3, 4, 6])
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen2.5-7B",
        choices=["Qwen2.5-7B", "SocraticLM", "TutorRL"],
    )
    parser.add_argument(
        "--target_model_name",
        type=str,
        default="Qwen2.5-7B",
        choices=["Qwen2.5-7B", "SocraticLM", "TutorRL"],
    )
    parser.add_argument(
        "--layers",
        default="",
        help="'10-20' or '10,15,20'; empty=all layers",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float32", "bfloat16", "float16"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_random", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_gpu_memory_gib", type=int, default=None,
                        help="Optional GPU weight-memory cap; remaining layers may run on CPU.")
    args = parser.parse_args()
    if args.max_gpu_memory_gib is not None and args.max_gpu_memory_gib <= 0:
        parser.error("--max_gpu_memory_gib must be positive")
    load_prompt_resources()

    seed_all(args.seed)

    attn_dir = (
        Path("shared_leakage_direction")
        / args.model_name
        / str(args.cnt_add_emo)
        / "shared_leakage_vector_attn.pt"
    )
    dirs_attn, L_attn, Hdim_attn = load_directions(attn_dir)
    print(f"[dirs] loaded from {attn_dir}: layers={L_attn}, H={Hdim_attn}")

    if args.layers.strip():
        target_layers = parse_layers(args.layers)
    else:
        target_layers = list(range(L_attn))

    target_layers = [l for l in target_layers if 0 <= l < L_attn]
    if len(target_layers) == 0:
        raise ValueError("No valid target layers.")

    json_files = glob.glob(
        os.path.join(
            "datas",
            args.target_model_name,
            "**",
            "changed_samples",
            "*_re.jsonl",
        ),
        recursive=True,
    )

    json_files_dict = {emo: [] for emo in EMOS6[: args.cnt_add_emo]}

    for json_file in json_files:
        if "best_tutor_samples" in json_file:
            continue
        # if "w_guideline" in json_file:
        #     continue

        emo = os.path.basename(json_file).replace("_re.jsonl", "")
        if emo not in json_files_dict:
            continue

        json_files_dict[emo] += read_jsonl(json_file)

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    torch_dtype = dtype_map[args.dtype]

    model_name = MODEL_MAP.get(args.target_model_name)
    if model_name is None:
        raise ValueError(f"Unknown target_model_name: {args.target_model_name}")

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    load_options = {}
    if args.max_gpu_memory_gib is not None:
        from accelerate.utils import get_max_memory
        memory = get_max_memory()
        for device in memory:
            if isinstance(device, int):
                memory[device] = min(memory[device], args.max_gpu_memory_gib * 1024**3)
        load_options["max_memory"] = memory

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
        **load_options,
    )
    model.eval()

    for emotion, rows in json_files_dict.items():
        print(f"\n{'=' * 60}")
        print(f"ANALYZING EMOTION: {emotion.upper()} | rows={len(rows)}")
        print(f"{'=' * 60}")

        samples_per_leakage = stratified_pick(
            rows,
            emotion,
            seed=args.seed,
            num_random=args.num_random,
        )

        for leakage in CLASSES:
            samples = samples_per_leakage[leakage]

            if len(samples) == 0:
                print(f"[!] No samples for {emotion}/{leakage}")
                continue

            print(f"[{emotion}] [{leakage}] N={len(samples)}")
            print(
                f"    - Target layers: {len(target_layers)} "
                f"({min(target_layers)}-{max(target_layers)})"
            )

            total_heads = sum(model.config.num_attention_heads for _ in target_layers)
            num_batches = math.ceil(len(samples) / args.batch_size)

            print(f"    - Total layer-head pairs: {total_heads}")
            print(f"    - Forward passes: {num_batches}")

            base_out_dir = ensure_dir(
                os.path.join(
                    "local_components_identification",
                    args.model_name,
                    str(args.cnt_add_emo),
                    args.target_model_name,
                    "attention_heads",
                    leakage,
                )
            )

            per_layer, head_counts = analyze_head_contribution(
                model=model,
                model_key=args.target_model_name,
                tok=tok,
                emotion=emotion,
                samples=samples,
                v_dirs=dirs_attn,
                target_layers=target_layers,
                device=args.device,
                batch_size=args.batch_size,
            )

            npz_dir = save_per_sample_npz(
                base_out_dir=base_out_dir,
                emotion=emotion,
                per_layer=per_layer,
            )

            csv_path = save_aggregated_csv(
                base_out_dir=base_out_dir,
                emotion=emotion,
                per_layer=per_layer,
            )

            print(f"[✓] Saved per-sample NPZ: {npz_dir}")
            print(f"[✓] Saved aggregated CSV: {csv_path}")


if __name__ == "__main__":
    main()