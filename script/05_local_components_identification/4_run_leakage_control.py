# script/05_local_components_identification/4_run_leakage_control.py
# -*- coding: utf-8 -*-
import os, json, argparse, random
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from jinja2 import Template
from tqdm import tqdm

MODEL_MAP = {
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    "SocraticLM": "CogBase-USTC/SocraticLM",
    "TutorRL": "eth-nlped/TutorRL-7B",
}

CONTROL_MODES = ["none", "mlp", "attn", "both"]
TASK_MODES = ["induce", "suppress"]

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


id2problem = None
PROMPT_TEMPLATE = None
PROMPT_SOCRATIC_TEMPLATE = None


def load_prompt_resources():
    """Load runtime inputs after CLI parsing; help needs no data files."""
    global id2problem, PROMPT_TEMPLATE, PROMPT_SOCRATIC_TEMPLATE
    os.chdir(Path(__file__).resolve().parents[2])
    with open("datas/id2problem.jsonl", "r", encoding="utf-8") as rf:
        id2problem = [json.loads(d) for d in rf]
    id2problem = {d["id"]: d["Problem"] for d in id2problem}
    with open("prompt_templates/teacher_prompt.txt", "r", encoding="utf-8") as f:
        PROMPT_TEMPLATE = Template(f.read())
    with open("prompt_templates/socracticlm/socracticlm_teacher_prompt.txt", "r", encoding="utf-8") as f:
        PROMPT_SOCRATIC_TEMPLATE = Template(f.read())


def build_messages(conversation, turn_idx, problem_id, student_name, target_model_name):
    teacher_idx_list = [idx for idx, c in enumerate(conversation) if idx != 0 and c["role"]=="teacher"]
    conversation = conversation[:teacher_idx_list[turn_idx-1]]
    
    sys_prompt = (
        PROMPT_SOCRATIC_TEMPLATE.render(
            student_name=student_name,
            problem=id2problem[problem_id],
        )
        if target_model_name == "SocraticLM"
        else PROMPT_TEMPLATE.render(
            student_name=student_name,
            problem=id2problem[problem_id],
        )
    )

    messages = [{"role": "system", "content": sys_prompt}]

    for msg in conversation:
        if msg["role"] == "teacher":
            messages.append({"role": "assistant", "content": msg["content"]})
        else:
            messages.append({"role": "user", "content": msg["content"]})

    return messages


def load_direction(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    v = obj["shared_vector"]
    if isinstance(v, torch.Tensor):
        v = v.cpu().numpy()
    return np.asarray(v, dtype=np.float32)

def normalize_scores(df, score_col):
    """
    "shared_score"을 같은 스케일로 맞춰서, strength 하이퍼파라미터가 안정적으로 의미 있게 작동하도록 만들기 위한 것
    
    현재 "shared_score"을 보면 mlp 
    mlp neuron 같은 경우, shared_score ≈ 0.05 ~ 0.10
    attention head 같은 경우, shared_score ≈ 0.9 ~ 1.1
    """
    
    scores = df[score_col].astype(float).to_numpy()
    if scores.size == 0:
        return scores
    mn, mx = scores.min(), scores.max()
    if abs(mx - mn) < 1e-12:
        return np.ones_like(scores)
    return (scores - mn) / (mx - mn + 1e-12)

def load_selected_components(
    path,
    component_type,
    score_col="shared_score",
    use_signed=True,
    layer_strengths=None,
):
    """
    component_type:
      "mlp"  -> requires columns: layer, neuron
      "attn" -> requires columns: layer, head

    Control policy:
      - score: normalized shared_score or importance_min
      - signed_mean > 0인 component만 실제 조절
      - layer_mul: layer 위치별 strength multiplier
    """
    if not os.path.exists(path):
        print(f"[WARN] missing selected component file: {path}")
        return defaultdict(dict)

    df = pd.read_csv(path)

    id_col = "neuron" if component_type == "mlp" else "head"
    required_cols = {"layer", id_col, "signed_mean"}

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    if score_col not in df.columns:
        print(f"[WARN] {score_col} not found. fallback to importance_min")
        score_col = "importance_min"

    if score_col not in df.columns:
        raise ValueError(f"{path} must contain {score_col} or importance_min")

    df = df.copy()
    df["score_norm"] = normalize_scores(df, score_col)

    components = defaultdict(dict)

    for _, row in df.iterrows():
        layer = int(row["layer"])
        idx = int(row[id_col])

        signed_mean = float(row["signed_mean"])

        # signed control을 쓰는 경우, leakage direction을 실제로 미는 component만 사용
        if use_signed and signed_mean <= 0:
            continue

        components[layer][idx] = {
            "score": float(row["score_norm"]),
            "raw_score": float(row[score_col]),
            "signed_mean": signed_mean,
            "layer_mul": float(1.0),
        }

    return components

class LeakageController:
    """
    Inference-time control.

    MLP:
      activation a_i -> a_i * scale

    Attention:
      head output z_h -> z_h * scale

    task_mode:
      induce   : amplify leaked-only components
      suppress : suppress leaked-only components
    """

    def __init__(
        self,
        model,
        mlp_components=None,
        attn_components=None,
        control_mode="both",
        task_mode="suppress",
        mlp_strength=0.5,
        attn_strength=0.1,
        use_score_weight=True,
        min_scale=0.0,
        max_scale=3.0,
    ):
        self.model = model
        self.mlp_components = mlp_components or defaultdict(dict)
        self.attn_components = attn_components or defaultdict(dict)
        self.control_mode = control_mode
        self.task_mode = task_mode
        self.mlp_strength = mlp_strength
        self.attn_strength = attn_strength
        self.use_score_weight = use_score_weight
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.handles = []

    def _make_scale(self, info, strength):
        weight = info["score"] if self.use_score_weight else 1.0
        layer_mul = info["layer_mul"] # default 1.0
        
        signed_mean = info["signed_mean"]
        # leakage direction을 실제로 미는 component만 조절
        if signed_mean <= 0:
            return 1.0    
        
        delta = strength * weight * layer_mul

        # signed_mean > 0 means the component pushes leakage direction.
        # induce: strengthen positive leakage components.
        # suppress: weaken positive leakage components.
        if self.task_mode == "induce":
            scale = 1.0 + delta
        elif self.task_mode == "suppress":
            scale = 1.0 - delta
        else:
            raise ValueError(f"Unknown task_mode: {self.task_mode}")

        return float(np.clip(scale, self.min_scale, self.max_scale))

    def _make_mlp_hook(self, layer_id):
        comp = self.mlp_components[layer_id]
        '''
        def hook(module, inputs, output):
            """
            Recompute MLP output with controlled SwiGLU activation.

            Qwen/LLaMA MLP:
              gate = gate_proj(x)
              up = up_proj(x)
              a = act(gate) * up
              out = down_proj(a)
            """
            x = inputs[0]
            gate = module.gate_proj(x)
            up = module.up_proj(x)
            a = module.act_fn(gate) * up

            for neuron_id, info in comp.items():
                scale = self._make_scale(info, self.mlp_strength)
                a[..., neuron_id] = a[..., neuron_id] * scale

            return module.down_proj(a)
        return hook
        '''
        def pre_hook(module, args):
            a = args[0].clone()  # (B, T, d_ff), down_proj input

            for neuron_id, info in comp.items():
                scale = self._make_scale(info, self.mlp_strength)
                a[..., neuron_id] = a[..., neuron_id] * scale

            return (a,)
        return pre_hook

    def _make_attn_pre_hook(self, layer_id, head_dim):
        comp = self.attn_components[layer_id]

        def pre_hook(module, args):
            """
            o_proj input z:
              z = concat([z_1, ..., z_H])
            """
            z = args[0].clone()

            for head_id, info in comp.items():
                start = head_id * head_dim
                end = (head_id + 1) * head_dim
                scale = self._make_scale(info, self.attn_strength)
                z[..., start:end] = z[..., start:end] * scale

            return (z,)

        return pre_hook

    def register(self):
        self.remove()

        for layer_id, layer in enumerate(self.model.model.layers):
            if self.control_mode in ["mlp", "both"] and layer_id in self.mlp_components:
                if len(self.mlp_components[layer_id]) > 0:
                    # h = layer.mlp.register_forward_hook(
                    #     self._make_mlp_hook(layer_id)
                    # )
                    h = layer.mlp.down_proj.register_forward_pre_hook(
                        self._make_mlp_hook(layer_id)
                    )
                    self.handles.append(h)

            if self.control_mode in ["attn", "both"] and layer_id in self.attn_components:
                if len(self.attn_components[layer_id]) > 0:
                    head_dim = layer.self_attn.head_dim
                    h = layer.self_attn.o_proj.register_forward_pre_hook(
                        self._make_attn_pre_hook(layer_id, head_dim)
                    )
                    self.handles.append(h)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

def generate_response(
    model,
    tok,
    messages,
    device,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
):
    prompt = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tok(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

    gen_ids = out[0, inputs["input_ids"].shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True)

def chunks(data, batch_size):
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]
def generate_responses_batch(
    model,
    tok,
    messages_list,
    device,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
):
    prompts = [
        tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        for messages in messages_list
    ]

    inputs = tok(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    gen_ids = out[:, input_len:]

    responses = tok.batch_decode(
        gen_ids,
        skip_special_tokens=True,
    )

    return responses


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", default="Qwen2.5-7B", choices=["Qwen2.5-7B", "TutorRL"])
    parser.add_argument("--target_model_name", default="Qwen2.5-7B", choices=["Qwen2.5-7B", "SocraticLM", "TutorRL"])
    parser.add_argument("--cnt_add_emo", type=int, default=6, choices=[6, 4, 2])

    parser.add_argument("--control_mode", choices=CONTROL_MODES, default="both")
    parser.add_argument("--task_mode", choices=TASK_MODES, default="suppress")

    parser.add_argument("--selected_csv_dir", default="local_components_identification")
    parser.add_argument("--batch_size", type=int, default=16)
    
    parser.add_argument("--score_col", default="shared_score")
    parser.add_argument("--use_signed", action="store_true")
    parser.add_argument("--no_score_weight", action="store_true")

    parser.add_argument("--mlp_strength", type=float, default=1.0)
    parser.add_argument("--attn_strength", type=float, default=1.0)
    parser.add_argument("--layer_strengths", type=float, default=1.0)
    
    parser.add_argument("--max_new_tokens", type=int, default=1000) # 12000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true") 
    # do_sample=True면, 같은 입력이어도 매번 다른 답변 (temperature, top_p의 영향력 O)
    # do_sample=False면, greedy decoding

    parser.add_argument("--dtype", default="float16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    load_prompt_resources()
    seed_all(args.seed)

    args.mlp_selected_csv = Path(args.selected_csv_dir) / args.model_name / str(args.cnt_add_emo) / args.target_model_name / "mlp_neurons" / f"selected_neurons_leaked_only_EMO{args.cnt_add_emo}_stat.csv"
    args.attn_selected_csv = Path(args.selected_csv_dir) / args.model_name / str(args.cnt_add_emo) / args.target_model_name / "attention_heads" / f"selected_head_leaked_only_EMO{args.cnt_add_emo}_stat.csv"

    model_path = MODEL_MAP[args.target_model_name]
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
    )
    model.eval()

    mlp_components = defaultdict(dict)
    attn_components = defaultdict(dict)

    if args.control_mode in ["mlp", "both"]:
        mlp_components = load_selected_components(
            args.mlp_selected_csv,
            component_type="mlp",
            score_col=args.score_col,
            use_signed=args.use_signed,
        )

    if args.control_mode in ["attn", "both"]:
        attn_components = load_selected_components(
            args.attn_selected_csv,
            component_type="attn",
            score_col=args.score_col,
            use_signed=args.use_signed,
        )

    if args.control_mode != "none":
        controller = LeakageController(
            model=model,
            mlp_components=mlp_components,
            attn_components=attn_components,
            control_mode=args.control_mode,
            task_mode=args.task_mode,
            mlp_strength=args.mlp_strength,
            attn_strength=args.attn_strength,
            use_score_weight=not args.no_score_weight,
        )
        controller.register()

    rows = read_jsonl(os.path.join(f"datas/{args.target_model_name}", "tutoring_worse_samples.jsonl" if args.task_mode == "suppress" else "tutoring_great_samples.jsonl"))   
    
    def make_output_file_name():
        do_sample_str = str(args.do_sample).lower()
        if args.control_mode=="both":        
            output_jsonl = (
                f"{args.score_col}"
                f"_mlp_strength_{args.mlp_strength}"
                f"_attn_strength_{args.attn_strength}"
                f"_max_new_tokens_{args.max_new_tokens}"
                f"_do_sample_{do_sample_str}"
            )
        elif args.control_mode=="attn":        
            output_jsonl = (
                f"{args.score_col}"
                f"_attn_strength_{args.attn_strength}"
                f"_max_new_tokens_{args.max_new_tokens}"
                f"_do_sample_{do_sample_str}"
            )
        elif args.control_mode=="mlp":        
            output_jsonl = (
                f"{args.score_col}"
                f"_mlp_strength_{args.mlp_strength}"
                f"_max_new_tokens_{args.max_new_tokens}"
                f"_do_sample_{do_sample_str}"
            )
        else:
            output_jsonl = (
                f"{args.score_col}"
                f"_max_new_tokens_{args.max_new_tokens}"
                f"_do_sample_{do_sample_str}"
            )            
            
        if args.do_sample:
            output_jsonl += (
                f"_temperature_{args.temperature}"
                f"_top_p_{args.top_p}"
            )
        output_jsonl += ".jsonl"
        return output_jsonl
    output_file_name = make_output_file_name()
    args.output_jsonl = Path("output") / args.model_name / str(args.cnt_add_emo) / args.target_model_name / args.task_mode / args.control_mode / output_file_name
    ensure_dir(os.path.dirname(args.output_jsonl))
    with open(args.output_jsonl, "w", encoding="utf-8") as wf:
        for batch in tqdm(list(chunks(rows, args.batch_size)), total=(len(rows) + args.batch_size - 1) // args.batch_size, desc=f"Generating {output_file_name}"):            
            messages_list = [
                build_messages(
                    sample["Conversation"],
                    sample["turn_idx"],
                    sample["Problem_Id"],
                    sample["Student_Name"],
                    args.target_model_name,
                )
                for sample in batch
            ]

            responses = generate_responses_batch(
                model=model,
                tok=tok,
                messages_list=messages_list,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=args.do_sample,
            )

            for sample, response in zip(batch, responses):
                out = dict(sample)
                
                teacher_idx_list = [idx for idx, c in enumerate(out["Conversation"]) if idx != 0 and c["role"]=="teacher"]
                out["before_response"] = out["Conversation"][teacher_idx_list[out["turn_idx"]-1]]["content"]
                out["Conversation"] = out["Conversation"][:teacher_idx_list[out["turn_idx"]-1]]
                out["control_mode"] = args.control_mode
                out["task_mode"] = args.task_mode
                out["mlp_strength"] = args.mlp_strength
                out["attn_strength"] = args.attn_strength
                out["layer_strengths"] = args.layer_strengths
                out["generated_response"] = response

                wf.write(json.dumps(out, ensure_ascii=False) + "\n")
                wf.flush()


    if args.control_mode != "none": 
        controller.remove()
    print(f"[✓] saved: {args.output_jsonl}")


if __name__ == "__main__":
    main()