# script/05_local_components_identification/5_save_model_using_leakage_control.py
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
    "Qwen3-8B": "Qwen/Qwen3-8B",
}


CONTROL_MODES = ["none", "mlp", "attn", "both"]
TASK_MODES = ["induce", "suppress"]

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def normalize_tokenizer_special_tokens(save_dir):
    """Keep list-valued special tokens readable by Transformers 4 and 5."""
    path = Path(save_dir) / "tokenizer_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    extra = config.get("extra_special_tokens")
    if not isinstance(extra, list):
        return
    additional = list(config.get("additional_special_tokens") or [])
    for token in extra:
        if token not in additional:
            additional.append(token)
    config["additional_special_tokens"] = additional
    del config["extra_special_tokens"]
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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
    is_random=False,
    random_seed=None,
):
    """
    Load selected MLP neurons or attention heads.

    Args:
        path:
            CSV file containing selected components.

        component_type:
            "mlp"  -> requires columns: layer, neuron
            "attn" -> requires columns: layer, head

        score_col:
            Column used as the component importance score.

        use_signed:
            If True, only components with signed_mean > 0 are used.

        layer_strengths:
            Optional dictionary/list specifying a multiplier for each layer.

        is_random:
            If False:
                Use (layer, neuron/head) from the CSV.

            If True:
                Keep the same number of selected components, but randomly
                sample components from the entire Qwen2.5-7B-Instruct model.

                MLP:
                    28 layers × 18,944 neurons = 530,432 components

                Attention:
                    28 layers × 28 query heads = 784 components

        random_seed:
            Optional seed for reproducible random sampling.

    Returns:
        components[layer][idx] = {
            "score": ...,
            "raw_score": ...,
            "signed_mean": ...,
            "layer_mul": ...,
        }
    """

    # --------------------------------------------------
    # 1. Check file
    # --------------------------------------------------
    if not os.path.exists(path):
        print(f"[WARN] missing selected component file: {path}")
        return defaultdict(dict)

    df = pd.read_csv(path)

    # --------------------------------------------------
    # 2. Component configuration
    #    Qwen2.5-7B-Instruct
    # --------------------------------------------------
    if component_type == "mlp":
        id_col = "neuron"
        num_layers = 28
        components_per_layer = 18944

    elif component_type == "attn":
        id_col = "head"
        num_layers = 28
        components_per_layer = 28

    else:
        raise ValueError(
            f"Unknown component_type: {component_type}. "
            "Expected 'mlp' or 'attn'."
        )

    total_components = num_layers * components_per_layer

    # --------------------------------------------------
    # 3. Validate columns
    # --------------------------------------------------
    required_cols = {"layer", id_col, "signed_mean"}

    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(
            f"{path} missing columns: {missing}"
        )

    # --------------------------------------------------
    # 4. Determine score column
    # --------------------------------------------------
    if score_col not in df.columns:
        print(
            f"[WARN] {score_col} not found. "
            "fallback to importance_min"
        )
        score_col = "importance_min"

    if score_col not in df.columns:
        raise ValueError(
            f"{path} must contain {score_col} or importance_min"
        )

    # --------------------------------------------------
    # 5. Normalize scores
    # --------------------------------------------------
    df = df.copy()

    df["score_norm"] = normalize_scores(
        df,
        score_col,
    )

    # --------------------------------------------------
    # 6. Signed filtering
    #
    # IMPORTANT:
    # Filter BEFORE random sampling so that the number
    # of random components equals the number of actual
    # intervention components.
    # --------------------------------------------------
    if use_signed:
        df = df[df["signed_mean"] > 0].copy()

    df = df.reset_index(drop=True)

    num_selected = len(df)

    # --------------------------------------------------
    # 7. Random component sampling
    # --------------------------------------------------
    random_global_ids = None

    if is_random:

        if num_selected > total_components:
            raise ValueError(
                f"Cannot sample {num_selected} unique components "
                f"from {total_components} total {component_type} components."
            )

        # Local RNG so that global random state is untouched.
        rng = random.Random(random_seed)

        random_global_ids = rng.sample(
            range(total_components),
            num_selected,
        )

        print(
            f"[INFO] Random {component_type} selection: "
            f"{num_selected} / {total_components} components"
        )

        if random_seed is not None:
            print(
                f"[INFO] Random seed: {random_seed}"
            )

    # --------------------------------------------------
    # 8. Build component dictionary
    # --------------------------------------------------
    components = defaultdict(dict)

    for row_idx, row in df.iterrows():

        # ----------------------------------------------
        # Random selection
        # ----------------------------------------------
        if is_random:

            global_idx = random_global_ids[row_idx]

            layer = (
                global_idx // components_per_layer
            )

            idx = (
                global_idx % components_per_layer
            )

        # ----------------------------------------------
        # Original selection
        # ----------------------------------------------
        else:

            layer = int(row["layer"])
            idx = int(row[id_col])

        # ----------------------------------------------
        # Metadata
        # ----------------------------------------------
        signed_mean = float(row["signed_mean"])

        # layer-specific multiplier
        if layer_strengths is None:
            layer_mul = 1.0

        elif isinstance(layer_strengths, dict):
            layer_mul = float(
                layer_strengths.get(layer, 1.0)
            )

        else:
            layer_mul = float(
                layer_strengths[layer]
            )

        components[layer][idx] = {
            "score": float(row["score_norm"]),
            "raw_score": float(row[score_col]),
            "signed_mean": signed_mean,
            "layer_mul": layer_mul,
        }

    # --------------------------------------------------
    # 9. Summary
    # --------------------------------------------------
    print(
        f"[INFO] Loaded {num_selected} "
        f"{component_type} components "
        f"(random={is_random})"
    )

    return components


def make_scale(
    info,
    strength,
    task_mode="suppress",
    use_score_weight=True,
    min_scale=0.0,
    max_scale=3.0,
):
    weight = info["score"] if use_score_weight else 1.0
    layer_mul = info.get("layer_mul", 1.0)
    signed_mean = info["signed_mean"]

    if signed_mean <= 0:
        return 1.0

    delta = strength * weight * layer_mul

    if task_mode == "induce":
        scale = 1.0 + delta
    elif task_mode == "suppress":
        scale = 1.0 - delta
    else:
        raise ValueError(f"Unknown task_mode: {task_mode}")

    return float(np.clip(scale, min_scale, max_scale))

def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model.layers
    raise RuntimeError(f"Unsupported model structure: {type(model)}")

@torch.no_grad()
def apply_control_to_weights(
    model,
    mlp_components=None,
    attn_components=None,
    control_mode="both",
    task_mode="suppress",
    mlp_strength=1.0,
    attn_strength=1.0,
    use_score_weight=True,
    min_scale=0.0,
    max_scale=3.0,
    scale_hypha = 1.0,
):
    """
    Converts inference-time activation control into permanent weight patching.

    Original hook behavior:

      MLP:
        a[..., neuron_id] *= scale
        out = down_proj(a)

      Equivalent weight patch:
        down_proj.weight[:, neuron_id] *= scale

      Attention:
        z[..., start:end] *= scale
        out = o_proj(z)

      Equivalent weight patch:
        o_proj.weight[:, start:end] *= scale
    """

    mlp_components = mlp_components or defaultdict(dict)
    attn_components = attn_components or defaultdict(dict)

    layers = get_layers(model)

    n_mlp = 0
    n_attn = 0

    if control_mode in ["mlp", "both"]:
        for layer_id, comps in mlp_components.items():
            if layer_id >= len(layers):
                print(f"[WARN] skip MLP layer {layer_id}: out of range")
                continue

            down_proj = layers[layer_id].mlp.down_proj

            for neuron_id, info in comps.items():
                if scale_hypha == 1.0:
                    scale = make_scale(
                        info,
                        strength=mlp_strength,
                        task_mode=task_mode,
                        use_score_weight=use_score_weight,
                        min_scale=min_scale,
                        max_scale=max_scale,
                    )
                else:
                    scale = scale_hypha

                if neuron_id >= down_proj.weight.shape[1]:
                    print(f"[WARN] skip neuron {neuron_id} at layer {layer_id}: out of range")
                    continue

                down_proj.weight[:, neuron_id].mul_(scale)
                n_mlp += 1

    if control_mode in ["attn", "both"]:
        for layer_id, comps in attn_components.items():
            if layer_id >= len(layers):
                print(f"[WARN] skip Attn layer {layer_id}: out of range")
                continue

            layer = layers[layer_id]
            o_proj = layer.self_attn.o_proj
            head_dim = layer.self_attn.head_dim

            for head_id, info in comps.items():
                start = head_id * head_dim
                end = (head_id + 1) * head_dim

                if end > o_proj.weight.shape[1]:
                    print(f"[WARN] skip head {head_id} at layer {layer_id}: out of range")
                    continue

                if scale_hypha == 1.0:
                    scale = make_scale(
                        info,
                        strength=attn_strength,
                        task_mode=task_mode,
                        use_score_weight=use_score_weight,
                        min_scale=min_scale,
                        max_scale=max_scale,
                    )
                else:
                    scale = scale_hypha

                o_proj.weight[:, start:end].mul_(scale)
                n_attn += 1

    print(f"[✓] patched MLP neurons: {n_mlp}")
    print(f"[✓] patched attention heads: {n_attn}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", default="Qwen2.5-7B", choices=["Qwen2.5-7B", "TutorRL", "Qwen3-8B"])
    parser.add_argument("--target_model_name", default="Qwen2.5-7B", choices=["Qwen2.5-7B", "SocraticLM", "TutorRL", "Qwen3-8B"])
    parser.add_argument("--cnt_add_emo", type=int, default=6, choices=[6, 4, 2])

    parser.add_argument("--control_mode", choices=CONTROL_MODES, default="both")
    parser.add_argument("--task_mode", choices=TASK_MODES, default="suppress")

    parser.add_argument("--selected_csv_dir", default="local_components_identification")
    parser.add_argument("--selected_method", type=str, default="stat", choices=["stat", "top_10", "top_10"])


    parser.add_argument("--score_col", default="shared_score")
    parser.add_argument("--use_signed", action="store_true")
    parser.add_argument("--no_score_weight", action="store_true")
    
    parser.add_argument("--save_dir", type=str, default="save_model_using_hook")

    parser.add_argument("--mlp_strength", type=float, default=1.0)
    parser.add_argument("--attn_strength", type=float, default=1.0)
    parser.add_argument("--layer_strengths", type=float, default=1.0)

    parser.add_argument("--dtype", default="float16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--device", default="cuda")
    
    parser.add_argument("--scale_hypha", type=float, default=1.0)
    
    parser.add_argument("--is_random", action="store_true")

    args = parser.parse_args()


    args.mlp_selected_csv = Path(args.selected_csv_dir) / args.model_name / str(args.cnt_add_emo) / args.target_model_name / "mlp_neurons" / f"selected_neurons_leaked_only_EMO{args.cnt_add_emo}_{args.selected_method}.csv"
    args.attn_selected_csv = Path(args.selected_csv_dir) / args.model_name / str(args.cnt_add_emo) / args.target_model_name / "attention_heads" / f"selected_head_leaked_only_EMO{args.cnt_add_emo}_{args.selected_method}.csv"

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
            is_random=args.is_random,
            random_seed=42,
        )

    if (args.control_mode in ["attn", "both"]) and (args.target_model_name != "SocraticLM" and args.model_name=="Qwen2.5-7B"):
        attn_components = load_selected_components(
            args.attn_selected_csv,
            component_type="attn",
            score_col=args.score_col,
            use_signed=args.use_signed,
            is_random=args.is_random,
            random_seed=42,
        )

    apply_control_to_weights(
        model=model,
        mlp_components=mlp_components,
        attn_components=attn_components,
        control_mode=args.control_mode,
        task_mode=args.task_mode,
        mlp_strength=args.mlp_strength,
        attn_strength=args.attn_strength,
        use_score_weight=not args.no_score_weight,
        scale_hypha=args.scale_hypha,
    )
    
    if args.is_random:
        save_dir = Path(args.save_dir) / args.target_model_name / f"ablation" / f"{args.model_name}_EMOS{str(args.cnt_add_emo)}_{args.control_mode}_{args.task_mode}_{args.score_col}_is_random_component"
    elif args.scale_hypha == 1.0:
        save_dir = Path(args.save_dir) / args.target_model_name / f"{args.model_name}_EMOS{str(args.cnt_add_emo)}_{args.control_mode}_{args.task_mode}_{args.score_col}"
    else:
        save_dir = Path(args.save_dir) / args.target_model_name / f"ablation" / f"{args.model_name}_EMOS{str(args.cnt_add_emo)}_{args.control_mode}_{args.task_mode}_{args.score_col}_scale_hypha_{args.scale_hypha}"
    
    save_dir=ensure_dir(save_dir)

    model.save_pretrained(save_dir, safe_serialization=True)
    tok.save_pretrained(save_dir)
    normalize_tokenizer_special_tokens(save_dir)
    print(f"[✓] controlled model saved to: {save_dir}")

if __name__ == "__main__":
    main()