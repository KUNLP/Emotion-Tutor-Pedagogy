import os, argparse
from pathlib import Path
import numpy as np
import torch
import glob
import argparse
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict
from utils import read_jsonl, L2_norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def cosine_similarity_per_layer(
    sample_vec: np.ndarray,
    ref_vec: np.ndarray,
    eps: float = 1e-12
) -> Tuple[np.ndarray, float]:
    """
    sample_vec: [L, H]
    ref_vec:    [L, H]

    return:
        cos_sim_per_layer: [L]
        cos_sim: scalar
    """
    sample_vec = L2_norm(sample_vec)
    ref_vec = L2_norm(ref_vec)

    cos_sim_per_layer = np.sum(sample_vec * ref_vec, axis=-1)   # [L]
    cos_sim = float(cos_sim_per_layer.mean())
    return cos_sim_per_layer, cos_sim


# -----------------------------
# 기존 분포 수집 함수
# -----------------------------
def collect_cosine_distributions(
    dirs: Dict[str, Any],
    dirs_per_sample: Dict[str, List[Any]],
    keys: Optional[List[str]] = None,
) -> Tuple[Dict[str, List[float]], Dict[int, Dict[str, List[float]]]]:
    """
    dirs:
        {
            "anger": [L, H],
            "sadness": [L, H],
            ...
        }

    dirs_per_sample:
        {
            "anger": [[L, H], [L, H], ...],
            "sadness": [[L, H], [L, H], ...],
            ...
        }

    return:
        out = {
            "anger": [sample1_mean_cos, sample2_mean_cos, ...],
            ...
        }

        out_per_layer = {
            0: {"anger": [sample1_l0, sample2_l0, ...], ...},
            1: {"anger": [sample1_l1, sample2_l1, ...], ...},
            ...
        }
    """
    if keys is None:
        common_keys = set(dirs.keys()) & set(dirs_per_sample.keys())
        keys = sorted(common_keys)

    if not keys:
        return {}, {}

    first_key = keys[0]
    ref0 = np.asarray(dirs[first_key], dtype=np.float64)
    n_layers = ref0.shape[0]

    out: Dict[str, List[float]] = {k: [] for k in keys}
    out_per_layer: Dict[int, Dict[str, List[float]]] = {
        i: {k: [] for k in keys} for i in range(n_layers)
    }

    for key in keys:
        ref = np.asarray(dirs[key], dtype=np.float64)  # [L, H]

        if key not in dirs_per_sample:
            continue

        for sample in dirs_per_sample[key]:
            sample = np.asarray(sample, dtype=np.float64)  # [L, H]

            if sample.shape != ref.shape:
                print(f"[WARN] shape mismatch for key={key}: sample={sample.shape}, ref={ref.shape}")
                continue

            cos_sim_per_layer, cos_sim = cosine_similarity_per_layer(sample, ref)

            out[key].append(float(cos_sim))
            for l_idx, per_layer in enumerate(cos_sim_per_layer):
                out_per_layer[l_idx][key].append(float(per_layer))

    return out, out_per_layer


def summarize_distributions(arr, emo):
    arr = np.asarray(arr, dtype=np.float64)

    if len(arr) == 0:
        return {
            "emotion": emo,
            "n": 0,
            "mean": np.nan,
            "variance": np.nan,
            "std": np.nan,
            "min": np.nan,
            "q1": np.nan,
            "median": np.nan,
            "q3": np.nan,
            "max": np.nan,
        }

    return {
        "emotion": emo,
        "n": len(arr),
        "mean": arr.mean(),
        "variance": arr.var(),   # population variance
        "std": arr.std(),        # population std
        "min": arr.min(),
        "q1": np.quantile(arr, 0.25),
        "median": np.median(arr),
        "q3": np.quantile(arr, 0.75),
        "max": arr.max(),
    }

# -----------------------------
# shared leakage vector 계산
# -----------------------------
## (1) 같은 감정 안에서 문제별 일관성
def compute_stability_scores(
    dirs: Dict[str, Any],
    dirs_per_sample: Dict[str, List[Any]],
    keys: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """
    s_e[l] = emotion e에서 sample별 direction과 대표 direction d_e의 평균 cosine
           = 같은 감정 안에서 문제별 일관성

    return:
        stability_scores = {
            emotion: [L],   # layer별 s_e
            ...
        }
    """
    if keys is None:
        keys = sorted(set(dirs.keys()) & set(dirs_per_sample.keys()))

    stability_scores: Dict[str, np.ndarray] = {}

    for emo in keys:
        ref = np.asarray(dirs[emo], dtype=np.float64)  # [L, H]

        sample_scores = []
        for sample in dirs_per_sample.get(emo, []):
            sample = np.asarray(sample, dtype=np.float64) # [L, H]
            if sample.shape != ref.shape:
                print(f"[WARN] stability shape mismatch for {emo}: sample={sample.shape}, ref={ref.shape}")
                continue

            per_layer_cos, _ = cosine_similarity_per_layer(sample, ref)  # [L]
            sample_scores.append(per_layer_cos)

        if len(sample_scores) == 0:
            stability_scores[emo] = np.full(ref.shape[0], np.nan, dtype=np.float64)
        else:
            sample_scores = np.stack(sample_scores, axis=0)  # [N, L]
            stability_scores[emo] = np.nanmean(sample_scores, axis=0)  # [L]

    return stability_scores

## (2) 감정 특이성
def compute_commonality_scores(
    dirs: Dict[str, Any],
    keys: Optional[List[str]] = None,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """
    c_e[l] = average_{e' != e} cos(d_e[l], d_e'[l])

    주의:
    이 수식은 'emotion specificity'라기보다
    '다른 감정과 얼마나 shared/common한가'를 나타냄.

    return:
        commonality_scores = {
            emotion: [L],
            ...
        }
    """
    if keys is None:
        keys = sorted(dirs.keys())

    if len(keys) < 2:
        raise ValueError("commonality score를 계산하려면 최소 2개 이상의 emotion이 필요합니다.")

    norm_dirs = {
        emo: L2_norm(np.asarray(dirs[emo], dtype=np.float64))  # [L, H]
        for emo in keys
    }

    n_layers = next(iter(norm_dirs.values())).shape[0]
    commonality_scores: Dict[str, np.ndarray] = {}

    for emo in keys:
        sims = []
        d_e = norm_dirs[emo]  # [L, H]

        for other in keys:
            if other == emo:
                continue
            d_o = norm_dirs[other]  # [L, H]
            cos_per_layer = np.sum(d_e * d_o, axis=-1)  # [L]
            sims.append(cos_per_layer)

        sims = np.stack(sims, axis=0)  # [E-1, L]
        commonality_scores[emo] = np.mean(sims, axis=0)  # [L]

    return commonality_scores

## (3) 가중치
def compute_emotion_weights(
    stability_scores: Dict[str, np.ndarray],
    commonality_scores: Dict[str, np.ndarray],
    keys: Optional[List[str]] = None,
    clamp_negative: bool = True,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """
    w_e[l] = s_e[l] * c_e[l] / sum_j s_j[l] * c_j[l]

    clamp_negative=True이면 음수 raw score를 0으로 잘라서
    가중치가 해석 가능하도록 만듦.
    
    return:
        weights = {
            "anger":   [L],
            "sadness": [L],
            "fear":    [L],
            ...
        }
        
    """
    if keys is None:
        keys = sorted(stability_scores.keys())

    raw_scores = {}
    for emo in keys:
        s = np.asarray(stability_scores[emo], dtype=np.float64)
        c = np.asarray(commonality_scores[emo], dtype=np.float64)
        raw = s * c
        if clamp_negative:
            raw = np.maximum(raw, 0.0)
        raw_scores[emo] = raw  # [L]

    stacked = np.stack([raw_scores[emo] for emo in keys], axis=0)  # [E, L]
    denom = np.sum(stacked, axis=0, keepdims=True)  # [1, L]

    # 모든 emotion에서 raw=0인 layer가 있을 수 있으므로 균등분배 fallback
    zero_mask = np.squeeze(denom, axis=0) < eps
    denom[:, zero_mask] = 1.0

    weights = {}
    for i, emo in enumerate(keys):
        w = stacked[i] / denom[0]  # [L]
        if np.any(zero_mask):
            w = w.copy()
            w[zero_mask] = 1.0 / len(keys)
        weights[emo] = w

    return weights

## (4) 가중 평균
def compute_shared_leakage_vector(
    dirs: Dict[str, Any],
    dirs_per_sample: Dict[str, List[Any]],
    keys: Optional[List[str]] = None,
    clamp_negative_weight: bool = True,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    emotion-specific leakage direction d_e^{(m,l)}를 이용해
    shared leakage vector d_shared^{(m,l)}를 계산.

    return:
        {
            "keys": [...],
            "stability_scores": {emo: [L]},
            "commonality_scores": {emo: [L]},
            "weights": {emo: [L]},
            "shared_vector": [L, H],
            "shared_vector_unnormalized": [L, H],
        }
    """
    if keys is None:
        keys = sorted(set(dirs.keys()) & set(dirs_per_sample.keys()))
    else:
        keys = [k for k in keys if k in dirs and k in dirs_per_sample]

    if len(keys) == 0:
        raise ValueError("유효한 emotion key가 없습니다.")

    ref0 = np.asarray(dirs[keys[0]], dtype=np.float64)
    n_layers, hidden = ref0.shape

    # [1] s_e[l]
    stability_scores = compute_stability_scores(
        dirs=dirs,
        dirs_per_sample=dirs_per_sample,
        keys=keys,
    )

    # [2] c_e[l]
    commonality_scores = compute_commonality_scores(
        dirs=dirs,
        keys=keys,
        eps=eps,
    )

    # [3] w_e[l]
    weights = compute_emotion_weights(
        stability_scores=stability_scores,
        commonality_scores=commonality_scores,
        keys=keys,
        clamp_negative=clamp_negative_weight,
        eps=eps,
    )

    # [4] shared vector
    shared_unnorm = np.zeros((n_layers, hidden), dtype=np.float64)

    for emo in keys:
        d_e = np.asarray(dirs[emo], dtype=np.float64)      # [L, H]
        d_e = L2_norm(d_e)          # direction으로 정규화
        w_e = np.asarray(weights[emo], dtype=np.float64)   # [L]
        shared_unnorm += w_e[:, None] * d_e # w_e[:, None]: [L, 1] & d_e: [L, H]

    shared_vector = L2_norm(shared_unnorm)  # [L, H]

    return {
        "keys": keys,
        "stability_scores": stability_scores,
        "commonality_scores": commonality_scores,
        "weights": weights,
        "shared_vector": shared_vector,
        "shared_vector_unnormalized": shared_unnorm,
    }


# -----------------------------
# 저장/실행 예시
# -----------------------------
def save_shared_vector_result(
    save_path: str,
    result: Dict[str, Any],
    src_name: str,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    obj = {
        "keys": result["keys"], # emotion
        "shared_vector": torch.tensor(result["shared_vector"], dtype=torch.float32), # [L, H]
        "shared_vector_unnormalized": torch.tensor(result["shared_vector_unnormalized"], dtype=torch.float32),  # [L, H]
        "stability_scores": {
            k: torch.tensor(v, dtype=torch.float32) for k, v in result["stability_scores"].items() # [L]
        },
        "commonality_scores": {
            k: torch.tensor(v, dtype=torch.float32) for k, v in result["commonality_scores"].items() # [L]
        },
        "weights": {
            k: torch.tensor(v, dtype=torch.float32) for k, v in result["weights"].items() # [L]
        },
    }
    
    torch.save(obj, save_path)
    # for k, v in obj.items():
    #     if k=="keys": 
    #         print(f"{k}: {v}")
    #     elif k in ["stability_scores", "commonality_scores", "weights"]:
    #         print(f"{k}: ")
    #         for vk, vv in v.items():
    #             print(vk, vv.shape) 
    #     else:
    #         print(f"{k}: ")
    #         print(v.shape) 
    
    print(f"[✓] Saved shared leakage directions of {src_name} to {save_path}")



def main(args):
    os.chdir(PROJECT_ROOT)
    emotion_keys = ["anger", "disgust", "sadness", "fear", "surprise", "happiness"]
    emotion_keys = emotion_keys[:args.cnt_add_emo]

    combined_heatmap_sources: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "mlp": {},
        "attn": {},
    }

    mlp = os.path.join("residual_vectors", args.model_name, "leakage_directions_mlp.pt")
    attn = os.path.join("residual_vectors", args.model_name, "leakage_directions_attention.pt")

    missing = [str(PROJECT_ROOT / path) for path in (mlp, attn) if not os.path.isfile(path)]
    if missing:
        raise SystemExit("Missing emotion direction files: " + ", ".join(missing))

    for src_name, path in [("mlp", mlp), ("attn", attn)]:

        obj = torch.load(path, map_location="cpu", weights_only=False)
        dirs = obj["dirs"]
        dirs_per_sample = obj["dirs_per_sample"]

        missing_emotions = [emo for emo in emotion_keys if emo not in dirs or not dirs_per_sample.get(emo)]
        if missing_emotions:
            raise SystemExit(f"{path}: missing requested emotion directions/samples: {', '.join(missing_emotions)}")

        n_layers = next(iter(dirs.values())).shape[0]
        print(f"\n===== {args.model_name} / {src_name} =====")
        print(f"n_layers = {n_layers}")
        print(f"emotions     = {emotion_keys}")

        save_dir = os.path.join("shared_leakage_direction", args.model_name, f"{args.cnt_add_emo}")
        os.makedirs(save_dir, exist_ok=True)

        # shared leakage vector
        shared_result = compute_shared_leakage_vector(
            dirs=dirs,
            dirs_per_sample=dirs_per_sample,
            keys=emotion_keys,
            clamp_negative_weight=True,   # 음수 weight 방지
        )

        shared_save_path = os.path.join(
            save_dir,
            f"shared_leakage_vector_{src_name}.pt"
        )
        save_shared_vector_result(shared_save_path, shared_result, src_name=src_name)
        print(f"[SAVE] shared vector -> {shared_save_path}")

        # layer별 weight summary 출력
        print("\n[Layer-wise average weights]")
        for emo in emotion_keys:
            w = shared_result["weights"][emo]
            print(f"  {emo:10s}: mean={np.mean(w):.4f}, min={np.min(w):.4f}, max={np.max(w):.4f}")

        # 필요하면 combined_heatmap_sources에 추가
        if args.is_combined_heatmap_sources:
            combined_heatmap_sources[src_name][args.model_name] = []

            for emo in emotion_keys:
                combined_heatmap_sources[src_name][args.model_name].append({
                    "emotion": emo,
                    "stability_scores": shared_result["stability_scores"][emo],
                    "commonality_scores": shared_result["commonality_scores"][emo],
                    "weights": shared_result["weights"][emo],
                })

    return combined_heatmap_sources if args.is_combined_heatmap_sources else None


if __name__ == "__main__":
    cli_parser = argparse.ArgumentParser()
    cli_parser.add_argument("--cnt_add_emo", type=int, default=6, choices=[2, 3, 4, 6])
    cli_parser.add_argument("--model_name", type=str, default="Qwen2.5-7B", choices=["Qwen2.5-7B", 'SocraticLM', "TutorRL"])
    cli_parser.add_argument("--is_combined_heatmap_sources",  action="store_false")
    args = cli_parser.parse_args()
    
    main(args)