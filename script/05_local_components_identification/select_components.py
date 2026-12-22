#!/usr/bin/env python3
"""Select leakage-specific components from existing per-emotion contributions.

The four selection functions below are preserved from
script/6_random_direction_control_pipeline.py in the supplied archive.
This entrypoint only selects components; it does not generate random directions,
run model inference, or export checkpoints.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NEGATIVE_EMOTIONS = ["anger", "disgust", "sadness", "fear"]


def read_emotion_csvs(base_dir: Path, component_type: str, emotions):
    dfs = []
    for emo in emotions:
        if component_type == "mlp":
            p = base_dir / f"contrib_mean_{emo}.csv"
        else:
            p = base_dir / f"head_contrib_mean_{emo}.csv"

        if not p.exists():
            raise FileNotFoundError(f"Missing contribution CSV: {p}")

        df = pd.read_csv(p)
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def compute_shared_importance(df: pd.DataFrame, component_type: str):
    """
    Mirrors the important part of the supplied component-selection code:
      importance = |C_mean|
      aggregate across emotions
      shared_score = importance_min / (1 + CV)
    """
    df = df.copy()
    id_col = "neuron" if component_type == "mlp" else "head"

    df["importance"] = df["C_mean"].abs()
    df["pos_minus_neg"] = df["C_pos"] - df["C_neg"]
    df["pos_ratio"] = df["C_pos"] / (df["C_pos"] + df["C_neg"] + 1e-12)

    agg = {
        "n_emotions": ("emotion", "nunique"),
        "importance_mean": ("importance", "mean"),
        "importance_min": ("importance", "min"),
        "importance_max": ("importance", "max"),
        "importance_std": ("importance", "std"),
        "signed_mean": ("C_mean", "mean"),
        "signed_abs_mean": ("C_mean", lambda x: np.mean(np.abs(x))),
        "C_pos_mean": ("C_pos", "mean"),
        "C_neg_mean": ("C_neg", "mean"),
        "pos_minus_neg_mean": ("pos_minus_neg", "mean"),
        "pos_ratio_mean": ("pos_ratio", "mean"),
    }

    if component_type == "mlp":
        agg.update({
            "beta_mean": ("beta", "mean"),
            "beta_abs_mean": ("beta", lambda x: np.mean(np.abs(x))),
        })
    else:
        agg.update({
            "beta_norm_mean": ("beta_norm", "mean"),
            "beta_norm_abs_mean": ("beta_norm", lambda x: np.mean(np.abs(x))),
        })

    grouped = (
        df.groupby(["layer", id_col])
        .agg(**agg)
        .reset_index()
    )

    grouped["importance_std"] = grouped["importance_std"].fillna(0.0)
    grouped["importance_cv"] = (
        grouped["importance_std"] /
        (grouped["importance_mean"].abs() + 1e-12)
    )
    grouped["shared_score"] = (
        grouped["importance_min"] /
        (grouped["importance_cv"] + 1.0)
    )
    return grouped


def stat_select(df: pd.DataFrame, score_col="importance_min", z=2.0):
    scores = df[score_col].to_numpy(dtype=np.float64)
    if len(scores) == 0:
        return df.copy(), np.nan
    threshold = float(scores.mean() + z * scores.std())
    selected = (
        df[df[score_col] >= threshold]
        .sort_values(score_col, ascending=False)
        .reset_index(drop=True)
    )
    return selected, threshold


def select_leaked_only(
    local_root: Path,
    model_name: str,
    target_model_name: str,
    cnt_add_emo: int,
    component_type: str,
    z: float,
):
    """
    Aggregate contributions over the first cnt_add_emo negative emotions,
    select high-contribution components separately for leaked/nonleaked,
    then retain leaked-only components.

    Produces exactly the filenames expected by
    5_save_model_using_leakage_control.py with selected_method='stat'.
    """
    if cnt_add_emo != 4:
        raise ValueError(
            "This random-direction baseline is defined here for the four "
            "negative emotions. Please use --cnt_add_emo 4."
        )

    subdir = "mlp_neurons" if component_type == "mlp" else "attention_heads"
    id_col = "neuron" if component_type == "mlp" else "head"

    base = (
        local_root / model_name / str(cnt_add_emo) /
        target_model_name / subdir
    )

    selected_by_class = {}

    for leakage in ["leaked", "nonleaked"]:
        class_dir = base / leakage
        raw = read_emotion_csvs(
            class_dir,
            component_type,
            NEGATIVE_EMOTIONS[:cnt_add_emo],
        )
        importance = compute_shared_importance(raw, component_type)
        selected, threshold = stat_select(
            importance,
            score_col="importance_min",
            z=z,
        )

        analysis_dir = class_dir / component_type
        analysis_dir.mkdir(parents=True, exist_ok=True)

        raw.to_csv(
            analysis_dir / f"raw_EMO{cnt_add_emo}_stat.csv",
            index=False,
        )
        importance.sort_values(
            "importance_min", ascending=False
        ).to_csv(
            analysis_dir / f"neuron_importance_EMO{cnt_add_emo}_stat.csv",
            index=False,
        )
        selected.to_csv(
            analysis_dir /
            f"selected_neurons_EMO{cnt_add_emo}_stat_importance_min.csv",
            index=False,
        )

        print(
            f"[SELECT] {component_type}/{leakage}: "
            f"{len(selected)}/{len(importance)} selected; "
            f"threshold={threshold:.8g}"
        )
        selected_by_class[leakage] = selected

    leaked = selected_by_class["leaked"]
    nonleaked = selected_by_class["nonleaked"]

    leaked_pairs = set(
        leaked[["layer", id_col]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    nonleaked_pairs = set(
        nonleaked[["layer", id_col]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    leaked_only_pairs = leaked_pairs - nonleaked_pairs

    if leaked_only_pairs:
        mask = leaked[["layer", id_col]].apply(tuple, axis=1).isin(leaked_only_pairs)
        leaked_only = leaked[mask].copy()
    else:
        leaked_only = leaked.iloc[0:0].copy()

    if component_type == "mlp":
        out = base / f"selected_neurons_leaked_only_EMO{cnt_add_emo}_stat.csv"
    else:
        out = base / f"selected_head_leaked_only_EMO{cnt_add_emo}_stat.csv"

    leaked_only.to_csv(out, index=False)

    print(
        f"[SAVE] {component_type} leaked-only: "
        f"{len(leaked_only)} components -> {out}"
    )
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Select leaked-only MLP neurons and attention heads."
    )
    parser.add_argument("--local_root", type=Path, default=Path("local_components_identification"))
    parser.add_argument("--model_name", default="Qwen2.5-7B")
    parser.add_argument("--target_model_name", default="Qwen2.5-7B")
    parser.add_argument("--cnt_add_emo", type=int, choices=[4], default=4)
    parser.add_argument("--control_mode", choices=["mlp", "attn", "both"], default="both")
    parser.add_argument("--z", type=float, default=2.0)
    args = parser.parse_args()

    if args.control_mode in ["mlp", "both"]:
        select_leaked_only(
            args.local_root, args.model_name, args.target_model_name,
            args.cnt_add_emo, "mlp", args.z,
        )
    if args.control_mode in ["attn", "both"]:
        select_leaked_only(
            args.local_root, args.model_name, args.target_model_name,
            args.cnt_add_emo, "attn", args.z,
        )


if __name__ == "__main__":
    main()
