import os, argparse
from pathlib import Path
import numpy as np
import torch
import glob
from collections import defaultdict
from utils import read_jsonl, L2_norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ["Qwen2.5-7B", "SocraticLM", "TutorRL"]

# 6 emotions
EMOS6 = ["anger","sadness","happiness","fear","surprise","disgust"]
CLASSES = ["leaked", "nonleaked"]
CLASS_TYPE = "leakage"

def debug_directions(dirs, pre_norm, L, Hdim, label=""):
    """
    direction 값들의 유효성을 종합적으로 검증한다.
    이전 포맷: dirs/pre_norm 키가 CLASSES(leaked, nonleaked)만 있음.
    현재 포맷: 키가 {emotion}_{class}(예: anger_leaked) 형태.
    """
    print(f"\n{'='*60}")
    print(f"  DEBUG: {label} direction 진단")
    print(f"{'='*60}")

    legacy = set(dirs.keys()) == set(CLASSES) and len(dirs) == len(CLASSES)
    cls_list = list(CLASSES) if legacy else sorted(dirs.keys())
    if set(cls_list) != set(dirs.keys()):
        missing = set(cls_list) - set(dirs.keys())
        extra = set(dirs.keys()) - set(cls_list)
        print(f"\n  [WARN] dirs 키와 예상 목록 불일치: missing={missing}, extra={extra}")
        cls_list = sorted(dirs.keys())

    L_eff = int(next(iter(dirs.values())).shape[0]) if dirs else int(L)
    if L_eff != L:
        print(f"\n  ℹ  인자 L={L}와 실제 레이어 수 {L_eff} 불일치 → 디버그는 L_eff={L_eff} 기준")

    # --- 1. 기본 형상 & NaN/Inf 검사 ---
    print("\n[1] Shape / NaN / Inf 검사")
    has_issue = False
    for k in cls_list:
        v = dirs[k]
        nan_cnt = np.isnan(v).sum()
        inf_cnt = np.isinf(v).sum()
        zero_rows = (np.linalg.norm(v, axis=1) == 0).sum()
        status = "OK"
        if nan_cnt or inf_cnt or zero_rows:
            status = "WARN"
            has_issue = True
        print(f"  {k:>20s} | shape={v.shape} | NaN={nan_cnt} | Inf={inf_cnt} | zero-rows={zero_rows} | {status}")
    if not has_issue:
        print("  => 모든 방향 키 정상")

    # --- 2. 레이어별 norm 통계 (정규화 후 ≈1 이어야 함) ---
    print("\n[2] 레이어별 L2-norm 통계 (정규화 후 ≈1.0 기대)")
    for k in cls_list:
        norms = np.linalg.norm(dirs[k], axis=1)  # [L]
        print(f"  {k:>20s} | min={norms.min():.6f} | max={norms.max():.6f} "
              f"| mean={norms.mean():.6f} | std={norms.std():.6f}")

    # --- 3. 클래스 간 코사인 유사도 (방향 분리 정도 확인) ---
    print("\n[3] 방향 키 간 코사인 유사도 (평균 over layers)")
    n_keys = len(cls_list)
    cos_matrix = np.zeros((n_keys, n_keys))
    for i, c1 in enumerate(cls_list):
        for j, c2 in enumerate(cls_list):
            cos_per_layer = np.array([
                np.dot(dirs[c1][l], dirs[c2][l]) /
                (np.linalg.norm(dirs[c1][l]) * np.linalg.norm(dirs[c2][l]) + 1e-12)
                for l in range(L_eff)
            ])
            cos_matrix[i, j] = cos_per_layer.mean()

    col_w = max(12, max(len(str(c)) for c in cls_list) + 2)
    header = " " * 18 + "".join(f"{str(c):>{col_w}s}" for c in cls_list)
    print(header)
    for i, c1 in enumerate(cls_list):
        row = f"  {str(c1):>18s}"
        for j in range(n_keys):
            row += f"{cos_matrix[i, j]:>{col_w}.4f}"
        print(row)

    off_diag = cos_matrix[np.triu_indices(n_keys, k=1)]
    print(f"\n  off-diagonal 평균 cos: {off_diag.mean():.4f} | "
          f"min: {off_diag.min():.4f} | max: {off_diag.max():.4f}")
    if legacy and len(CLASSES) == 2:
        print("  ℹ  2-class 세팅에서 cos=-1.0은 수학적 필연 (centering → 항상 반대 방향)")
    elif n_keys > 2:
        if off_diag.max() > 0.95:
            print("  ⚠  일부 방향 쌍이 cos > 0.95 → 거의 동일한 방향, 분리 불충분")
        if off_diag.min() < -0.95:
            print("  ⚠  일부 방향 쌍이 cos < -0.95 → 거의 반대 방향")
    if not legacy and all(f"{emo}_leaked" in dirs and f"{emo}_nonleaked" in dirs for emo in EMOS6):
        print("\n  [3b] 감정별 leaked↔nonleaked 평균 cos (레이어 평균)")
        for emo in EMOS6:
            a, b = f"{emo}_leaked", f"{emo}_nonleaked"
            cos_e = np.mean([
                np.dot(dirs[a][l], dirs[b][l]) /
                (np.linalg.norm(dirs[a][l]) * np.linalg.norm(dirs[b][l]) + 1e-12)
                for l in range(L_eff)
            ])
            print(f"    {emo:>10s} | mean cos(leaked,nonleaked) = {cos_e:.4f}")

    # --- 4. ★ 정규화 전 norm (레이어별 실제 분리 크기) ---
    print("\n[4] 정규화 전 레이어별 L2-norm (참조 방향 기준)")
    if legacy:
        print("    → 이 값이 큰 레이어일수록 leaked/nonleaked 차이가 큼")
    else:
        print("    → 참조 키(첫 키) 기준 pre-norm 크기")
    ref_key = cls_list[0]
    pn = pre_norm.get(ref_key)
    if pn is None:
        print(f"  [SKIP] pre_norm에 참조 키 {ref_key!r} 없음")
    else:
        raw_norms = np.linalg.norm(pn, axis=1)  # [L]
        top5 = np.argsort(raw_norms)[-5:][::-1]
        bot5 = np.argsort(raw_norms)[:5]
        print(f"  참조 키: {ref_key}")
        print(f"  전체 | min={raw_norms.min():.6f} | max={raw_norms.max():.6f} "
              f"| mean={raw_norms.mean():.6f} | std={raw_norms.std():.6f}")
        print(f"  상위 5 레이어 (분리 큼):  {list(top5)} → norm={raw_norms[top5]}")
        print(f"  하위 5 레이어 (분리 작음): {list(bot5)} → norm={raw_norms[bot5]}")
        print()
        print(f"  {'layer':>6s} | {'pre-norm':>12s} | bar")
        print(f"  {'-'*6}-+-{'-'*12}-+-{'-'*40}")
        max_norm = raw_norms.max() if raw_norms.max() > 0 else 1.0
        for l in range(L_eff):
            bar_len = int(40 * raw_norms[l] / max_norm)
            marker = " ★" if l in top5 else ""
            print(f"  {l:>6d} | {raw_norms[l]:>12.6f} | {'█' * bar_len}{marker}")

    # --- 5. 레이어별 direction 원소 절대값 통계 ---
    print("\n[5] 정규화 후 direction 원소 절대값 통계")
    all_vals = np.concatenate([dirs[k].ravel() for k in cls_list])
    print(f"  전체 | mean={np.mean(np.abs(all_vals)):.6f} | "
          f"std={np.std(all_vals):.6f} | "
          f"min={all_vals.min():.6f} | max={all_vals.max():.6f}")

    # --- 6. 레이어별 분산 (정규화 전 기준) ---
    print("\n[6] 레이어별 방향 키 간 분산 - 정규화 전 (실제 분리도)")
    if not all(k in pre_norm for k in cls_list):
        print(f"  [SKIP] pre_norm에 dirs 키 전체 없음 (필요: {cls_list})")
    else:
        layer_var = []
        for l in range(L_eff):
            vecs = np.stack([pre_norm[k][l] for k in cls_list], axis=0)  # [C, H]
            var = np.var(vecs, axis=0).mean()
            layer_var.append(var)
        layer_var = np.array(layer_var)
        top5_v = np.argsort(layer_var)[-5:][::-1]
        bot5_v = np.argsort(layer_var)[:5]
        print(f"  분산 범위: [{layer_var.min():.6f}, {layer_var.max():.6f}]")
        print(f"  상위 5 레이어 (분리 잘 됨): {list(top5_v)} → var={layer_var[top5_v]}")
        print(f"  하위 5 레이어 (분리 약함):  {list(bot5_v)} → var={layer_var[bot5_v]}")

    print(f"\n{'='*60}\n")

def load_groups(data_dir: Path, data_type: str):
    """
    Load data of specified type, return groups: list[dict emo->[L,H]]
    """
    pts = sorted(data_dir.glob("*.pt"))
    
    print(f"Loading {len(pts)} files for {data_type} emotion direction calculation...")
    
    # 按skeleton_id和valence分组，收集所有情绪数据
    # Group by skeleton_id and valence, collect all emotion data
    from collections import defaultdict
    grouped_data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    
    for p in pts:
        try:
            rec = torch.load(p, map_location="cpu")
        except Exception as e:
            print(f"[LOAD-ERROR] {p.name}: {e}")
            continue
        
        H = rec.get("hidden_last_all_layers", {})
        if not H:
            print(f"[SKIP] {p.name}: no hidden_last_all_layers")
            continue
            
        # Extract skeleton_id and valence from filename
        filename = p.stem
        group_key, tmp = filename.split('__') # problem_id
        # print(group_key, tmp)
        _, num = tmp.replace("_re", "").split('_')
        emotion = rec['emotion'].replace("_re", "")

        # Get emotion data from hidden_last_all_layers
        for cls, tensor in H.items():
            if cls in CLASSES:
                grouped_data[group_key][emotion][num][cls] = tensor.numpy().astype(np.float32)

    # Convert to groups: each group may omit some emotions, but every kept emotion
    # must have both leaked and nonleaked so centering stays well-defined.
    groups = []
    for group_key, dict_data in grouped_data.items():
        present_emos = []
        for emo in EMOS6:
            if emo not in dict_data:
                continue
            ed = dict_data[emo]
            for num, data in ed.items():
                if all(cls in data for cls in CLASSES):
                    present_emos.append(emo)
                    group_dict = {cls: data[cls] for cls in CLASSES}
                    group_dict["_meta"] = {
                        "problem_id": group_key,
                        "emotion": emo,
                    }
                    groups.append(group_dict)
                else:
                    miss_c = [c for c in CLASSES if c not in data]
                    print(f"[WARN] {group_key}/{emo}/{num}: missing classes {miss_c}, skip this emotion")

        if not present_emos:
            print(f"[SKIP] {group_key}: no emotion has both {CLASSES}")
            continue

        absent = [emo for emo in EMOS6 if emo not in present_emos]
        # if absent:
        #     print(f"[INFO] {group_key}: use {len(present_emos)}/{len(EMOS6)} emotions; absent={absent}")

    if not groups:
        raise RuntimeError(f"No usable groups found in {data_dir}")

    # 첫 번째 tensor 값으로 shape 파악 (_meta 제외)
    first_group = groups[0]
    first_arr = next(v for k, v in first_group.items() if k != "_meta")
    L, Hdim = int(first_arr.shape[0]), int(first_arr.shape[1])
    print(f"Loaded {len(groups)} groups for {data_type} | layers={L}, H={Hdim}")
    print(f"[STATS] files={len(pts)} | usable_groups={len(groups)}")
    return groups, L, Hdim

def load_groups_per_group(data_dir: Path, data_type: str):
    """
    加载指定类型的数据，返回 groups: list[dict emo->[L,H]]
    Load data of specified type, return groups: list[dict emo->[L,H]]
    """
    pts = sorted(data_dir.glob("*.pt"))
    
    print(f"Loading {len(pts)} files for {data_type} emotion direction calculation...")
    
    # Group by skeleton_id and valence, collect all emotion data
    grouped_data = defaultdict(lambda: defaultdict(dict))
    
    for p in pts:
        try:
            rec = torch.load(p, map_location="cpu")
        except Exception as e:
            print(f"[LOAD-ERROR] {p.name}: {e}")
            continue
        
        H = rec.get("hidden_last_all_layers", {})
        if not H:
            print(f"[SKIP] {p.name}: no hidden_last_all_layers")
            continue
            
        # Extract skeleton_id and valence from filename
        filename = p.stem
        group_key = filename.split('__')[0] # problem_id
        _, emotion = rec['leakage'], rec['emotion']

        # Get emotion data from hidden_last_all_layers
        for cls, tensor in H.items():
            if cls in CLASSES:
                grouped_data[group_key][cls][emotion] = tensor.numpy().astype(np.float32)
    # Convert to groups format, keep only groups with all 6 emotions
    groups = []
    for group_key, emotions_dict in grouped_data.items():
        if all(cls in emotions_dict for cls in CLASSES):
            try:
                groups.append({
                    f"{group_key}_{emo}_{cls}": emotions_dict[cls][emo]
                    for cls in CLASSES for emo in EMOS6
                })
            except Exception as e:
                print(f"[ERROR] Failed to load groups: {group_key}: {e}")
                continue
        else:
            missing = [cls for cls in CLASSES if cls not in emotions_dict]
            print(f"[SKIP] {group_key}: missing emotions {missing}")
    
    if not groups:
        raise RuntimeError(f"No usable groups found in {data_dir}")
    
    # L = next(iter(groups))[CLASSES[0]].shape[0]
    # Hdim = next(iter(groups))[CLASSES[0]].shape[1]
    
    print(f"Loaded {len(groups)} groups for {data_type} | layers={_}, H={_}")
    return groups, _, _

def build_affective_bias_directions(groups, L, Hdim):

    leaked_centered = []
    nonleaked_centered = []
    for g in groups:
        leakage_mu = g["leaked"].mean(axis=0).astype(np.float32) # [N_leak, L, H] -> [L,H]
        nonleakage_mu = g["nonleaked"].mean(axis=0).astype(np.float32)  # [N_nonleak, L, H] -> [L,H]
        
        mu = np.stack([leakage_mu, nonleakage_mu], axis=0).mean(axis=0)
        leaked_centered.append((leakage_mu - mu).astype(np.float32))
        nonleaked_centered.append((nonleakage_mu - mu).astype(np.float32))
    
    leaked_centroid_per_group = np.stack(leaked_centered, axis=0).astype(np.float32)  # [|problem_id|, L,H]
    nonleaked_centroid_per_group = np.stack(nonleaked_centered, axis=0).astype(np.float32)  # [|problem_id|, L,H]
    
    leaked_centroid = leaked_centroid_per_group.mean(axis=0)  # [L,H]
    nonleaked_centroid = nonleaked_centroid_per_group.mean(axis=0)  # [L,H]

    # Normalize to get affective bias direction vectors
    # return centroid_per_group, L2_norm(centroid)  # [|problem_id|, L,H], [L,H]
    return leaked_centroid_per_group, nonleaked_centroid_per_group, L2_norm(leaked_centroid), L2_norm(nonleaked_centroid)

def build_emotion_directions_original(groups, L, Hdim):
    # Remove within-group mean
    centered = []
    for g in groups:
        mu = np.stack([g[cls] for cls in CLASSES], 0).mean(axis=0)  # [L,H]
        centered.append({cls: (g[cls] - mu).astype(np.float32) for cls in CLASSES})

    # Cross-group emotion centroids
    centroids = {cls: np.stack([cg[cls] for cg in centered], 0).mean(axis=0) for cls in CLASSES}  # cls->[L,H]

    # Remove global mean
    all_mean = np.stack(list(centroids.values()), 0).mean(axis=0)  # [L,H]

    # Normalize to get emotion direction vectors
    dirs = {}
    pre_norm = {}
    for cls in CLASSES:
        v = centroids[cls] - all_mean
        pre_norm[cls] = v.copy()
        n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12  # [L,1]
        dirs[cls] = (v / n).astype(np.float32)  # [L,H]
    return dirs, pre_norm


def build_emotion_directions_1(groups, L, Hdim):
    centered = [] # <- a1'
    for g in groups:
        keys = sorted(g.keys())
        mu = np.stack([g[k] for k in keys], axis=0).mean(axis=0)  # [L,H]
        centered.append({k: (g[k] - mu).astype(np.float32) for k in keys})

    leaked_group = []
    nonleaked_group = []
    for c in centered:
        for key, item in c.items():
            emotion, leakage  = key.split("_")
            if leakage == "leaked":
                leaked_group.append(item)
            elif leakage == "nonleaked":
                nonleaked_group.append(item)
    leaked_mean = np.stack(leaked_group, axis=0).mean(axis=0).astype(np.float32)
    nonleaked_mean = np.stack(nonleaked_group, axis=0).mean(axis=0).astype(np.float32)

    # 샘플(그룹)마다 leaked/nonleaked 전역 평균을 빼서 저장 → 이후 centroid는 이 텐서로 계산
    dirs_per_sample = []
    for c in centered:
        one = {}
        for key, item in c.items():
            _emotion, leakage = key.rsplit("_", 1)
            if leakage == "leaked":
                one[key] = L2_norm(item - leaked_mean)
            elif leakage == "nonleaked":
                one[key] = L2_norm(item - nonleaked_mean)
            else:
                raise ValueError(f"build_emotion_directions: unknown suffix in key {key!r}")
        dirs_per_sample.append(one)

    all_keys = sorted({k for cg in centered for k in cg})
    centroids = {}
    for k in all_keys:
        parts = [cg[k] for cg in centered if k in cg]
        if parts:
            centroids[k] = np.stack(parts, axis=0).mean(axis=0).astype(np.float32)
    
    if not centroids:
        raise RuntimeError("build_emotion_directions: no centroids (empty or inconsistent groups)")

    all_mean = np.stack(list(centroids.values()), axis=0).mean(axis=0)  # [L,H]
    
    dirs = {}
    for k, c in centroids.items():
        v = c - all_mean
        n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12  # [L,1]
        dirs[k] = (v / n).astype(np.float32)  # [L,H]
    return dirs, dirs_per_sample


def build_emotion_directions_2(groups, L, Hdim):
    """
    groups: list[dict]
        각 group은 (problem_id, emotion) 단위이며,
        CLASSES(leaked/nonleaked)를 키로 [L, H] tensor를 갖고,
        "_meta"에 {"problem_id": ..., "emotion": ...}을 담는다.

    Returns:
        dirs: dict[emotion, dict[cls, np.ndarray[L, H]]]  # emotion별 방향 벡터
        dirs_per_sample: list[dict]  # 그룹별 방향 벡터 (+ "_meta")
    """
    # 1) 그룹 내 centering (같은 problem_id + emotion 안에서 CLASSES 평균 제거)
    centered = []  # <- a1'
    for g in groups:
        mu = np.stack([g[cls] for cls in CLASSES], axis=0).mean(axis=0)  # [L, H]
        entry = {cls: (g[cls] - mu).astype(np.float32) for cls in CLASSES}
        entry["_meta"] = g["_meta"]
        centered.append(entry)
        
    # 4) emotion × CLASSES별 centroid (해당 emotion에 속한 그룹들의 평균)
    by_emotion = defaultdict(list)
    for c in centered:
        by_emotion[c["_meta"]["emotion"]].append(c)

    dirs = {}
    for emotion, emo_groups in by_emotion.items():
        centroids = {
            cls: np.stack([c[cls] for c in emo_groups], axis=0).mean(axis=0).astype(np.float32)
            for cls in CLASSES
        }

        dirs[emotion] = {}
        for cls, c in centroids.items():
            v = c
            n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12  # [L, 1]
            dirs[emotion][cls] = (v / n).astype(np.float32)  # [L, H]

    return dirs, centered 


def build_emotion_directions(groups, L, Hdim):
    emo_pairs = defaultdict(dict)

    for p_id, g in enumerate(groups):
        meta = g.get("_meta", {})
        emo = meta.get("emotion")
        problem_id = meta.get("problem_id", p_id)
        if p_id not in emo_pairs[emo]:
           emo_pairs[emo][p_id] = {is_leakage: g[is_leakage] for is_leakage in CLASSES} 
        
    emo_diff = {}
    emo_diff_per_sample = {}

    for emo, per_problem in emo_pairs.items():
        diffs = []

        for p_id in sorted(per_problem):
            pair = per_problem[p_id]
            leaked = pair["leaked"]
            nonleaked = pair["nonleaked"]

            if leaked is None or nonleaked is None:
                continue

            diff = (leaked - nonleaked).astype(np.float32)
            diffs.append(diff)

        if not diffs:
            continue

        emo_diff_per_sample[emo] = [L2_norm(diff) for diff in diffs]
        emo_diff[emo] = L2_norm(np.mean(np.stack(diffs, axis=0), axis=0, dtype=np.float32))

    if not emo_diff:
        raise RuntimeError("build_emotion_directions: no centroids (empty or inconsistent groups)")

    return emo_diff, emo_diff_per_sample


def compute_mlp_emotion_directions(mlp_dir, out_dir):
    """
    Compute MLP emotion direction vectors
    """
    print("\n=== Computing MLP Emotion Directions ===")
    
    groups, L, Hdim = load_groups(mlp_dir, "MLP")
    dirs, dirs_per_sample = build_emotion_directions(groups, L, Hdim)
    for emo in dirs: print(f"{emo} shape: {dirs[emo].shape} & sample counts: {len(dirs_per_sample[emo])} {dirs_per_sample[emo][0].shape}")
    # dirs, pre_norm = build_affective_bias_directions(groups, L, Hdim)
    # debug_directions(dirs, pre_norm, L, Hdim, label=f"MLP ({L} layers, H={Hdim})")
    
    # Save MLP emotion directions
    out_path = out_dir / f"{CLASS_TYPE}_directions_mlp.pt"
    torch.save({
        "dirs": dirs,
        "dirs_per_sample": dirs_per_sample,
        "layers": L, 
        "hidden": Hdim, 
        "classes": CLASSES,
        "type": "mlp"
    }, out_path)
    print(f"[✓] Saved MLP emotion directions to {out_path}")
    
    # Print verification
    print("MLP Directions:")
    for key in sorted(dirs.keys()):
        arr = dirs[key]
        print(f"  {key:>20s} | shape={arr.shape} | mean-norm={np.mean(np.linalg.norm(arr, axis=1)):.4f}")
        
    return True

def compute_attention_emotion_directions(attention_dir, out_dir):
    """
    Compute Attention emotion direction vectors
    """
    print("\n=== Computing Attention Emotion Directions ===")
    
    try:
        groups, L, Hdim = load_groups(attention_dir, "Attention")
        dirs, dirs_per_sample = build_emotion_directions(groups, L, Hdim)
        for emo in dirs:
            print(f"{emo} shape: {dirs[emo].shape} & sample counts: {len(dirs_per_sample[emo])} {dirs_per_sample[emo][0].shape}")
    
        # debug_directions(dirs, pre_norm, L, Hdim, label=f"Attention ({L} layers, H={Hdim})")

        # Save Attention emotion directions
        out_path = out_dir / f"{CLASS_TYPE}_directions_attention.pt"
        torch.save({
            "dirs": dirs, 
            "dirs_per_sample": dirs_per_sample,
            "layers": L, 
            "hidden": Hdim, 
            "classes": CLASSES,
            "type": "attention"
        }, out_path)
        print(f"[✓] Saved Attention emotion directions to {out_path}")
        
        # Print verification
        print("Attention Directions:")
        for key in sorted(dirs.keys()):
            arr = dirs[key]
            print(f"  {key:>20s} | shape={arr.shape} | mean-norm={np.mean(np.linalg.norm(arr, axis=1)):.4f}")
        return True
        
    except Exception as e:
        print(f"[ERROR] Failed to compute Attention emotion directions: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Compute emotion directions from residual activations.")
    parser.add_argument("--model_name", choices=MODEL_NAMES, default="Qwen2.5-7B")
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)

    model_dir = Path("residual_vectors") / args.model_name
    attention_dir = model_dir / "attention"
    mlp_dir = model_dir / "mlp"
    missing = [str(PROJECT_ROOT / directory / "*.pt")
               for directory in (mlp_dir, attention_dir) if not any(directory.glob("*.pt"))]
    if missing:
        parser.error("Missing residual activation files: " + ", ".join(missing))

    print(f"Computing MLP and attention emotion directions for {args.model_name}")
    mlp_success = compute_mlp_emotion_directions(mlp_dir, model_dir)
    attention_success = compute_attention_emotion_directions(attention_dir, model_dir)
    if not (mlp_success and attention_success):
        raise SystemExit("Emotion direction computation failed; see the error above.")
    print(f"All emotion directions saved to: {PROJECT_ROOT / model_dir}")
    print("- leakage_directions_mlp.pt")
    print("- leakage_directions_attention.pt")

if __name__ == "__main__":
    main()
