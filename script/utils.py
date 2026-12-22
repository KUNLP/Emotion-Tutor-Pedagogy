import json
import numpy as np


def read_jsonl(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def L2_norm(vector):
    # vector: [L,H] 
    n = np.linalg.norm(vector, axis=1, keepdims=True) + 1e-12  # [L,1]
    return (vector / n).astype(np.float32)  # [L,H]   
