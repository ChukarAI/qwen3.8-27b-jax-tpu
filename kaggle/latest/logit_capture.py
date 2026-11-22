"""Host-only preservation and interpretation of one complete vocabulary vector."""
import hashlib
from pathlib import Path
import numpy as np


def capture_logits(path, values, query_ids=(248068, 27775)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = np.asarray(values)
    vector = raw.astype(np.float32).reshape(-1)
    payload = {"values_f32": vector, "original_shape": np.asarray(raw.shape),
               "original_dtype": np.asarray(str(raw.dtype))}
    if str(raw.dtype) == "bfloat16":
        payload["bf16_bits"] = raw.view(np.uint16)
    elif raw.dtype == np.float32:
        payload["f32_bits"] = raw.view(np.uint32)
    np.savez_compressed(path, **payload)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    result = {"file": path.name, "sha256": digest, "shape": list(raw.shape),
              "dtype": str(raw.dtype), "finite": bool(np.isfinite(vector).all())}
    if not result["finite"]:
        return result
    order = np.argsort(-vector, kind="stable")
    top = order[:2]
    result["top_ids"] = top.tolist()
    result["top_scores"] = vector[top].tolist()
    result["margin"] = float(vector[top[0]]-vector[top[1]])
    result["top1_ties"] = int(np.count_nonzero(vector == vector[top[0]]))
    result["queries"] = {}
    for token in query_ids:
        if 0 <= token < vector.size:
            score = vector[token]
            result["queries"][str(token)] = {"score": float(score),
                "rank_first": 1+int(np.count_nonzero(vector > score)),
                "rank_last": int(np.count_nonzero(vector >= score))}
    return result
