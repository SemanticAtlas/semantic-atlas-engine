#!/usr/bin/env python3
"""Tiny random encoders and their reference embeddings, for the tests of crates/embed and npm/.

Writes crates/embed/tests/fixtures/:
  tiny-bert/{config.json,model.safetensors}         2-layer BERT (F16 weights, mean pooling)
  tiny-modernbert/{config.json,config-gelu.json,model.safetensors}
                                                    3-layer ModernBERT (BF16 weights, CLS pooling,
                                                    global and sliding-window layers, SiLU or GELU)
  reference.json                                    pooled, L2-normalised embeddings

The weights come from a fixed integer generator (splitmix64), so the files do not depend on the
NumPy version. The reference is an independent float64 implementation of the Hugging Face
`transformers` BertModel and ModernBertModel equations, written with NumPy only.

Usage: python3 -I scripts/make-tiny-models.py   (from the repository root; needs numpy)

Check of the reference equations on a real checkpoint (optional, nothing is written):
  python3 -I scripts/make-tiny-models.py --check <model dir> <ids.json> <reference.json> [count]
with the model directory holding config.json and model.safetensors (F32 or BF16), ids.json a list
of {"id", "ids"} and reference.json a file with {"results": [{"id", "embedding"}]}.
"""
import json
import math
import pathlib
import struct

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "crates" / "embed" / "tests" / "fixtures"

MASK64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def uniform(self, shape, scale: float) -> np.ndarray:
        n = int(np.prod(shape))
        # 53 random bits -> [0, 1) -> [-scale, scale)
        v = [(self.next() >> 11) / float(1 << 53) * 2.0 - 1.0 for _ in range(n)]
        return (np.array(v, dtype=np.float64) * scale).reshape(shape)


def to_f16(a: np.ndarray) -> tuple[bytes, np.ndarray]:
    h = a.astype(np.float32).astype(np.float16)
    return h.tobytes(), h.astype(np.float64)


def to_bf16(a: np.ndarray) -> tuple[bytes, np.ndarray]:
    bits = a.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)  # nearest even
    back = (rounded.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return rounded.tobytes(), back.reshape(a.shape)


def write_safetensors(path: pathlib.Path, tensors: dict, dtype: str):
    """tensors: name -> float64 array. Returns name -> array rounded to the stored dtype."""
    conv = to_f16 if dtype == "F16" else to_bf16
    header, blobs, stored, offset = {}, [], {}, 0
    for name in sorted(tensors):
        raw, back = conv(tensors[name])
        stored[name] = back.reshape(tensors[name].shape)
        header[name] = {"dtype": dtype, "shape": list(tensors[name].shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":"), sort_keys=True)
    text += " " * ((8 - len(text) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text.encode() + b"".join(blobs))
    return stored


def layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps) * w
    return y + b if b is not None else y


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


_erf = np.vectorize(math.erf)


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def silu(x):
    return x / (1.0 + np.exp(-x))


def l2(v):
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- BERT ----

BERT_CONFIG = {
    "architectures": ["BertModel"],
    "model_type": "bert",
    "vocab_size": 50,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "hidden_act": "gelu",
    "max_position_embeddings": 24,
    "type_vocab_size": 2,
    "layer_norm_eps": 1e-12,
    "pad_token_id": 0,
}


def bert_weights(rng):
    c = BERT_CONFIG
    h, i = c["hidden_size"], c["intermediate_size"]
    t = {
        "embeddings.word_embeddings.weight": rng.uniform((c["vocab_size"], h), 1.0),
        "embeddings.position_embeddings.weight": rng.uniform((c["max_position_embeddings"], h), 0.5),
        "embeddings.token_type_embeddings.weight": rng.uniform((c["type_vocab_size"], h), 0.5),
        "embeddings.LayerNorm.weight": 1.0 + rng.uniform((h,), 0.2),
        "embeddings.LayerNorm.bias": rng.uniform((h,), 0.1),
    }
    for l in range(c["num_hidden_layers"]):
        p = f"encoder.layer.{l}"
        for name, (o, k) in {
            "attention.self.query": (h, h),
            "attention.self.key": (h, h),
            "attention.self.value": (h, h),
            "attention.output.dense": (h, h),
            "intermediate.dense": (i, h),
            "output.dense": (h, i),
        }.items():
            t[f"{p}.{name}.weight"] = rng.uniform((o, k), 1.0 / math.sqrt(k) * 1.7)
            t[f"{p}.{name}.bias"] = rng.uniform((o,), 0.1)
        for ln in ("attention.output.LayerNorm", "output.LayerNorm"):
            t[f"{p}.{ln}.weight"] = 1.0 + rng.uniform((h,), 0.2)
            t[f"{p}.{ln}.bias"] = rng.uniform((h,), 0.1)
    return t


def bert_forward(w, ids, c=BERT_CONFIG):
    nh = c["num_attention_heads"]
    d = c["hidden_size"] // nh
    eps = c["layer_norm_eps"]
    seq = len(ids)
    x = w["embeddings.word_embeddings.weight"][ids] + w["embeddings.position_embeddings.weight"][:seq]
    x = x + w["embeddings.token_type_embeddings.weight"][0]
    x = layer_norm(x, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"], eps)
    lin = lambda p, v: v @ w[p + ".weight"].T + w[p + ".bias"]
    for l in range(c["num_hidden_layers"]):
        p = f"encoder.layer.{l}"
        split = lambda v: v.reshape(seq, nh, d).transpose(1, 0, 2)
        q, k, v = (split(lin(f"{p}.attention.self.{n}", x)) for n in ("query", "key", "value"))
        att = softmax(q @ k.transpose(0, 2, 1) / math.sqrt(d))
        ctx = (att @ v).transpose(1, 0, 2).reshape(seq, nh * d)
        a = layer_norm(lin(f"{p}.attention.output.dense", ctx) + x, w[f"{p}.attention.output.LayerNorm.weight"],
                       w[f"{p}.attention.output.LayerNorm.bias"], eps)
        m = gelu(lin(f"{p}.intermediate.dense", a))
        x = layer_norm(lin(f"{p}.output.dense", m) + a, w[f"{p}.output.LayerNorm.weight"],
                       w[f"{p}.output.LayerNorm.bias"], eps)
    return l2(x.mean(0))


# ---------------------------------------------------------- ModernBERT ----

MB_CONFIG = {
    "architectures": ["ModernBertModel"],
    "model_type": "modernbert",
    "vocab_size": 50,
    "hidden_size": 32,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "hidden_activation": "silu",
    "max_position_embeddings": 64,
    "global_attn_every_n_layers": 2,
    "local_attention": 4,
    "global_rope_theta": 160000.0,
    "local_rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "norm_bias": False,
    "attention_bias": False,
    "mlp_bias": False,
    "classifier_pooling": "cls",
}


def mb_weights(rng):
    c = MB_CONFIG
    h, i = c["hidden_size"], c["intermediate_size"]
    t = {
        "embeddings.tok_embeddings.weight": rng.uniform((c["vocab_size"], h), 1.0),
        "embeddings.norm.weight": 1.0 + rng.uniform((h,), 0.2),
        "final_norm.weight": 1.0 + rng.uniform((h,), 0.2),
    }
    for l in range(c["num_hidden_layers"]):
        p = f"layers.{l}"
        if l > 0:
            t[f"{p}.attn_norm.weight"] = 1.0 + rng.uniform((h,), 0.2)
        t[f"{p}.mlp_norm.weight"] = 1.0 + rng.uniform((h,), 0.2)
        t[f"{p}.attn.Wqkv.weight"] = rng.uniform((3 * h, h), 1.0 / math.sqrt(h) * 1.7)
        t[f"{p}.attn.Wo.weight"] = rng.uniform((h, h), 1.0 / math.sqrt(h) * 1.7)
        t[f"{p}.mlp.Wi.weight"] = rng.uniform((2 * i, h), 1.0 / math.sqrt(h) * 1.7)
        t[f"{p}.mlp.Wo.weight"] = rng.uniform((h, i), 1.0 / math.sqrt(i) * 1.7)
    return t


def rope(x, theta):
    # x: (heads, seq, d); rotate_half convention of transformers
    seq, d = x.shape[1], x.shape[2]
    inv = 1.0 / theta ** (np.arange(0, d, 2, dtype=np.float64) / d)
    freqs = np.arange(seq, dtype=np.float64)[:, None] * inv[None, :]
    emb = np.concatenate([freqs, freqs], -1)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return x * np.cos(emb) + np.concatenate([-x2, x1], -1) * np.sin(emb)


def mb_forward(w, ids, activation, c=MB_CONFIG):
    nh = c["num_attention_heads"]
    d = c["hidden_size"] // nh
    eps = c["norm_eps"]
    seq = len(ids)
    act = silu if activation == "silu" else gelu
    x = layer_norm(w["embeddings.tok_embeddings.weight"][ids], w["embeddings.norm.weight"], None, eps)
    half = c["local_attention"] // 2
    pos = np.arange(seq)
    window = np.where(np.abs(pos[:, None] - pos[None, :]) <= half, 0.0, -np.inf)
    for l in range(c["num_hidden_layers"]):
        p = f"layers.{l}"
        local = l % c["global_attn_every_n_layers"] != 0
        hn = x if l == 0 else layer_norm(x, w[f"{p}.attn_norm.weight"], None, eps)
        qkv = (hn @ w[f"{p}.attn.Wqkv.weight"].T).reshape(seq, 3, nh, d).transpose(1, 2, 0, 3)
        theta = c["local_rope_theta"] if local else c["global_rope_theta"]
        q, k, v = rope(qkv[0], theta), rope(qkv[1], theta), qkv[2]
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(d)
        if local:
            scores = scores + window
        ctx = (softmax(scores) @ v).transpose(1, 0, 2).reshape(seq, nh * d)
        x = x + ctx @ w[f"{p}.attn.Wo.weight"].T
        m = layer_norm(x, w[f"{p}.mlp_norm.weight"], None, eps) @ w[f"{p}.mlp.Wi.weight"].T
        inp, gate = m[:, : c["intermediate_size"]], m[:, c["intermediate_size"]:]
        x = x + (act(inp) * gate) @ w[f"{p}.mlp.Wo.weight"].T
    x = layer_norm(x, w["final_norm.weight"], None, eps)
    return l2(x[0])


def cases(rng, vocab, max_len):
    lengths = [1, 2, 3, 5, 8, 13, max_len]
    return [[int(rng.next() % vocab) for _ in range(n)] for n in lengths]


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def read_safetensors(path: pathlib.Path) -> dict:
    data = path.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = data[8 + n + a:8 + n + b]
        if info["dtype"] == "F32":
            v = np.frombuffer(raw, dtype=np.float32)
        elif info["dtype"] == "F16":
            v = np.frombuffer(raw, dtype=np.float16)
        elif info["dtype"] == "BF16":
            v = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            continue
        out[name] = v.astype(np.float64).reshape(info["shape"])
    return out


def check(model_dir: str, ids_path: str, ref_path: str, count: int):
    model_dir = pathlib.Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    w = read_safetensors(model_dir / "model.safetensors")
    for prefix in ("model.", "bert."):
        w = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in w.items()}
    ref = {r["id"]: r["embedding"] for r in json.loads(pathlib.Path(ref_path).read_text())["results"]}
    items = json.loads(pathlib.Path(ids_path).read_text())[:count]
    worst = 1.0
    for it in items:
        if config["model_type"] == "bert":
            v = bert_forward(w, it["ids"], config)
        else:
            v = mb_forward(w, it["ids"], config.get("hidden_activation", "gelu"), config)
        r = np.array(ref[it["id"]])
        cos = float(v @ r / np.linalg.norm(r))
        worst = min(worst, cos)
        print(f"{it['id']}: {len(it['ids'])} tokens, cosine {cos:.9f}")
    print(f"min cosine {worst:.9f}")


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        check(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 6)
        return
    rng = SplitMix64(0x5A7A_5E3D)
    reference = {"note": "Generated by scripts/make-tiny-models.py (float64 NumPy reference).", "models": {}}

    bert_dir = OUT / "tiny-bert"
    bert_dir.mkdir(parents=True, exist_ok=True)
    dump(bert_dir / "config.json", BERT_CONFIG)
    bw = write_safetensors(bert_dir / "model.safetensors", bert_weights(rng), "F16")
    bert_cases = cases(rng, BERT_CONFIG["vocab_size"], BERT_CONFIG["max_position_embeddings"])
    reference["models"]["tiny-bert"] = {
        "dir": "tiny-bert", "config": "config.json", "pooling": "mean", "maxTokens": BERT_CONFIG["max_position_embeddings"],
        "cases": [{"ids": ids, "embedding": [round(float(v), 10) for v in bert_forward(bw, ids)]} for ids in bert_cases],
    }

    mb_dir = OUT / "tiny-modernbert"
    mb_dir.mkdir(parents=True, exist_ok=True)
    dump(mb_dir / "config.json", MB_CONFIG)
    dump(mb_dir / "config-gelu.json", dict(MB_CONFIG, hidden_activation="gelu"))
    mw = write_safetensors(mb_dir / "model.safetensors", mb_weights(rng), "BF16")
    mb_cases = cases(rng, MB_CONFIG["vocab_size"], 20)
    for key, config, act in (("tiny-modernbert", "config.json", "silu"), ("tiny-modernbert-gelu", "config-gelu.json", "gelu")):
        reference["models"][key] = {
            "dir": "tiny-modernbert", "config": config, "pooling": "cls", "maxTokens": MB_CONFIG["max_position_embeddings"],
            "cases": [{"ids": ids, "embedding": [round(float(v), 10) for v in mb_forward(mw, ids, act)]} for ids in mb_cases],
        }
    dump(OUT / "reference.json", reference)
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(f"{p.relative_to(ROOT)}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
