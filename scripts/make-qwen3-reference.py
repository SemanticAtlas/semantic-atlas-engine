#!/usr/bin/env python3
"""Spike S5. Reference embeddings of Qwen3-Embedding-0.6B (official safetensors, float32, transformers),
last-token pooling as in the model card. Writes ids and vectors to argv[2].

Usage: python3 scripts/make-qwen3-reference.py <dir with the official safetensors, config and tokenizer
at Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3> crates/embed/tests/fixtures/qwen3/reference.json
(needs torch and transformers >= 4.51)."""
import json, sys, torch
from transformers import AutoModel, AutoTokenizer
d = sys.argv[1]
TASK = "Given a web search query, retrieve relevant passages that answer the query"
texts = [
    ("q-en", f"Instruct: {TASK}\nQuery:What is the capital of France?"),
    ("q-fr", f"Instruct: {TASK}\nQuery:Comment fonctionne la photosynthèse ?"),
    ("en-1", "The capital of France is Paris."),
    ("en-2", "Photosynthesis converts light energy into chemical energy stored in glucose."),
    ("en-3", "The trumpet is a brass instrument commonly used in classical and jazz ensembles."),
    ("en-4", "A short note."),
    ("fr-1", "La capitale de la France est Paris."),
    ("fr-2", "La photosynthèse transforme l'énergie lumineuse en énergie chimique."),
    ("fr-3", "Le saxophone est un instrument à vent de la famille des bois, inventé par Adolphe Sax."),
    ("fr-4", "Théorème de Pythagore : dans un triangle rectangle, le carré de l'hypoténuse est égal à la somme des carrés des deux autres côtés."),
    ("mixed", "Obsidian notes: [[Jazz]] #music — bebop, swing & modal 🎷 (1959)"),
    ("long", " ".join(["La Révolution française est une période de bouleversements politiques et sociaux en France et dans ses colonies, ainsi qu'en Europe, à la fin du XVIIIe siècle."] * 12)),
]
tok = AutoTokenizer.from_pretrained(d)
model = AutoModel.from_pretrained(d, torch_dtype=torch.float32).eval()
out = []
with torch.no_grad():
    for id_, text in texts:
        enc = tok(text, return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        assert ids[-1] == 151643, "the tokenizer appends <|endoftext|>"
        h = model(**enc).last_hidden_state[0, -1]
        v = torch.nn.functional.normalize(h, dim=0)
        out.append({"id": id_, "text": text, "ids": ids, "embedding": [round(float(x), 7) for x in v]})
json.dump({"model": "Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 (safetensors, float32, transformers %s, torch %s)" % (__import__("transformers").__version__, torch.__version__), "pooling": "last token", "items": out}, open(sys.argv[2], "w"))
print(len(out), "items;", [len(o["ids"]) for o in out])
