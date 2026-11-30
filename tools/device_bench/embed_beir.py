"""Embed BEIR corpora with all-MiniLM-L6-v2 (ONNX) into the raw float32 files
the device benchmark reads.

    pip install numpy onnxruntime tokenizers huggingface_hub pyarrow
    python tools/device_bench/embed_beir.py scifact fiqa

Writes <dataset>.corpus.f32 and <dataset>.queries.f32 (N x 384, float32,
L2-normalised) into ./bench-data, or the directory named by EVDB_BENCH_DATA.
The model and corpora are downloaded from the Hugging Face Hub into a cache
inside that directory.
"""
import sys, gzip, json, os, time
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

OUT = os.environ.get("EVDB_BENCH_DATA", os.path.join(os.getcwd(), "bench-data"))
CACHE = os.path.join(OUT, "hf_cache")
os.makedirs(CACHE, exist_ok=True)
M = "sentence-transformers/all-MiniLM-L6-v2"
tok = Tokenizer.from_file(hf_hub_download(M, "tokenizer.json", cache_dir=CACHE))
tok.enable_truncation(256); tok.enable_padding()
so = ort.SessionOptions(); so.intra_op_num_threads = 8
sess = ort.InferenceSession(hf_hub_download(M, "onnx/model.onnx", cache_dir=CACHE), so, providers=["CPUExecutionProvider"])
names = [i.name for i in sess.get_inputs()]

def embed(texts, bs=64):
    order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), 384), np.float32); t0 = time.time()
    for s in range(0, len(texts), bs):
        idx = order[s:s+bs]; enc = tok.encode_batch([texts[i] for i in idx])
        ids = np.array([e.ids for e in enc], np.int64); mask = np.array([e.attention_mask for e in enc], np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names: feed["token_type_ids"] = np.zeros_like(ids)
        h = sess.run(None, feed)[0]; m = mask[..., None].astype(np.float32)
        v = (h * m).sum(1) / m.sum(1); v /= np.linalg.norm(v, axis=1, keepdims=True); out[idx] = v
        if (s // bs) % 50 == 0: print(f"  {s}/{len(texts)} {time.time()-t0:.0f}s", flush=True)
    return out

def load(ds, name):
    import pyarrow.parquet as pq
    p = hf_hub_download(f"BeIR/{ds}", f"{name}/{name}-00000-of-00001.parquet", repo_type="dataset", cache_dir=CACHE)
    return pq.read_table(p).to_pylist()

for ds in sys.argv[1:]:
    if os.path.exists(f"{OUT}/{ds}.queries.f32"): print(ds, "done already"); continue
    corpus = load(ds, "corpus"); queries = load(ds, "queries")
    print(ds, len(corpus), "docs", len(queries), "queries", flush=True)
    embed([((d.get("title") or "") + " " + d["text"]).strip() for d in corpus]).tofile(f"{OUT}/{ds}.corpus.f32")
    embed([q["text"] for q in queries]).tofile(f"{OUT}/{ds}.queries.f32")
    print(ds, "written", flush=True)
