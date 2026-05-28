import os, sys, pickle, time

print("=== 1. FAISS INDEX ===")
if os.path.exists("faiss_index.pkl"):
    size_mb = os.path.getsize("faiss_index.pkl") / 1024**2
    print(f"faiss_index.pkl: {size_mb:.1f} MB")
    t0 = time.time()
    with open("faiss_index.pkl","rb") as f:
        data = pickle.load(f)
    print(f"Loaded in {time.time()-t0:.1f}s")
    idx = data.get("index")
    texts = data.get("texts",[])
    print(f"Vectors: {idx.ntotal}")
    print(f"Texts: {len(texts)}")
    print(f"Embedding model stored: {data.get('embedding_model','unknown')}")
else:
    print("ERROR: faiss_index.pkl NOT FOUND")

print("\n=== 2. HF CACHE ===")
hf_home = os.path.expanduser("~/.cache/huggingface/hub")
if os.path.exists(hf_home):
    for d in sorted(os.listdir(hf_home)):
        p = os.path.join(hf_home, d)
        sz = sum(os.path.getsize(os.path.join(r,f)) for r,ds,fs in os.walk(p) for f in fs) / 1024**2
        print(f"  {d}: {sz:.0f} MB")
else:
    print("HF cache not found")
