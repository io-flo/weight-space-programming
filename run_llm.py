# Ask a model (Fireworks) to write weights for each task K times; score exhaustively. Usage: run_llm.py [K] [model_id]
import json, os, re, sys, time, requests
from concurrent.futures import ThreadPoolExecutor
import wsp
K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
MODEL = sys.argv[2] if len(sys.argv) > 2 else "accounts/fireworks/models/glm-5p3-flash"
KEY = re.sub(r"\x1b\[[0-9;]*[A-Za-z~]", "", open(os.path.expanduser("~/.config/fireworks/api_key")).read()).strip()
OUT = f"out_{MODEL.split('/')[-1]}"; os.makedirs(OUT, exist_ok=True)

def call(name, k):
    path = f"{OUT}/{name}_{k}.json"
    if os.path.exists(path): return json.load(open(path))
    txt, usage = "", None
    for _ in range(3):
        try:
            r = requests.post("https://api.fireworks.ai/inference/v1/chat/completions", headers={"Authorization": "Bearer " + KEY},
                json={"model": MODEL, "max_tokens": int(os.environ.get("MAXTOK", 16000)), "messages": [{"role": "user", "content": wsp.prompt(name)}]}, timeout=600)
            if r.ok:
                j = r.json(); txt = j["choices"][0]["message"].get("content") or ""; usage = j.get("usage"); break
        except Exception as e: time.sleep(2)
    W, err = wsp.parse(txt, name)
    exact, frac = wsp.score(W, name) if W else (False, 0.0)
    res = {"task": name, "k": k, "exact": exact, "frac": frac, "err": err, "usage": usage, "text": txt}
    json.dump(res, open(path, "w"), ensure_ascii=False); return res

if __name__ == "__main__":
    jobs = [(n, k) for n in wsp.TASKS for k in range(K)]
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(lambda j: call(*j), jobs))
    print(f"model: {MODEL}   K={K}")
    print(f"{'task':10s} {'params':>6s} {'exact':>7s} {'bit-acc':>8s}  errors")
    for n in wsp.TASKS:
        rs = [r for r in res if r["task"] == n]
        errs = sorted({r["err"] for r in rs if r["err"]})
        print(f"{n:10s} {wsp.n_params(n):6d} {sum(r['exact'] for r in rs)}/{len(rs):<5d} {sum(r['frac'] for r in rs)/len(rs):8.3f}  {'; '.join(errs)[:70]}")
    tot = [r["usage"]["completion_tokens"] for r in res if r["usage"]]
    print("avg completion tokens:", int(sum(tot) / max(1, len(tot))))
