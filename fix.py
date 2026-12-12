"""'Fix' level: plant a bug (one or more perturbed weights) in a known-correct net; the model must repair it.
Reference nets = earlier verified-exact GLM outputs. Scored exhaustively. Usage: fix.py [bugs_per_task] [n_planted] [tasks,comma]"""
import glob, json, os, sys, time, random
import numpy as np, requests
from concurrent.futures import ThreadPoolExecutor
import wsp, nim

BUGS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
NPL = int(sys.argv[2]) if len(sys.argv) > 2 else 1
NAMES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["and3","xor2","parity3","parity4","majority5","gt2","add2","pop_mod3","mult2","gt3"]
MAXTOK = int(os.environ.get("MAXTOK", 32000))
OUT = f"out_fix_nim_{NPL}bug"; os.makedirs(OUT, exist_ok=True)

def reference(name):
    for p in sorted(glob.glob(f"out_glm-5p3-flash/{name}_*.json")):
        r = json.load(open(p))
        if r["exact"]:
            W, _ = wsp.parse(r["text"], name)
            if W is not None and wsp.score(W, name)[0]: return W
    return None

def plant(W, name, seed, n):
    rng = random.Random(f"{name}-{seed}-{n}")
    flat = [(k, idx) for k in W for idx in np.ndindex(*W[k].shape)]
    for _ in range(200):
        B = {k: v.copy() for k, v in W.items()}
        for k, idx in rng.sample(flat, n): B[k][idx] += rng.choice([-2, -1, 1, 2])
        if not wsp.score(B, name)[0]: return B
    return None

def fmt(W): return json.dumps({k: v.tolist() for k, v in W.items()})

def make_prompt(name, B):
    n, h, o, d, f = wsp.TASKS[name]; s = wsp.shapes(name)
    return f"""次の小さなニューラルネットの重みにバグがあります。仕様どおりに動くように直してください。

ネットワーク（{n}入力 → 隠れ層{h}ユニット(ReLU) → {o}出力）:
  h = ReLU(x @ W1 + b1)        # x は長さ{n}の行ベクトル、各成分は0または1
  y = h @ W2 + b2
  出力ビット = 1 if y > 0.5 else 0

仕様: {d}

現在の重み（バグあり。{2**n}通りの入力のうち一部で出力が間違う）:
{fmt(B)}

変更する箇所はできるだけ少なくしてください。直した重み全体を、同じ形式のJSONだけ1つ、コードブロックで最後に出してください。"""

def run(job):
    name, seed = job
    path = f"{OUT}/{name}_{seed}.json"
    if os.path.exists(path): return json.load(open(path))
    ref = reference(name); B = plant(ref, name, seed, NPL)
    txt, usage, t0 = "", None, time.time()
    empties = 0
    for attempt in range(5):
        try:
            r = nim.chat([{"role": "user", "content": make_prompt(name, B)}], max_tokens=MAXTOK, timeout=1800)
            if r.ok:
                j = r.json(); txt = j["choices"][0]["message"].get("content") or ""; usage = j.get("usage")
                if txt.strip(): break          # empty final content (seen on NIM): retry
                empties = locals().get("empties", 0) + 1
            if r.status_code == 429: time.sleep(20 * (attempt + 1))
        except Exception: time.sleep(5)
    W, err = wsp.parse(txt, name)
    exact, frac = wsp.score(W, name) if W else (False, 0.0)
    edits = int(sum((W[k] != B[k]).sum() for k in B)) if W else None
    _, frac_before = wsp.score(B, name)
    res = {"task": name, "seed": seed, "planted": NPL, "exact": exact, "frac": frac, "frac_before": frac_before, "edits": edits,
           "err": err, "empty_retries": empties, "usage": usage, "secs": round(time.time() - t0), "text": txt}
    json.dump(res, open(path, "w"), ensure_ascii=False); return res

if __name__ == "__main__":
    jobs = [(n, s) for n in NAMES for s in range(BUGS)]
    with ThreadPoolExecutor(6) as ex: res = list(ex.map(run, jobs))
    print(f"fix level, {NPL} planted bug(s), model {nim.MODEL} via NIM")
    print(f"{'task':10s} {'fixed':>6s} {'bit-acc before->after':>22s} {'edits(avg)':>11s}  errors")
    for n in NAMES:
        rs = [r for r in res if r["task"] == n]; ed = [r["edits"] for r in rs if r["edits"] is not None]
        print(f"{n:10s} {sum(r['exact'] for r in rs)}/{len(rs):<4d} {sum(r['frac_before'] for r in rs)/len(rs):10.3f} -> {sum(r['frac'] for r in rs)/len(rs):.3f} {sum(ed)/max(1,len(ed)):11.1f}  {'; '.join(sorted({r['err'] for r in rs if r['err']}))[:50]}")
    ok = [r for r in res if r["exact"]]
    print(f"TOTAL fixed {len(ok)}/{len(res)};  of fixed, minimal edit (<= planted): {sum(r['edits'] <= r['planted'] for r in ok)}/{len(ok)}")
    print("avg completion tokens:", int(sum(r['usage']['completion_tokens'] for r in res if r['usage']) / max(1, len(res))))
