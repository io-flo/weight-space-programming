"""Weight-space programming, tiny scale: the LLM writes the weights of a small ReLU MLP so that it computes a boolean function.
Net: h = relu(x @ W1 + b1); y = h @ W2 + b2; output bit = (y > 0.5). Scored on ALL 2^n inputs (exhaustive, no leakage)."""
import itertools, json, re
import numpy as np

def bits(n): return np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)

def _num(x, lo, k): return int("".join(str(int(b)) for b in x[lo:lo + k]), 2)

# name -> (n_in, hidden, n_out, description, f(x_row)->list of output bits)
TASKS = {
  "and3":      (3, 2, 1, "3つの入力がすべて1なら1、それ以外は0 (AND)", lambda x: [int(x.sum() == 3)]),
  "xor2":      (2, 2, 1, "2つの入力が異なれば1、同じなら0 (XOR)", lambda x: [int(x.sum() % 2)]),
  "parity3":   (3, 3, 1, "1の個数が奇数なら1、偶数なら0 (パリティ)", lambda x: [int(x.sum() % 2)]),
  "parity4":   (4, 4, 1, "1の個数が奇数なら1、偶数なら0 (パリティ)", lambda x: [int(x.sum() % 2)]),
  "majority5": (5, 5, 1, "5つの入力のうち3つ以上が1なら1 (多数決)", lambda x: [int(x.sum() >= 3)]),
  "gt2":       (4, 6, 1, "入力 x0x1 と x2x3 をそれぞれ2進数 (x0, x2 が上位ビット) とみて、前者が後者より大きければ1", lambda x: [int(_num(x, 0, 2) > _num(x, 2, 2))]),
  "add2":      (4, 8, 3, "x0x1 と x2x3 を2進数 (x0, x2 が上位ビット) とみて足し算した和 (0〜6) を3ビットの2進数で出力 (y0 が上位ビット)", lambda x: [int(c) for c in format(_num(x, 0, 2) + _num(x, 2, 2), "03b")]),
  "pop_mod3":  (5, 8, 1, "1の個数が0個または3個のとき1、それ以外（1, 2, 4, 5個）は0（個数を3で割った余りが0なら1）", lambda x: [int(x.sum() % 3 == 0)]),
  # ---- harder tier ----
  "parity6":   (6, 6, 1, "1の個数が奇数なら1、偶数なら0 (パリティ)", lambda x: [int(x.sum() % 2)]),
  "mult2":     (4, 8, 4, "x0x1 と x2x3 を2進数 (x0, x2 が上位ビット) とみて掛け算した積 (0〜9) を4ビットの2進数で出力 (y0 が上位ビット)", lambda x: [int(c) for c in format(_num(x, 0, 2) * _num(x, 2, 2), "04b")]),
  "add3":      (6, 12, 4, "x0x1x2 と x3x4x5 を3ビット2進数 (x0, x3 が上位ビット) とみて足し算した和 (0〜14) を4ビットの2進数で出力 (y0 が上位ビット)", lambda x: [int(c) for c in format(_num(x, 0, 3) + _num(x, 3, 3), "04b")]),
  "popcount6": (6, 10, 3, "6つの入力のうち1の個数 (0〜6) を3ビットの2進数で出力 (y0 が上位ビット)", lambda x: [int(c) for c in format(int(x.sum()), "03b")]),
  "gt3":       (6, 10, 1, "x0x1x2 と x3x4x5 を3ビット2進数 (x0, x3 が上位ビット) とみて、前者が後者より大きければ1", lambda x: [int(_num(x, 0, 3) > _num(x, 3, 3))]),
  "sort3b":    (6, 12, 6, "x0x1, x2x3, x4x5 を2ビット2進数 (各組の左が上位ビット) 3つとみて、小さい順に並べ替えて同じ形式 (6ビット) で出力", lambda x: [int(c) for v in sorted([_num(x, 0, 2), _num(x, 2, 2), _num(x, 4, 2)]) for c in format(v, "02b")]),
}

def truth(name):
    n, h, o, d, f = TASKS[name]
    X = bits(n); Y = np.array([f(x) for x in X], dtype=float)
    return X, Y

def shapes(name):
    n, h, o, *_ = TASKS[name]
    return {"W1": [n, h], "b1": [h], "W2": [h, o], "b2": [o]}

def n_params(name): return sum(int(np.prod(s)) for s in shapes(name).values())

def forward(W, X):
    return np.maximum(X @ W["W1"] + W["b1"], 0) @ W["W2"] + W["b2"]

def parse(text, name):
    """Extract the last JSON object with W1,b1,W2,b2 from text; validate shapes. Returns (weights|None, error|None)."""
    cands = re.findall(r"\{[^{}]*?(?:\[[^\]]*\][^{}]*?)*\}", text, flags=re.S)
    cands = [c for c in cands if "W1" in c and "W2" in c] or []
    if not cands:
        m = re.search(r"\{.*\}", text, flags=re.S)
        cands = [m[0]] if m else []
    if not cands: return None, "no JSON found"
    try: d = json.loads(cands[-1])
    except Exception as e: return None, f"bad JSON: {e}"
    W = {}
    for k, shp in shapes(name).items():
        if k not in d: return None, f"missing {k}"
        try: a = np.array(d[k], dtype=float)
        except Exception: return None, f"{k} not numeric"
        if list(a.shape) != shp: return None, f"{k} shape {list(a.shape)} != {shp}"
        W[k] = a
    return W, None

def score(W, name):
    """Returns (exact_all_correct: bool, fraction of output bits correct over all inputs)."""
    X, Y = truth(name)
    P = (forward(W, X) > 0.5).astype(float)
    return bool((P == Y).all()), float((P == Y).mean())

def prompt(name):
    n, h, o, d, f = TASKS[name]
    s = shapes(name)
    return f"""あなたは学習（勾配降下）を使わずに、小さなニューラルネットの重みを直接書きます。

ネットワーク（{n}入力 → 隠れ層{h}ユニット(ReLU) → {o}出力）:
  h = ReLU(x @ W1 + b1)        # x は長さ{n}の行ベクトル、各成分は0または1
  y = h @ W2 + b2
  出力ビット = 1 if y > 0.5 else 0

形状: W1 は {s['W1']}、b1 は {s['b1']}、W2 は {s['W2']}、b2 は {s['b2']}。

目標: {d}

{2**n}通りの入力すべてで正しい出力になる重みを書いてください。最後に、次の形式のJSONだけを1つ、コードブロックで出してください（数値のみ、W1は{n}行{h}列の2次元配列）:
{{"W1": [[...]], "b1": [...], "W2": [[...]], "b2": [...]}}"""

HARD = ["parity6", "mult2", "add3", "popcount6", "gt3", "sort3b"]
