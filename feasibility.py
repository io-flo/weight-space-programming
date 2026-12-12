# Check each task is solvable with its architecture, by random-restart gradient descent (numpy, Adam). Proof of solvability only.
import numpy as np, wsp, sys
def train(name, seed, steps=20000):
    rng = np.random.default_rng(seed); X, Y = wsp.truth(name); sh = wsp.shapes(name)
    P = {k: rng.normal(0, 1, v) * (0.8 if k[0] == "W" else 0.1) for k, v in sh.items()}
    m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(v) for k, v in P.items()}
    for t in range(1, steps + 1):
        z = X @ P["W1"] + P["b1"]; h = np.maximum(z, 0); y = h @ P["W2"] + P["b2"]
        dy = 2 * (y - Y) / len(X); g = {"W2": h.T @ dy, "b2": dy.sum(0)}
        dh = dy @ P["W2"].T * (z > 0); g["W1"] = X.T @ dh; g["b1"] = dh.sum(0)
        for k in P:
            m[k] = .9 * m[k] + .1 * g[k]; v2[k] = .999 * v2[k] + .001 * g[k] ** 2
            P[k] -= 0.02 * (m[k] / (1 - .9 ** t)) / (np.sqrt(v2[k] / (1 - .999 ** t)) + 1e-8)
        if t % 500 == 0 and wsp.score(P, name)[0]: return P
    return None
if __name__ == "__main__":
    for name in (sys.argv[1:] or wsp.TASKS):
        for seed in range(30):
            P = train(name, seed)
            if P: print(f"{name:10s} solvable (seed {seed}, params {wsp.n_params(name)})"); break
        else: print(f"{name:10s} NOT found in 30 restarts (params {wsp.n_params(name)})")
