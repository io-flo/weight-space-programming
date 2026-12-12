# Explicit constructions proving solvability of functions of s = sum(x): hidden unit k = relu(s - k), k = 0..H-1.
import numpy as np, wsp
def from_sum_function(name):
    n, H, o, *_ = wsp.TASKS[name]; X, Y = wsp.truth(name)
    vals = {int(x.sum()): Y[i] for i, x in enumerate(X)}          # target per s = 0..n
    W1 = np.ones((n, H)); b1 = -np.arange(H, dtype=float)
    # slopes: value at s = b2 + sum_k c_k relu(s-k); solve c from successive differences
    c = np.zeros((H, o)); prev_slope = np.zeros(o)
    for k in range(min(H, n)):
        slope = vals[k + 1] - vals[k]; c[k] = slope - prev_slope; prev_slope = slope
    return {"W1": W1, "b1": b1, "W2": c, "b2": vals[0].copy()}
for name in ["parity6", "popcount6"]:
    W = from_sum_function(name); print(name, "reference exact:", wsp.score(W, name)[0], " hidden used:", wsp.TASKS[name][1])
