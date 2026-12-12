"""NVIDIA NIM access. The key is read (read-only) from OpenCode's credential table at call time; never printed or copied."""
import json, os, sqlite3, time, requests
BASE = "https://integrate.api.nvidia.com/v1"
MODEL = "z-ai/glm-5.3-flash"

def key():
    con = sqlite3.connect("file:" + os.path.expanduser("~/.local/share/opencode/opencode.db") + "?mode=ro", uri=True)
    v = con.execute("select value from credential where integration_id='nvidia' and active=1 order by time_updated desc limit 1").fetchone()[0]
    con.close()
    d = json.loads(v)
    return d["key"] if "key" in d else next(x for x in d.values() if isinstance(x, str) and x.startswith("nvapi-"))

def chat(messages, max_tokens=1000, model=MODEL, timeout=900, **kw):
    r = requests.post(BASE + "/chat/completions", headers={"Authorization": "Bearer " + key()},
                      json={"model": model, "messages": messages, "max_tokens": max_tokens, **kw}, timeout=timeout)
    return r

if __name__ == "__main__":
    t = time.time()
    r = chat([{"role": "user", "content": "1+1は？数字だけ答えて"}], max_tokens=300)
    print("status", r.status_code, f"{time.time()-t:.1f}s")
    j = r.json()
    if r.ok:
        m = j["choices"][0]["message"]; print("answer:", repr(m.get("content"))); print("usage:", j.get("usage"))
    else:
        print(json.dumps(j, ensure_ascii=False)[:500])
