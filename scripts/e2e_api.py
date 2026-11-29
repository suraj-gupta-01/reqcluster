"""End-to-end API test: a real server, every endpoint, every export, plus accuracy and latency.

    uv run python scripts/e2e_api.py                       # fast sets, mock LLM
    uv run python scripts/e2e_api.py --llm                 # + enrichment and LLM topics (Ollama)
    uv run python scripts/e2e_api.py --datasets aerospace,multidomain --url http://127.0.0.1:8000

Starts its own server in a temporary REQCLUSTER_HOME unless --url is given, so real sessions are
never touched. Prints PASS/FAIL per check and a per-dataset table (ARI, k, noise, step latency);
writes a JSON report; exits 1 on any failure.
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
FAST = ["aerospace", "sample", "uav_fms_phase2_audit", "adversarial", "multidomain"]
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}", flush=True)
    if not ok:
        FAILS.append(f"{name}: {detail}")
    return ok


class Api:
    def __init__(self, base: str):
        self.c = httpx.Client(base_url=base.rstrip("/") + "/api", timeout=600)
        self.ms: dict[str, float] = {}

    def __call__(self, method, path, step=None, expect=200, **kw):
        t = time.perf_counter()
        r = self.c.request(method, path, **kw)
        if step:
            self.ms[step] = self.ms.get(step, 0) + (time.perf_counter() - t) * 1000
        if r.status_code != expect:
            raise AssertionError(f"{method} {path} -> {r.status_code} {r.text[:200]}")
        return r

    def job(self, r, step, limit=1800):
        """Wait for a 202 job; adds the wall time to `step`."""
        t, j = time.perf_counter(), r.json()
        while j["status"] in ("queued", "running"):
            if time.perf_counter() - t > limit:
                raise AssertionError(f"{step}: job {j['id']} still {j['status']} after {limit}s")
            time.sleep(0.25)
            j = self.c.get(f"/jobs/{j['id']}").json()
        self.ms[step] = self.ms.get(step, 0) + (time.perf_counter() - t) * 1000
        if j["status"] != "succeeded":
            raise AssertionError(f"{step}: job {j['status']}: {j.get('error')}")
        return j


def start_server(port: int, llm: bool):
    home = tempfile.mkdtemp(prefix="reqcluster-e2e-")
    env = {**os.environ, "REQCLUSTER_HOME": home, "REQCLUSTER_PORT": str(port),
           "REQCLUSTER_HOST": "127.0.0.1", "REQCLUSTER_EMBEDDING_DEVICE": "cpu",
           "REQCLUSTER_LLM_PROVIDER": "auto" if llm else "mock", "REQCLUSTER_API_KEY": ""}
    env.pop("DATABASE_URL", None)
    log = open(Path(home) / "server.log", "w")  # noqa: SIM115 - lives as long as the server
    p = subprocess.Popen([sys.executable, "-c", "from reqcluster.app import main; main()"],
                         env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(240):
        try:
            httpx.get(url + "/api/llm", timeout=1)
            return p, url, home
        except httpx.HTTPError:
            if p.poll() is not None:
                raise RuntimeError(f"server exited; see {home}/server.log") from None
            time.sleep(0.5)
    p.terminate()
    raise RuntimeError(f"server did not start; see {home}/server.log")


def all_requirements(api, sid):
    rows, page = [], 1
    while True:
        r = api("GET", f"/sessions/{sid}/requirements", params={"page": page, "page_size": 1000})
        rows += r.json()
        if len(rows) >= int(r.headers["X-Total-Count"]):
            return rows
        page += 1


def validate_export(fmt, body: bytes, n: int) -> str:
    if fmt in ("reqif", "sysml"):
        ET.fromstring(body)
    elif fmt == "jama":
        json.loads(body)
    elif fmt == "csv":
        got = len(list(csv.DictReader(io.StringIO(body.decode("utf-8-sig")))))
        if got != n:
            return f"{got} rows, expected {n}"
    elif fmt == "pdf" and not body.startswith(b"%PDF"):
        return "not a PDF"
    return "" if body else "empty"


def run_dataset(api, ds, llm):
    name = lambda s: f"{ds}/{s}"  # noqa: E731
    f = ROOT / "data" / f"{ds}_requirements.csv"
    gold = pd.read_csv(f, keep_default_na=False).set_index("id")["module"].astype(str)
    out = {"ds": ds}

    up = api("POST", "/sessions", "upload", files={"file": (f.name, f.read_bytes())}).json()
    sid, n = up["session"]["id"], up["session"]["total_requirements"]
    check(name("upload"), n > 0, str(up))

    api.job(api("POST", f"/sessions/{sid}/cluster", "cluster", json={}, expect=202), "cluster")
    reqs = all_requirements(api, sid)
    lab = pd.Series({r["req_id"]: (r["cluster_id"] if r["cluster_id"] is not None else -1) for r in reqs})
    common = lab.index.intersection(gold.index)
    out.update(n=n, ari=round(adjusted_rand_score(gold[common], lab[common]), 4),
               k=int(lab[lab >= 0].nunique()), noise=round(float((lab < 0).mean()), 3))
    check(name("every row assigned"), len(reqs) == n and lab.notna().all())

    clusters = api("GET", f"/sessions/{sid}/clusters", "read").json()
    check(name("clusters"), len(clusters) == out["k"] and all(c["label"] for c in clusters))
    api("GET", f"/sessions/{sid}/clusters/{clusters[0]['cluster_id']}", "read")
    g = api("GET", f"/sessions/{sid}/graph", "read").json()
    check(name("graph"), len(g["nodes"]["id"]) == n, f"{len(g['nodes']['id'])} nodes")  # columnar
    for p in ("metrics", "quality", "uncertainty", "coherence", "audit"):
        api("GET", f"/sessions/{sid}/{p}", "read")

    api.job(api("POST", f"/sessions/{sid}/dependencies", "dependencies", json={}, expect=202),
            "dependencies")
    tree = api("GET", f"/sessions/{sid}/dependencies", "read").json()
    out["dep_edges"] = len(tree["edges"])
    check(name("dependency tree"), len(tree["nodes"]) > 0, f"{len(tree['nodes'])} nodes")
    if tree["edges"]:
        e = tree["edges"][0]
        api("POST", f"/sessions/{sid}/dependencies/explain", "explain",
            json={"source": e["source"], "target": e["target"]})

    api.job(api("POST", f"/sessions/{sid}/suggestions", "suggestions", json={}, expect=202),
            "suggestions")
    sug = api("GET", f"/sessions/{sid}/suggestions", "read", params={"status": "pending"}).json()
    out["suggestions"] = len(sug)

    if len(clusters) >= 2:
        a, b = clusters[0]["cluster_id"], clusters[1]["cluster_id"]
        rid = next(r["id"] for r in reqs if r["cluster_id"] == a)
        fb = api("POST", f"/sessions/{sid}/feedback", "feedback",
                 json={"requirement_id": rid, "new_cluster_id": b, "applied_by": "e2e"}).json()
        moved = next(r for r in all_requirements(api, sid) if r["id"] == rid)
        check(name("move applied"), moved["cluster_id"] == b, str(fb))
        api("POST", f"/sessions/{sid}/feedback/{fb['feedback_id']}/approve", "feedback")
        api("GET", f"/sessions/{sid}/constraints", "read")
        api.job(api("POST", f"/sessions/{sid}/recluster", "recluster", expect=202), "recluster")
        check(name("recluster keeps rows"), len(all_requirements(api, sid)) == n)

    for fmt in ("reqif", "sysml", "jama", "csv", "pdf"):
        err = validate_export(fmt, api("GET", f"/sessions/{sid}/export/{fmt}", "exports").content, n)
        check(name(f"export {fmt}"), not err, err)
    fbx = api("GET", f"/sessions/{sid}/feedback/export", "exports").content
    check(name("feedback export"), bool(fbx))

    if llm:
        # one LLM call per requirement (~15 s each on a 4 GB GPU): the wait scales with n
        api.job(api("POST", f"/sessions/{sid}/enrich", "enrich_llm", json={}, expect=202), "enrich_llm",
                limit=max(1800, 40 * n))
        s = api("GET", f"/sessions/{sid}/enrichment/summary", "read").json()
        check(name("enrichment"), s.get("succeeded", 0) > 0, str(s))
        api.job(api("POST", f"/sessions/{sid}/cluster", "cluster_llm", json={"clusterer": "llm"},
                    expect=202), "cluster_llm")
        lab2 = pd.Series({r["req_id"]: (r["cluster_id"] if r["cluster_id"] is not None else -1)
                          for r in all_requirements(api, sid)})
        out["ari_llm"] = round(adjusted_rand_score(gold[common], lab2[common]), 4)

    api("DELETE", f"/sessions/{sid}", "delete", expect=204)
    api("GET", f"/sessions/{sid}", expect=404)
    check(name("delete"), True)
    out["ms"] = {k: round(v) for k, v in api.ms.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datasets", default=",".join(FAST))
    ap.add_argument("--url", help="use a running server instead of starting one")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--llm", action="store_true", help="also run enrichment and LLM topics")
    ap.add_argument("--report", type=Path, default=Path(tempfile.gettempdir()) / "reqcluster-e2e.json")
    a = ap.parse_args()
    proc = None
    if a.url:
        url = a.url
    else:
        proc, url, home = start_server(a.port, a.llm)
        print(f"server {url} home {home}", flush=True)
    results = []
    try:
        llm = httpx.get(url + "/api/llm").json()
        check("llm status", "llm_available" in llm, str(llm))
        if a.llm and not check("llm available", llm.get("llm_available") is True, str(llm)):
            a.llm = False
        for ds in a.datasets.split(","):
            api = Api(url)
            try:
                results.append(run_dataset(api, ds, a.llm))
            except Exception as e:  # one broken dataset must not hide the others
                check(f"{ds}/flow", False, repr(e))
            # saved per dataset: a killed long LLM run keeps what it finished
            a.report.write_text(json.dumps({"results": results, "failures": FAILS}, indent=2))
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=30)

    steps = ["upload", "cluster", "dependencies", "suggestions", "recluster", "exports"] + \
            (["enrich_llm", "cluster_llm"] if a.llm else [])
    print(f"\n{'dataset':22s} {'n':>5s} {'ARI':>6s} {'k':>3s} {'noise':>6s} "
          + " ".join(f"{s:>12s}" for s in steps) + ("  ARI_llm" if a.llm else ""))
    for r in results:
        print(f"{r['ds']:22s} {r['n']:5d} {r['ari']:6.3f} {r['k']:3d} {r['noise']:6.3f} "
              + " ".join(f"{r['ms'].get(s, 0) / 1000:11.1f}s" for s in steps)
              + (f"  {r.get('ari_llm', float('nan')):.3f}" if a.llm else ""))
    a.report.write_text(json.dumps({"results": results, "failures": FAILS}, indent=2))
    print(f"\n{len(FAILS)} failure(s); report {a.report}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
