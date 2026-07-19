import argparse
import json
import os
import re
import subprocess
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import requests

# Default sweep — override on the CLI.
SHAPES = [("chat", 256, 256), ("assistant", 1024, 512), ("rag", 4096, 512)]
CONCURRENCY = [1, 2, 4, 8, 16, 32, 64, 128]


# --------------------------------------------------------------------------- #
def sample_kv(url, stop, out):
    """Poll {url}/metrics ~1x/s; keep peak KV-cache usage + peak running reqs."""
    kv_rx = re.compile(r"^vllm:gpu_cache_usage_perc\S*\s+([0-9.eE+-]+)", re.M)
    run_rx = re.compile(r"^vllm:num_requests_running\S*\s+([0-9.eE+-]+)", re.M)
    while not stop.is_set():
        try:
            txt = requests.get(f"{url}/metrics", timeout=3).text
            if (m := kv_rx.search(txt)):
                out["kv_max"] = max(out["kv_max"], float(m.group(1)))
            if (m := run_rx.search(txt)):
                out["run_max"] = max(out["run_max"], int(float(m.group(1))))
        except Exception:
            pass
        stop.wait(1.0)


def bench_point(model, url, backend, endpoint, in_len, out_len, concurrency):
    """Run one `vllm bench serve` point; return parsed metrics (+ KV) or None."""
    n_prompts = max(32, min(concurrency * 8, 256))
    tmp = Path(tempfile.gettempdir()) / f"vllm_bench_{os.getpid()}_{concurrency}.json"
    cmd = [
        "vllm", "bench", "serve",
        "--backend", backend,
        "--endpoint", endpoint,
        "--model", model,
        "--base-url", url,
        "--dataset-name", "random",
        "--random-input-len", str(in_len),
        "--random-output-len", str(out_len),
        "--max-concurrency", str(concurrency),
        "--num-prompts", str(n_prompts),
        "--ignore-eos",                                  # force full output_len
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "90,99",
        "--save-result", "--result-filename", str(tmp),
    ]

    kv = {"kv_max": 0.0, "run_max": 0}
    stop = threading.Event()
    sampler = threading.Thread(target=sample_kv, args=(url, stop, kv), daemon=True)
    sampler.start()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stop.set()
    sampler.join(timeout=5)

    if proc.returncode != 0 or not tmp.exists():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        print(f"    ! failed: {' / '.join(tail)}")
        return None

    d = json.loads(tmp.read_text())
    tmp.unlink(missing_ok=True)
    tpot = d.get("mean_tpot_ms") or 0
    return {
        "concurrency": concurrency,
        "ttft_p50": d.get("median_ttft_ms"),
        "ttft_p90": d.get("p90_ttft_ms"),
        "ttft_p99": d.get("p99_ttft_ms"),
        "tpot_mean": tpot,
        "per_user_toks": round(1000 / tpot, 1) if tpot else 0,
        "itl_mean": d.get("mean_itl_ms"),
        "e2e_p90": d.get("p90_e2el_ms"),
        "out_tput": d.get("output_throughput"),
        "req_tput": d.get("request_throughput"),
        "kv_max_pct": round(kv["kv_max"] * 100, 1),
        "run_max": kv["run_max"],
        "completed": d.get("completed"),
    }


# --------------------------------------------------------------------------- #
def md_table(headers, rows):
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    out = [line(headers), line(["---"] * len(headers))]
    out += [line(r) for r in rows]
    return "\n".join(out)


def fmt(v, nd=0):
    if v is None:
        return "-"
    return f"{v:.{nd}f}" if nd else f"{v:.0f}"


def gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True, timeout=5).strip().splitlines()
        return f"{len(out)}x {out[0].split(',')[0].strip()}"
    except Exception:
        return "unknown"


def served_model(url):
    """Ask the server which model id it actually serves (avoids model-name 404s)."""
    r = requests.get(f"{url}/v1/models", timeout=5)
    r.raise_for_status()
    data = r.json().get("data") or []
    if not data:
        raise SystemExit(f"No model loaded at {url}. Start one, e.g.: vllm serve <model>")
    return data[0]["id"]


def choose_endpoint(url, model):
    """Pick the request path the server accepts: prefer /v1/completions, else chat."""
    try:
        r = requests.post(f"{url}/v1/completions",
                          json={"model": model, "prompt": "hi", "max_tokens": 1},
                          timeout=15)
        if r.status_code == 200:
            return "vllm", "/v1/completions"
        print(f"  /v1/completions -> HTTP {r.status_code}; falling back to chat endpoint")
    except Exception as e:
        print(f"  /v1/completions probe failed ({e}); falling back to chat endpoint")
    return "openai-chat", "/v1/chat/completions"


def benchmark(model, url, backend, endpoint, shapes, concurrency, sla_ttft, sla_toks, outdir):
    """Sweep every shape x concurrency and write one markdown report."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Benchmarking {model} @ {url}  ({gpu_info()})")

    header = [
        f"# Benchmark: {model}",
        "",
        f"- **Server:** {url}",
        f"- **GPU:** {gpu_info()}",
        f"- **When:** {datetime.now().isoformat(timespec='seconds')}",
        f"- **Endpoint:** {backend} {endpoint}",
        f"- **SLA for max users:** TTFT p90 <= {sla_ttft}s AND >= {sla_toks} tok/s/user",
        "",
    ]
    max_users, body = [], []

    for name, in_len, out_len in shapes:
        print(f"\n[{name}] {in_len} in / {out_len} out")
        rows, best = [], 0
        for c in concurrency:
            print(f"  c={c} ...", flush=True)
            r = bench_point(model, url, backend, endpoint, in_len, out_len, c)
            if r is None:
                break
            met_sla = (r["ttft_p90"] is not None
                       and r["ttft_p90"] <= sla_ttft * 1000
                       and r["per_user_toks"] >= sla_toks)
            if met_sla:
                best = c
            print(f"      ttft_p90={fmt(r['ttft_p90'])}ms  "
                  f"per_user={r['per_user_toks']}tok/s  "
                  f"out={fmt(r['out_tput'])}tok/s  kv={r['kv_max_pct']}%"
                  f"{'' if met_sla else '  (SLA miss)'}")
            rows.append([
                c, fmt(r["ttft_p50"]), fmt(r["ttft_p90"]), fmt(r["tpot_mean"], 1),
                r["per_user_toks"], fmt(r["out_tput"]), fmt(r["req_tput"], 2),
                fmt(r["e2e_p90"]), r["kv_max_pct"], r["completed"],
            ])
            # far past SLA -> higher concurrency won't recover; stop this shape
            if r["ttft_p90"] and r["ttft_p90"] > 3000 * sla_ttft:
                print("      >3x SLA, stopping this shape")
                break

        max_users.append([name, f"{in_len}/{out_len}", best])
        body += [
            f"## {name}  ({in_len} in / {out_len} out)",
            "",
            md_table(
                ["users", "ttft_p50", "ttft_p90", "tpot_ms", "tok/s/user",
                 "out_tok/s", "req/s", "e2e_p90", "kv_max_%", "done"],
                rows) if rows else "_no successful points_",
            "",
        ]

    summary = md_table(["shape", "in/out", "max users @ SLA"], max_users)
    lines = header + ["## Max concurrent users under SLA", "", summary, ""] + body

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{model.replace('/', '_').replace(':', '_')}_benchmark_{stamp}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {path}")
    return path


# --------------------------------------------------------------------------- #
def parse_shape(s):
    name, i, o = s.split(":")
    return (name, int(i), int(o))


def main():
    ap = argparse.ArgumentParser(description="Benchmark a running vLLM server.")
    ap.add_argument("--model", default=None,
                    help="override the model id sent in requests (default: auto from /v1/models)")
    ap.add_argument("--url", default="http://localhost:8000", help="vLLM base URL")
    ap.add_argument("--endpoint", default=None,
                    help="force a path, e.g. /v1/chat/completions (default: auto-detect)")
    ap.add_argument("--concurrency", type=int, nargs="+", default=CONCURRENCY)
    ap.add_argument("--shapes", nargs="+", default=None,
                    help="name:in:out (e.g. chat:256:256). Default: chat/assistant/rag")
    ap.add_argument("--sla-ttft", type=float, default=1.0, help="p90 TTFT ceiling (s)")
    ap.add_argument("--sla-toks", type=float, default=20, help="min tok/s per user")
    ap.add_argument("--outdir", default="reports")
    args = ap.parse_args()

    url = args.url.rstrip("/")
    try:
        served = served_model(url)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Can't reach a vLLM server at {url} ({e}). "
                         f"Serve a model first, e.g.: vllm serve Qwen/Qwen3-8B")
    model = args.model or served
    if args.model and args.model != served:
        print(f"note: --model '{args.model}' != served id '{served}' -- using what you passed.")

    if args.endpoint:
        endpoint = args.endpoint
        backend = "openai-chat" if "chat" in args.endpoint else "vllm"
    else:
        backend, endpoint = choose_endpoint(url, model)
    print(f"model={model}  backend={backend}  endpoint={endpoint}")

    shapes = [parse_shape(s) for s in args.shapes] if args.shapes else SHAPES
    benchmark(model, url, backend, endpoint, shapes, args.concurrency,
              args.sla_ttft, args.sla_toks, args.outdir)


if __name__ == "__main__":
    main()
