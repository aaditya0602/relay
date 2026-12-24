"""Autoscaling experiment on the Kind cluster: a step of interactive load, then a return to low load.

    python benchmarks/autoscaling.py queue-autoscaling --worker-rate 20

Expects the overlay to be deployed (make kind-up SCALING=queue-autoscaling). --worker-rate is what one
worker sustains on the mixed texts, from the overload benchmark. Takes about ten minutes. The generator
runs in a pod, so port-forwarding is not in the measured path.
"""

import argparse
import base64
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

import workload

HERE = Path(__file__).parent
KUBECTL = ["kubectl", "--kubeconfig", str(Path.home() / ".kube/kind-relay.config"), "--context", "kind-relay"]
KUBECTL += ["-n", "relay"]
SLO_MS, TIMEOUT_MS = 500, 5000
START = 2  # minimum replica count of both overlays


def kubectl(*args, **kwargs):
    done = subprocess.run(
        [*KUBECTL, *args], check=False, capture_output=True, text=True, encoding="utf-8", **kwargs
    )
    if done.returncode:
        raise SystemExit(f"kubectl {args[0]} failed: {done.stderr}")
    return done.stdout


def api_key():
    data = json.loads(kubectl("get", "secret", "relay-secrets", "-o", "json"))["data"]["RELAY_API_KEYS"]
    return base64.b64decode(data).decode().split(",")[0].split(":", 1)[1]


def replicas():
    d = json.loads(kubectl("get", "deployment", "worker", "-o", "json"))
    return d["spec"]["replicas"], d["status"].get("readyReplicas", 0)


def sample_replicas(samples, stop):
    while not stop.is_set():
        try:
            samples.append((time.time(), *replicas()))
        except SystemExit:
            pass  # one missed sample does not matter
        stop.wait(2)


def generate(plan):
    script = (HERE / "loadgen.py").read_text(encoding="utf-8")
    pod = {
        "spec": {
            "containers": [
                {
                    "name": "loadgen",
                    "image": "relay-worker:dev",
                    "imagePullPolicy": "Never",
                    "stdin": True,
                    "stdinOnce": True,
                    "command": ["python", "-c", script],
                }
            ]
        }
    }
    out = kubectl(
        "run", "loadgen", "--rm", "-i", "--quiet", "--restart=Never", "--image=relay-worker:dev",
        "--pod-running-timeout=2m", f"--overrides={json.dumps(pod)}",
        input=json.dumps(plan),
    )  # fmt: skip
    return json.loads(out[: out.rindex("}") + 1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overlay", choices=["cpu-autoscaling", "queue-autoscaling"])
    p.add_argument("--worker-rate", type=float, required=True, help="requests/s one worker sustains")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--high", type=float, default=2.2, help="high load, in units of the worker rate")
    p.add_argument("--low-s", type=int, default=60)
    p.add_argument("--high-s", type=int, default=180)
    p.add_argument("--cooldown-s", type=int, default=330)
    args = p.parse_args()

    deadline = time.time() + 400
    while replicas() != (START, START):
        if time.time() > deadline:
            raise SystemExit("the workers did not settle at the minimum")
        time.sleep(5)

    rng = np.random.default_rng(args.seed)
    texts = workload.load()["mixed"][:600]
    steps = [("low", 0.6, args.low_s), ("high", args.high, args.high_s), ("cooldown", 0.6, args.cooldown_s)]
    arrivals, marks, start = [], [], 0
    for name, load, seconds in steps:
        times = workload.poisson(rng, load * args.worker_rate, seconds)
        arrivals += [start + t for t in times]
        marks.append({"name": name, "start": start, "rate": load * args.worker_rate, "seconds": seconds})
        start += seconds
    phase = {
        "mode": "open", "warm": 0, "seconds": start, "timeout_ms": TIMEOUT_MS,
        "arrivals": arrivals, "inputs": workload.sample(rng, texts, len(arrivals)),
    }  # fmt: skip
    plan = {"key": api_key(), "model": "minilm", "texts": texts, "phases": [phase]}

    samples, stop = [], threading.Event()
    sampler = threading.Thread(target=sample_replicas, args=(samples, stop))
    sampler.start()
    try:
        out = generate(plan)
    finally:
        stop.set()
        sampler.join()

    phase = out["phases"][0]
    zero = phase["window"][0]
    began = out["epoch"] + zero  # pod and host share one clock on this machine
    column = {name: i for i, name in enumerate(out["columns"])}
    rows = [
        (r[column["scheduled"]] - zero, r[column["finished"]] - r[column["scheduled"]], r[column["status"]])
        for r in phase["rows"]
    ]
    buckets = []
    for t in range(0, start, 10):
        inside = [r for r in rows if t <= r[0] < t + 10]
        ok = [r[1] * 1000 for r in inside if r[2] == 200]
        buckets.append(
            {
                "t": t,
                "offered": len(inside),
                "ok": len(ok),
                "within_slo": sum(ms <= SLO_MS for ms in ok),
                "p50_ms": float(np.percentile(ok, 50)) if ok else None,
                "p95_ms": float(np.percentile(ok, 95)) if ok else None,
            }
        )
    scale = [(round(t - began, 1), want, ready) for t, want, ready in samples if t >= began - 5]
    step = args.low_s
    peak = max(ready for _, _, ready in scale)

    def first(condition):
        return next((t for t, want, ready in scale if condition(t, want, ready)), None)

    top = first(lambda t, _, ready: ready == peak)
    summary = {
        "peak_ready": peak,
        "scale_up_decided_s": (up := first(lambda t, want, _: t >= step and want > START)) and up - step,
        "first_new_worker_ready_s": (new := first(lambda t, _, ready: t >= step and ready > START))
        and new - step,
        "peak_ready_s": top - step,
        "back_to_start_s": (back := first(lambda t, _, ready: t > step + args.high_s and ready == START))
        and back - step - args.high_s,
        "scaled_up_before_step": any(t < step and want > START for t, want, _ in scale),
    }
    result = {
        "overlay": args.overlay, "worker_rate": args.worker_rate, "seed": args.seed, "slo_ms": SLO_MS,
        "timeout_ms": TIMEOUT_MS, "began": began, "steps": marks, "summary": summary,
        "statuses": {str(s): sum(r[2] == s for r in rows) for s in sorted({r[2] for r in rows})},
        "replicas": scale, "buckets": buckets,
    }  # fmt: skip
    path = HERE / "results" / f"{args.overlay}-{args.high:g}x.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "statuses": result["statuses"]}, indent=1))


if __name__ == "__main__":
    main()
