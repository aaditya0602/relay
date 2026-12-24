"""Benchmarks and fault injection for Relay. See README.md for the method.

python benchmarks/run.py [--quick] all | <experiment> | report
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import psutil

import report
import workload
from faults import AUDIT, compare, kill_control_plane, kill_worker, vectors, verify
from stack import Stack, environment, idle_check, image_id

RESULTS = Path(__file__).parent / "results"
SEED = 20240607


# Settings


def config(batching=None, scheduler=None):
    """The control plane defaults without client quotas, which would otherwise shape the load."""
    return {
        "batching": {
            "max_batch_size": 32,
            "max_batch_tokens": 4096,
            "max_wait_ms": 10,
            "max_queue_size": 1000,
            "background_max_batch_size": 32,
            "background_max_tokens": 4096,
            "length_aware": True,
            **(batching or {}),
        },
        "scheduler": {
            "policy": "weighted",
            "cost_unit": "tokens",
            "interactive_weight": 3,
            "background_weight": 1,
            "reserved_workers": 0,
            "deadline_margin_ms": 50,
            **(scheduler or {}),
        },
        "limits": {"default": {"rate_per_second": 0, "burst": 0, "max_queued": 0, "max_active_items": 0}},
    }


def batching_variants():
    # Without a token cap unless the variant is about it, or the sizes would not be what the names say.
    def v(size, wait, length_aware=False, tokens=0):
        return {
            "max_batch_size": size,
            "max_wait_ms": wait,
            "length_aware": length_aware,
            "max_batch_tokens": tokens,
        }

    main = {
        "individual": v(1, 0),
        # The timer is far too long to matter while requests keep coming; see README.
        "fixed": v(32, 4000),
        "dynamic": v(32, 10),
        "dynamic+length": v(32, 10, True),
    }
    sweep = {f"size={n}": v(n, 10) for n in (4, 16, 64)} | {f"wait={ms}": v(32, ms) for ms in (0, 100)}
    return main, {"default": v(32, 10, True, 4096)}, sweep


SCHEDULING = {
    "fifo": ({}, {"policy": "fifo"}),
    "priority": ({}, {"policy": "priority"}),
    "weighted (batches)": ({}, {"cost_unit": "batches"}),
    "weighted (tokens)": ({}, {}),
    "deadline": ({}, {"policy": "deadline"}),
    "weighted (tokens), cap 1024": ({"background_max_tokens": 1024}, {}),
    "weighted (tokens), cap 8192": ({"background_max_tokens": 8192}, {}),
    "weighted (tokens), 1 reserved": ({}, {"reserved_workers": 1}),
}


# Reduction of raw requests to figures


def rank(values, p):
    """Nearest-rank percentile. Failed requests are infinite, and come out as None."""
    value = np.sort(values)[max(0, int(np.ceil(p / 100 * len(values))) - 1)]
    return None if np.isinf(value) else round(float(value), 2)


def class_figures(phase, cls):
    d, seconds = phase["delta"], phase["metrics_seconds"]
    batches = d[("relay_batches_total", cls)]
    actual, padding = d[("relay_tokens_total", cls, "actual")], d[("relay_tokens_total", cls, "padding")]
    execution = d[("relay_model_execution_seconds_sum", cls)]
    finished = d[("relay_model_execution_seconds_count", cls)]
    return {
        "batches": int(batches),
        "mean_batch_size": round(d[("relay_batch_size_sum", cls)] / batches, 2) if batches else None,
        "padding_share": round(padding / (actual + padding), 4) if actual else None,
        "tokens_per_s": round(actual / seconds, 1),
        "tokens_per_busy_s": round(actual / execution, 1) if execution else None,
        "mean_execution_ms": round(1000 * execution / finished, 1) if finished else None,
    }


def open_figures(phase, slo_ms):
    start, end = phase["window"]
    rows = [r for r in phase["rows"] if start <= r[0] < end]
    seconds = end - start
    status = np.array([r[3] for r in rows])
    ok = status == 200
    latency = np.array([(r[2] - r[0]) * 1000 for r in rows])
    everyone = np.where(ok, latency, np.inf)
    lag = np.array([(r[1] - r[0]) * 1000 for r in rows])
    queued = [r[4] for r in rows if r[3] == 200]
    timeout, rejected = np.isin(status, (504, -1)), np.isin(status, (429, 503))
    return {
        "offered": len(rows),
        "offered_rps": round(len(rows) / seconds, 1),
        "ok": int(ok.sum()),
        "timeouts": int(timeout.sum()),
        "rejected": int(rejected.sum()),
        "errors": int((~(ok | timeout | rejected)).sum()),
        "goodput_rps": round(float((everyone <= slo_ms).sum()) / seconds, 1),
        "within_slo_share": round(float((everyone <= slo_ms).mean()), 4),
        "latency_ms": {f"p{p}": rank(everyone, p) for p in (50, 95, 99)},
        "latency_ms_successful_only": {f"p{p}": rank(latency[ok], p) for p in (50, 95, 99)}
        if ok.any()
        else None,
        "queue_ms_p50": round(float(np.median(queued)), 2) if queued else None,
        "send_lag_ms": {"p99": rank(lag, 99), "max": rank(lag, 100)},
        "generator_cpu": round(phase["generator_cpu"], 3),
        "interactive": class_figures(phase, "interactive"),
        "background": class_figures(phase, "background"),
    }


def closed_figures(phase):
    start, end = phase["window"]
    done = sorted((r[2], r[5]) for r in phase["rows"] if r[3] == 200 and start <= r[2] < end)
    # Answers arrive in batches, and a batch of long texts takes a good part of the window. Counting from
    # the end of the first batch keeps the batches cut off at the edges out of the rate.
    first_batch = done[0][1] if done else 0
    enough = len(done) > first_batch
    return {
        "throughput_rps": round((len(done) - first_batch) / (done[-1][0] - done[0][0]), 1)
        if enough
        else None,
        "failed": sum(r[3] != 200 for r in phase["rows"]),
        "generator_cpu": round(phase["generator_cpu"], 3),
        "interactive": class_figures(phase, "interactive"),
    }


def committed(stack, epoch):
    """Results and batches per second between the first and the last commit in the window, by the database's
    clock. None if there are too few.

    Counting from commit to commit keeps the batches cut off at the edges of the window out of the rate.
    """
    with stack.sql() as db:
        groups = db.execute(
            "SELECT extract(epoch FROM created_at)::float8, count(*) FROM results"
            " WHERE created_at BETWEEN to_timestamp(%s) AND to_timestamp(%s) GROUP BY 1 ORDER BY 1",
            epoch,
        ).fetchall()
    if len(groups) < 3:
        return None
    seconds = groups[-1][0] - groups[0][0]
    return {
        "items_per_s": round(sum(n for _, n in groups[1:]) / seconds, 2),
        "batches_per_s": round((len(groups) - 1) / seconds, 3),
    }


# Phases


def open_phase(rng, texts, rate, warm, seconds, cooldown, timeout_ms, burst=0):
    """Poisson arrivals. Only those scheduled inside the window after warm are evaluated."""
    arrivals = workload.poisson(rng, rate, warm + seconds + cooldown)
    if burst:
        arrivals = sorted(arrivals + [warm + seconds / 2] * burst)
    return {
        "mode": "open",
        "warm": warm,
        "seconds": seconds,
        "arrivals": arrivals,
        "inputs": workload.sample(rng, texts, len(arrivals)),
        "timeout_ms": timeout_ms,
    }


def closed_phase(rng, texts, seconds, offset=0):
    return {
        "mode": "closed",
        "warm": 1.5,
        "seconds": seconds,
        "concurrency": 128,
        "inputs": [i + offset for i in workload.sample(rng, texts, 5000)],
        "timeout_ms": 60000,
    }


def idle_phase(warm, seconds):
    """No requests, only metrics at both ends of the window."""
    return {
        "mode": "open",
        "warm": warm,
        "seconds": seconds,
        "arrivals": [],
        "inputs": [],
        "timeout_ms": 1000,
    }


# Experiments


class Experiment:
    """Collects runs and writes them after each one, so an interrupted experiment keeps what it has."""

    def __init__(self, name, args, **settings):
        self.name, self.args = name, args
        before = idle_check(args.max_cpu, args.force)
        self.doc = {
            "experiment": name,
            "provisional": bool(args.quick or before["warnings"]),
            "quick": args.quick,
            "environment": environment(args.control_image, args.worker_image),
            "host_before": before,
            "seed": SEED,
            "settings": settings,
            "runs": [],
        }
        (RESULTS / "raw").mkdir(parents=True, exist_ok=True)
        self.raw = RESULTS / "raw" / f"{name}.jsonl.gz"
        self.raw.unlink(missing_ok=True)
        self.began = time.monotonic()

    def stack(self, workers, **kwargs):
        return Stack(workers, self.args.control_image, self.args.worker_image, **kwargs)

    def orders(self, variants, reps, secondary=()):
        """Every variant once per repetition, in a new random order each time; secondary ones once less."""
        rng = np.random.default_rng(SEED)
        for rep in range(reps):
            block = [*variants, *(secondary if rep < max(1, reps - 1) else ())]
            for i in rng.permutation(len(block)):
                yield rep, block[i]

    def add(self, run, loaded=None):
        run["at_s"] = round(time.monotonic() - self.began, 1)
        run["host_cpu_percent"] = psutil.cpu_percent(None)  # since the previous run ended
        self.doc["runs"].append(run)
        with gzip.open(self.raw, "at", encoding="utf-8") as raw:
            for n, phase in enumerate(loaded["phases"] if loaded else []):
                head = {"variant": run["variant"], "rep": run["rep"], "phase": n, "window": phase["window"]}
                rows = [[round(v, 5) if isinstance(v, float) else v for v in row] for row in phase["rows"]]
                raw.write(json.dumps(head | {"columns": loaded["columns"], "rows": rows}) + "\n")
        self.write()
        print(f"[{run['at_s']:6.0f} s] {self.name}: {run['variant']} #{run['rep'] + 1}", flush=True)

    def write(self, finished=False):
        self.doc["duration_s"] = round(time.monotonic() - self.began, 1)
        self.doc["finished"] = finished
        path = RESULTS / f"{self.name}.json"
        path.write_text(json.dumps(self.doc, indent=1) + "\n", encoding="utf-8")
        if finished:
            print(f"{path} written after {self.doc['duration_s']:.0f} s")


def overhead(args, texts):
    """The generator against a server that answers at once: what it adds to every latency."""
    rates = (250, 500, 1000, 2000)
    e = Experiment("overhead", args, rates=rates, seconds=5)
    with e.stack(0) as stack:
        stack.compose("exec", "-d", "loadgen", "python", "/bench/loadgen.py", "--null-server")
        time.sleep(1)
        for rep, rate in e.orders(rates, 1 if args.quick else 2):
            rng = np.random.default_rng([SEED, rep])
            phase = open_phase(rng, texts["short"], rate, 1, 5, 0, 1000)
            out = stack.load(texts["short"], [phase], host="127.0.0.1", port=9000)
            e.add({"variant": str(rate), "rep": rep, "open": open_figures(out["phases"][0], 1000)}, out)
    e.write(finished=True)


def batching(args, texts):
    main, default, sweep = batching_variants()
    reps, sat, sat_mixed, seconds = (1, 3, 8, 4) if args.quick else (3, 6, 14, 8)
    if args.quick:
        sweep = {k: sweep[k] for k in ("size=16", "wait=100")}
    slo = args.batching_slo
    e = Experiment(
        "batching",
        args,
        workers=1,
        slo_ms=slo,
        timeout_ms=5000,
        saturation_s=sat,
        saturation_mixed_s=sat_mixed,
        open_s=seconds,
        reps=reps,
        closed_concurrency=128,
        low_rate="60% of the capacity without batching",
        high_rate="60% of the capacity with dynamic batching",
    )
    variants = main | default | sweep
    pool, offset = texts["short"] + texts["mixed"], len(texts["short"])
    with e.stack(1) as stack:
        capacity = {}
        for name in ("individual", "dynamic"):
            stack.configure("calibrate", config(variants[name]))
            out = stack.load(pool, [closed_phase(np.random.default_rng(SEED), texts["short"], sat)])
            capacity[name] = closed_figures(out["phases"][0])["throughput_rps"]
        low, high = round(0.6 * capacity["individual"], 1), round(0.6 * capacity["dynamic"], 1)
        e.doc["calibration"] = {"capacity_rps": capacity, "low_rps": low, "high_rps": high}
        print(e.doc["calibration"])
        for rep, name in e.orders(main, reps, default | sweep):
            rng = np.random.default_rng([SEED, rep])  # the same arrivals for every variant
            phases = {
                "short": closed_phase(rng, texts["short"], sat),
                "low": open_phase(rng, texts["short"], low, 1, seconds, 2, 5000),
                "high": open_phase(rng, texts["short"], high, 1, seconds, 2, 5000),
                "mixed": closed_phase(rng, texts["mixed"], sat_mixed, offset),
            }
            if name in sweep:
                del phases["mixed"], phases["low"]
            stack.configure("run", config(variants[name]))
            out = stack.load(pool, list(phases.values()))
            run = {"variant": name, "rep": rep, "config": variants[name]}
            for key, phase in zip(phases, out["phases"]):
                closed = key in ("short", "mixed")
                run[key] = closed_figures(phase) if closed else open_figures(phase, slo)
            # Deadlines can also shrink a batch. Saturated, and with a fixed size, all must be full.
            full = (
                [k for k in phases if k in ("short", "mixed") or name == "fixed"] if name != "default" else []
            )
            sizes = {k: run[k]["interactive"]["mean_batch_size"] for k in full}
            run["not_full"] = {k: n for k, n in sizes.items() if n and n < variants[name]["max_batch_size"]}
            if run["not_full"]:
                print(f"   {name}: smaller batches than the name says: {run['not_full']}")
            e.add(run, out)
    e.write(finished=True)


def scheduling(args, texts):
    reps, seconds = (1, 8) if args.quick else (3, 12)
    policies, knobs = list(SCHEDULING)[:5], [] if args.quick else list(SCHEDULING)[5:]
    slo, burst, warm = args.scheduling_slo, 100, 2
    e = Experiment(
        "scheduling",
        args,
        workers=2,
        slo_ms=slo,
        timeout_ms=slo,
        burst=burst,
        open_s=seconds,
        reps=reps,
        interactive_load="50% of the interactive capacity",
        job="1.3 windows of the background capacity",
    )
    with e.stack(2) as stack:
        stack.configure("calibrate", config())
        rng = np.random.default_rng(SEED)
        out = stack.load(texts["short"], [closed_phase(rng, texts["short"], 5)])
        interactive = closed_figures(out["phases"][0])["throughput_rps"]
        stack.submit(texts["long"][:2000])
        capacity = background_capacity(stack, 1, 6)
        background = capacity["background_capacity_items_per_s"]
        rate, items = round(0.5 * interactive, 1), int(1.3 * background * (warm + seconds))
        e.doc["calibration"] = {
            "interactive_capacity_rps": interactive,
            **capacity,
            "interactive_rps": rate,
            "job_items": items,
        }
        print(e.doc["calibration"])
        for rep, name in e.orders(policies, reps, knobs):
            rng = np.random.default_rng([SEED, rep])
            phase = open_phase(rng, texts["short"], rate, warm, seconds, 0, slo, burst)
            docs = [texts["long"][i] for i in workload.sample(rng, texts["long"], items)]
            batch, sched = SCHEDULING[name]
            stack.configure("run", config(batch, sched))
            job = stack.submit(docs)
            out = stack.load(texts["short"], [phase])
            window = out["phases"][0]
            finish_job(stack, job)
            with stack.sql() as db:
                took, left, during = db.execute(
                    "SELECT extract(epoch FROM finished_at - created_at)::float8,"
                    " extract(epoch FROM finished_at)::float8 - %s, (SELECT count(*) FROM results"
                    " WHERE created_at BETWEEN to_timestamp(%s) AND to_timestamp(%s)) FROM jobs",
                    (window["epoch"][1], *window["epoch"]),
                ).fetchone()
            run = {
                "variant": name,
                "rep": rep,
                "config": {"batching": batch, "scheduler": sched},
                "open": open_figures(window, slo),
                "job": {
                    "completion_s": round(took, 2),
                    "items_per_s_in_window": round(during / seconds, 2),
                    "outlasted_window": left > 0,
                },
            }
            e.add(run, out)
    e.write(finished=True)


def background_capacity(stack, warm, seconds):
    phase = stack.load([], [idle_phase(warm, seconds)])["phases"][0]
    if rate := committed(stack, phase["epoch"]):
        return {
            "background_capacity_items_per_s": rate["items_per_s"],
            "background_batch_ms": class_figures(phase, "background")["mean_execution_ms"],
        }
    raise RuntimeError("the machine is too slow to calibrate: too few batches finished")


def overload(args, texts):
    loads, reps, warm, seconds = ((0.5, 4), 1, 3, 6) if args.quick else ((0.5, 1, 2, 4), 2, 4, 9)
    timeout, before = 5000, args.before_image
    if before and not image_id(before):
        print(f"overload: no image {before}, skipping the comparison with it")
        before = None
    e = Experiment(
        "overload",
        args,
        workers=1,
        slo_ms=timeout,
        timeout_ms=timeout,
        loads=loads,
        warm_s=warm,
        open_s=seconds,
        reps=reps,
        before_image={before: image_id(before)} if before else None,
    )
    variants = [(load, False) for load in loads] + [(load, True) for load in loads if before and load >= 2]
    mixed = texts["mixed"]  # even positions are short, odd ones long
    with e.stack(1) as stack:
        stack.configure("calibrate", config())
        phase = closed_phase(np.random.default_rng(SEED), mixed, 8 if args.quick else 16)
        capacity = closed_figures(stack.load(mixed, [phase])["phases"][0])["throughput_rps"]
        e.doc["calibration"] = {"capacity_rps": capacity}
        print(e.doc["calibration"])
        for rep, (load, old) in e.orders(variants, reps):
            rng = np.random.default_rng([SEED, rep])
            settings = config()
            if old:  # it rejects settings it does not know
                del settings["batching"]["max_batch_tokens"]
            stack.configure("run", settings, image=before if old else None)
            out = stack.load(mixed, [open_phase(rng, mixed, load * capacity, warm, seconds, 0, timeout)])
            phase = out["phases"][0]
            figures = open_figures(phase, timeout)

            def idle():
                m = stack.metrics()
                started = m[("relay_batches_total", "interactive")]
                return started == m[("relay_model_execution_seconds_count", "interactive")]

            stack.wait(idle, "the last batch", 60)
            counters = stack.metrics()
            start, end = phase["window"]
            answered = [
                [r[3] == 200 for r in phase["rows"] if start <= r[0] < end and r[6] % 2 == k] for k in (0, 1)
            ]
            run = {
                "variant": f"{load:g}x" + (", before" if old else ""),
                "rep": rep,
                "load": load,
                "before": old,
                "open": figures,
                "goodput_of_capacity": round(figures["goodput_rps"] / capacity, 3),
                # For the whole run, by the control plane's counters. An expired item was dropped before it
                # ran, a stale one ran for nothing.
                "requests": len(phase["rows"]),
                "expired": int(counters[("relay_expired_total",)]),
                "stale": int(counters[("relay_items_total", "interactive", "stale")]),
                "answered_short": round(float(np.mean(answered[0])), 4),
                "answered_long": round(float(np.mean(answered[1])), 4),
            }
            e.add(run, out)
    e.write(finished=True)


def finish_job(stack, job, timeout=300):
    stack.wait(lambda: stack.job(job)["state"] in ("COMPLETED", "FAILED"), "the job", timeout, 0.3)


def scaling(args, texts):
    counts, reps, warm, seconds = ((1, 2), 1, 2, 8) if args.quick else ((1, 2, 4), 3, 2, 12)
    # More than can finish in the window; the rest is left behind when the control plane is replaced.
    per_worker = {"long": 100 * (warm + seconds), "short": 1500 * (warm + seconds)}
    e = Experiment("scaling", args, workers=counts, window_s=seconds, reps=reps)
    with e.stack(max(counts)) as stack:
        for rep, (kind, n) in e.orders([(kind, n) for kind in per_worker for n in counts], reps):
            rng = np.random.default_rng([SEED, rep])
            stack.configure("run", config(), active=stack.workers[:n])
            items = min(100000, per_worker[kind] * n)
            job = stack.submit([texts[kind][i] for i in workload.sample(rng, texts[kind], items)])
            phase = stack.load([], [idle_phase(warm, seconds)])["phases"][0]
            if stack.job(job)["pending"] == 0:
                raise RuntimeError("the job ran dry inside the window")
            rate, figures = committed(stack, phase["epoch"]), class_figures(phase, "background")
            run = {
                "variant": f"{kind} x{n}",
                "rep": rep,
                "kind": kind,
                "workers": n,
                "rate": rate,
                # Share of the workers' time that the reported execution times account for.
                "busy_share": rate
                and round(rate["batches_per_s"] * figures["mean_execution_ms"] / 1000 / n, 4),
                "background": figures,
            }
            e.add(run)
    e.write(finished=True)


def runtimes(args, texts):
    names = args.runtimes.split(",")
    reps, sat, seconds, docs = (1, 3, 4, 60) if args.quick else (2, 6, 8, 60)
    slo = args.batching_slo
    e = Experiment("runtimes", args, slo_ms=slo, runtimes=names, saturation_s=sat, reps=reps)
    pool, offset = texts["short"] + texts["mixed"], len(texts["short"])

    def embeddings():
        job = stack.submit(texts["mixed"][:docs])
        finish_job(stack, job)
        return vectors(stack.results(job))

    # Only one worker is ever unpaused, so all of them can use the same vCPU.
    with e.stack(len(names), runtimes=names, share_cpu=True) as stack:

        def start(name):
            stack.configure("run", config(), active=[stack.workers[names.index(name)]])
            if f'"runtime":"{name}"' not in stack.compose("logs", "control-plane"):
                raise RuntimeError(f"the worker image does not support RELAY_RUNTIME={name}")

        start(names[0])
        out = stack.load(pool, [closed_phase(np.random.default_rng(SEED), texts["short"], sat)])
        capacity = closed_figures(out["phases"][0])["throughput_rps"]
        rate = round(0.6 * capacity, 1)
        e.doc["calibration"] = {"runtime": names[0], "capacity_rps": capacity, "offered_rps": rate}
        reference = embeddings()
        for rep, name in e.orders(names, reps):
            rng = np.random.default_rng([SEED, rep])
            start(name)
            phases = [
                closed_phase(rng, texts["short"], sat),
                open_phase(rng, texts["short"], rate, 1, seconds, 0, 5000),
                closed_phase(rng, texts["mixed"], 2.5 * sat, offset),
            ]
            out = stack.load(pool, phases)
            run = {
                "variant": name,
                "rep": rep,
                "short": closed_figures(out["phases"][0]),
                "open": open_figures(out["phases"][1], slo),
                "mixed": closed_figures(out["phases"][2]),
                "embeddings_vs_first_runtime": compare(embeddings(), reference),
            }
            e.add(run, out)
    e.write(finished=True)


def faults(args, texts):
    seconds, kills, control_kills = (15, 1, 1) if args.quick else (45, 5, 3)
    plan = {"undisturbed": 0, "worker kills": kills, "control plane kills": control_kills}
    order = [*plan, *([] if args.quick else ["worker kills"])]
    e = Experiment(
        "faults",
        args,
        workers=2,
        job=f"{seconds} s of the background capacity",
        leases="heartbeat 2 s, offline after 6 s, lease 10 s (defaults)",
    )
    reference = None
    with e.stack(2) as stack:
        stack.configure("calibrate", config())
        stack.submit(texts["long"][:3000])
        capacity = background_capacity(stack, 1, 8)
        docs = texts["long"][: max(200, int(capacity["background_capacity_items_per_s"] * seconds))]
        e.doc["calibration"] = {**capacity, "job_items": len(docs)}
        for n, name in enumerate(order):
            rng = np.random.default_rng([SEED, n])
            stack.configure("run", config())
            events = []
            with stack.sql() as db:
                db.execute(AUDIT)
                job = stack.submit(docs)
                for k in range(plan[name]):
                    time.sleep(rng.uniform(1, 3))
                    if stack.job(job)["pending"] < 64:
                        print("the job is almost done, no further kills")
                        break
                    if name == "worker kills":
                        events.append(kill_worker(stack, db, stack.workers[k % 2]))
                    else:
                        events.append(kill_control_plane(stack, db, down_s=2))
                    stack.wait_workers(2)
                finish_job(stack, job)
            checks, got = verify(stack, job, reference)
            reference = got if reference is None else reference
            e.add({"variant": name, "rep": order[:n].count(name), "events": events, "checks": checks})
            print("   passed" if checks["passed"] else f"   FAILED: {checks}")
    e.write(finished=True)


EXPERIMENTS = {f.__name__: f for f in (overhead, batching, scheduling, overload, scaling, faults, runtimes)}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=[*EXPERIMENTS, "all", "report"])
    parser.add_argument(
        "--quick", action="store_true", help="short smoke run; results are marked provisional"
    )
    parser.add_argument("--force", action="store_true", help="measure although the machine is busy")
    parser.add_argument("--max-cpu", type=float, default=20, help="host CPU percentage that counts as busy")
    parser.add_argument("--control-image", default="relay-control-plane:dev")
    parser.add_argument("--worker-image", default="relay-worker:dev")
    parser.add_argument("--before-image", help="overload: also measure this older control plane at 2x and 4x")
    parser.add_argument("--runtimes", default="torch,onnx,onnx-int8", help="the first one is the reference")
    parser.add_argument("--batching-slo", type=int, default=200, help="ms, for goodput")
    parser.add_argument("--scheduling-slo", type=int, default=2000, help="ms, also the request timeout")
    args = parser.parse_args()
    if args.command == "report":
        report.render(RESULTS)
        return
    texts = workload.load()
    for name in EXPERIMENTS if args.command == "all" else [args.command]:
        EXPERIMENTS[name](args, texts)


if __name__ == "__main__":
    main()
