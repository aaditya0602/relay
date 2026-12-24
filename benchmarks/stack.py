"""The isolated compose stack: lifecycle, database access, metrics and the load generator."""

import itertools
import json
import os
import platform
import re
import secrets
import socket
import subprocess
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import httpx
import psutil
import psycopg
import yaml

HERE = Path(__file__).parent
PROJECT = "relay-bench"
CONFIGS = HERE / "data" / "config"
MODEL = "minilm"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def output(*args):
    return subprocess.run(args, check=False, capture_output=True, text=True, timeout=60).stdout.strip()


class Stack:
    """Workers stay up for a whole experiment. The control plane and the database are new for every run."""

    def __init__(self, workers, control_image, worker_image, runtimes=None, share_cpu=False):
        self.workers = [f"worker{i + 1}" for i in range(workers)]
        self.key = secrets.token_hex(16)
        self.pg_password = secrets.token_hex(16)
        self.port, self.pg_port = free_port(), free_port()
        self.env = os.environ | {
            "BENCH_API_KEY": self.key,
            "BENCH_WORKER_TOKEN": secrets.token_hex(16),
            "BENCH_PG_PASSWORD": self.pg_password,
            "BENCH_PORT": str(self.port),
            "BENCH_PG_PORT": str(self.pg_port),
            "BENCH_CONTROL_IMAGE": control_image,
            "BENCH_WORKER_IMAGE": worker_image,
            "BENCH_CONFIG": "none.yaml",
            "BENCH_DATABASE": "none",
        }
        for i, runtime in enumerate(runtimes or []):
            self.env[f"BENCH_RUNTIME{i + 1}"] = runtime
        if share_cpu:  # for workers that never run at the same time
            self.env |= {f"BENCH_CPU{i + 1}": "4" for i in range(workers)}
        self.control_image = control_image
        self.paused = set()
        self.numbers = itertools.count(1)
        self.http = httpx.Client(
            base_url=f"http://127.0.0.1:{self.port}",
            headers={"Authorization": f"Bearer {self.key}"},
            timeout=60,
        )

    def compose(self, *args, stdin=None, timeout=180):
        command = ["docker", "compose", "-p", PROJECT, "-f", str(HERE / "docker-compose.bench.yml"), *args]
        done = subprocess.run(
            command,
            check=False,
            env=self.env,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
        if done.returncode:
            raise RuntimeError(f"docker compose {args[0]} failed:\n{done.stderr[-3000:]}")
        return done.stdout

    def docker(self, verb, service):
        subprocess.run(
            ["docker", verb, f"{PROJECT}-{service}-1"], check=True, capture_output=True, text=True, timeout=60
        )

    def __enter__(self):
        CONFIGS.mkdir(parents=True, exist_ok=True)
        # Never clean up what this process did not create.
        if output("docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={PROJECT}"):
            raise SystemExit(
                f"A {PROJECT} stack exists already. Unless another benchmark is running, remove it with\n"
                f"  docker compose -p {PROJECT} down --volumes"
            )
        try:
            self.compose("up", "-d", "--wait", "postgres", "loadgen")
            if self.workers:
                self.compose("up", "-d", "--no-deps", *self.workers)
        except BaseException:
            self.down()
            raise
        return self

    def __exit__(self, *_):
        self.http.close()
        self.down()

    def down(self):
        """Removes the containers and the volume that __enter__ created."""
        for worker in self.paused:
            self.docker("unpause", worker)
        self.paused.clear()
        self.compose("down", "--volumes", "--timeout", "0")

    def configure(self, name, config, active=None, image=None):
        """Starts a new control plane with an empty database and waits until the active workers are ready."""
        active = self.workers if active is None else active
        self.database = f"run{next(self.numbers)}"
        with self.sql("relay") as db:
            db.execute(f"CREATE DATABASE {self.database}")
        for worker in self.workers:
            if worker in active and worker in self.paused:
                self.docker("unpause", worker)
                self.paused.discard(worker)
            elif worker not in active and worker not in self.paused:
                self.docker("pause", worker)
                self.paused.add(worker)
        (CONFIGS / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        # The new database name makes compose replace the container.
        self.env |= {
            "BENCH_CONFIG": f"{name}.yaml",
            "BENCH_DATABASE": self.database,
            "BENCH_CONTROL_IMAGE": image or self.control_image,
        }
        self.compose("up", "-d", "--no-deps", "--timeout", "0", "control-plane")
        self.wait_workers(len(active))

    def wait_workers(self, n, timeout=120):
        def live():
            m = self.metrics()
            return m[("relay_workers", "available")] + m[("relay_workers", "running")]

        self.wait(lambda: live() == n, f"{n} live workers", timeout)

    def wait(self, condition, what, timeout, interval=0.1):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if condition():
                    return
            except (httpx.HTTPError, psycopg.OperationalError):
                pass
            time.sleep(interval)
        logs = self.compose("logs", "--no-color", "--tail", "15")
        raise RuntimeError(f"timed out waiting for {what}\n{logs[-4000:]}")

    def sql(self, database=None):
        return psycopg.connect(
            host="127.0.0.1", port=self.pg_port, user="relay", dbname=database or self.database,
            password=self.pg_password, autocommit=True, connect_timeout=10,
        )  # fmt: skip

    def metrics(self):
        return parse_metrics(self.http.get("/metrics").raise_for_status().text)

    def submit(self, texts):
        response = self.http.post("/v1/jobs", json={"model": MODEL, "inputs": texts})
        return response.raise_for_status().json()["job_id"]

    def job(self, job_id):
        return self.http.get(f"/v1/jobs/{job_id}").raise_for_status().json()

    def results(self, job_id):
        items, after = [], -1
        while after is not None:
            page = self.http.get(f"/v1/jobs/{job_id}/results", params={"after": after, "limit": 1000})
            page = page.raise_for_status().json()
            items += page["items"]
            after = page["next_after"]
        return items

    def load(self, texts, phases, **target):
        """Runs phases in the load generator container and adds parsed metrics deltas to each."""
        plan = {"key": self.key, "model": MODEL, "texts": texts, "phases": phases, **target}
        seconds = sum(p["warm"] + p["seconds"] + p["timeout_ms"] / 1000 for p in phases)
        raw = self.compose(
            "exec",
            "-T",
            "loadgen",
            "python",
            "/bench/loadgen.py",
            stdin=json.dumps(plan),
            timeout=seconds + 60,
        )
        out = json.loads(raw)
        for phase in out["phases"]:
            (t0, before), (t1, after) = phase.pop("metrics")
            phase["epoch"] = [out["epoch"] + t for t in phase["window"]]
            phase["metrics_seconds"] = t1 - t0
            phase["delta"] = delta(parse_metrics(before), parse_metrics(after))
        return out


def parse_metrics(text):
    """{(name, label values...): value} for the control plane's own series, without the model label."""
    out = defaultdict(float)
    for line in text.splitlines():
        if m := re.match(r"(relay_\w+)(?:\{(.*)\})? (\S+)$", line):
            labels = [v for k, v in re.findall(r'(\w+)="([^"]*)"', m[2] or "") if k != "model"]
            out[(m[1], *labels)] += float(m[3])
    return out


def delta(before, after):
    return defaultdict(float, {k: v - before.get(k, 0.0) for k, v in after.items()})


def idle_check(limit, force):
    """Host CPU use and memory before a run; refuses to measure on a busy machine."""
    battery = psutil.sensors_battery()
    busy = psutil.cpu_percent(5)
    state = {
        "cpu_percent": busy,
        "memory_available_mb": psutil.virtual_memory().available >> 20,
        "on_ac_power": battery.power_plugged if battery else None,
        "battery_percent": battery.percent if battery else None,
        # Only the number: names of unrelated projects do not belong in published results.
        "other_containers": len(output("docker", "ps", "-q").split()),
    }
    problems = []
    if busy > limit:
        problems.append(f"host CPU is {busy:.0f}% busy (limit {limit:.0f}%)")
    if state["memory_available_mb"] < 1500:
        problems.append(f"only {state['memory_available_mb']} MB of memory available")
    if state["on_ac_power"] is False:
        problems.append("running on battery")
    state["warnings"] = problems
    for problem in problems:
        print(f"WARNING: {problem}")
    if problems and not force:
        raise SystemExit("The machine is not fit for measuring. Use --force to run anyway.")
    return state


def image_id(name):
    """Empty if there is no such image."""
    return output("docker", "image", "inspect", "-f", "{{.Id}}", name)


def environment(control_image, worker_image):
    cpu = platform.processor()
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    ncpu, memory, server = output(
        "docker", "info", "-f", "{{.NCPU}} {{.MemTotal}} {{.ServerVersion}}"
    ).split()
    return {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cpu": cpu,
        "logical_cpus": psutil.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": f"{platform.system()} {platform.version()}",
        "docker": {"version": server, "cpus": int(ncpu), "memory_gb": round(int(memory) / 2**30, 1)},
        "python": platform.python_version(),
        "git_commit": output("git", "-C", str(HERE), "rev-parse", "HEAD"),
        "git_dirty": bool(
            output("git", "-C", str(HERE), "status", "--porcelain", "--", "../control-plane", "../worker")
        ),
        "images": {n: image_id(n) for n in (control_image, worker_image, "postgres:17.6")},
    }
