"""Renders results/*.json as markdown tables (results/tables.md) and charts (results/*.png)."""

import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
POLICY_COLOURS = {
    "fifo": BLUE,
    "priority": ORANGE,
    "weighted (tokens)": AQUA,
    "deadline": YELLOW,
    "weighted (batches)": MAGENTA,
}
FAILED = "failed"  # shown when a percentile falls on a request that got no answer


def dig(run, path):
    for key in path.split("."):
        run = run[key] if run is not None else None
    return run


def spread(runs, path):
    """Median, lowest and highest value over the repetitions; a failed percentile counts as infinite."""
    values = [dig(r, path) for r in runs]
    if "latency_ms" in path:
        values = [float("inf") if v is None else v for v in values]
    if any(v is None for v in values):
        return None
    return statistics.median(values), min(values), max(values)


def text(value, unit=""):
    if value == float("inf"):
        return FAILED
    if unit == "%":
        return f"{value * 100:.1f}%"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.1f}" if abs(value) >= 10 else f"{value:.3g}"


def cell(runs, path, unit=""):
    s = spread(runs, path)
    if s is None:
        return "–"
    middle, low, high = (text(v, unit) for v in s)
    return middle if len(runs) == 1 or low == high else f"{middle} ({low}–{high})"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines) + "\n"


def by_variant(doc):
    groups = {}
    for run in doc["runs"]:
        groups.setdefault(run["variant"], []).append(run)
    return groups


def figures(groups, columns, name="Variant"):
    """One row per variant; columns are (title, path, unit)."""
    header = [name, *(title for title, _, _ in columns)]
    return table(header, [[v, *(cell(runs, p, u) for _, p, u in columns)] for v, runs in groups.items()])


def ordered(groups, names):
    return {n: groups[n] for n in names if n in groups}


# Charts


def canvas(doc, title, xlabel, rows):
    fig, ax = plt.subplots(figsize=(8, 1.5 + 0.42 * rows), layout="constrained")
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if doc["provisional"]:
        fig.text(0.995, 0.005, "provisional run", ha="right", color=MUTED, fontsize=8)
    return fig, ax


def bars(doc, results, file, title, xlabel, groups, path, colours=None):
    """Median as a bar labelled with its value, range over the repetitions as a thin line.

    A failed percentile is drawn hollow, up to the timeout or beyond.
    """
    fig, ax = canvas(doc, title, xlabel, len(groups))
    spreads = {name: spread(runs, path) for name, runs in groups.items()}
    finite = [s[2] for s in spreads.values() if s and s[2] != float("inf")]
    if any(s and s[2] == float("inf") for s in spreads.values()):
        finite.append(doc["settings"]["timeout_ms"])
    limit = 1.18 * max(finite, default=1) or 1
    for y, (name, s) in enumerate(spreads.items()):
        if s is None:
            continue
        middle, low, high = (min(v, limit) for v in s)
        colour, failed = (colours or {}).get(name, BLUE), s[0] == float("inf")
        ax.barh(y, middle, height=0.6, color="white" if failed else colour, edgecolor=colour, linewidth=1.5)
        if high > low:
            ax.plot([low, high], [y, y], color=INK, linewidth=1)
        label = FAILED if failed else text(s[0])
        at, align = (limit * 0.99, "right") if failed else (high + limit * 0.01, "left")
        ax.text(at, y, label, va="center", ha=align, color=INK, fontsize=9)
    ax.set_xlim(0, limit)
    ax.set_yticks(range(len(groups)), groups, color=INK)
    ax.invert_yaxis()
    fig.savefig(results / file, dpi=150, facecolor="white")
    plt.close(fig)
    return f"![{title}]({file})\n"


# Sections


def overhead(doc, results):
    groups = dict(sorted(by_variant(doc).items(), key=lambda g: int(g[0])))
    columns = [
        ("Answered", "open.ok", ""),
        ("Latency P50 ms", "open.latency_ms.p50", ""),
        ("P99 ms", "open.latency_ms.p99", ""),
        ("Send lag P99 ms", "open.send_lag_ms.p99", ""),
        ("Generator CPU cores", "open.generator_cpu", ""),
    ]
    return figures(groups, columns, "Offered requests/s")


MAIN = ("individual", "fixed", "dynamic", "dynamic+length", "default")


def batching(doc, results):
    groups = by_variant(doc)
    main = ordered(groups, MAIN)
    if "default" in main:
        main["dynamic+length, 4096 tokens (default)"] = main.pop("default")
    sizes = {1: "individual", 4: "size=4", 16: "size=16", 32: "dynamic", 64: "size=64"}
    waits = {0: "wait=0", 10: "dynamic", 100: "wait=100"}
    size_sweep = {str(n): groups[v] for n, v in sizes.items() if v in groups}
    wait_sweep = {str(ms): groups[v] for ms, v in waits.items() if v in groups}
    slo = doc["settings"]["slo_ms"]

    def latency(phase):
        return [
            ("P50 ms", f"{phase}.latency_ms.p50", ""),
            ("P95 ms", f"{phase}.latency_ms.p95", ""),
            ("P99 ms", f"{phase}.latency_ms.p99", ""),
            ("Timeouts", f"{phase}.timeouts", ""),
            ("Rejected", f"{phase}.rejected", ""),
            (f"Within {slo} ms", f"{phase}.within_slo_share", "%"),
            ("Mean batch", f"{phase}.interactive.mean_batch_size", ""),
        ]

    saturated = [
        ("Short texts/s", "short.throughput_rps", ""),
        ("Mixed texts/s", "mixed.throughput_rps", ""),
        ("Padding, short", "short.interactive.padding_share", "%"),
        ("Padding, mixed", "mixed.interactive.padding_share", "%"),
        ("Mean batch, mixed", "mixed.interactive.mean_batch_size", ""),
    ]
    sweep = [("Saturated texts/s", "short.throughput_rps", ""), *latency("high")]
    low, high = doc["calibration"]["low_rps"], doc["calibration"]["high_rps"]
    out = []
    if short := {r["variant"]: r["not_full"] for r in doc["runs"] if r["not_full"]}:
        out.append(f"**Batches were smaller than the variant's name says:** {short}\n")
    out += ["Saturated, 128 requests outstanding:\n", figures(main, saturated)]
    out += [f"Offered {low} short texts/s:\n", figures(main, latency("low"))]
    out += [f"Offered {high} short texts/s:\n", figures(main, latency("high"))]
    out += ["By `max_batch_size`, `max_wait_ms` 10:\n", figures(size_sweep, sweep, "max_batch_size")]
    out += ["By `max_wait_ms`, `max_batch_size` 32:\n", figures(wait_sweep, latency("high"), "max_wait_ms")]
    out.append(
        bars(doc, results, "batching_short.png", "Saturated throughput, short texts", "texts per second, one worker",
             main, "short.throughput_rps")
    )  # fmt: skip
    out.append(
        bars(doc, results, "batching_mixed.png", "Saturated throughput, mixed lengths", "texts per second, one worker",
             main, "mixed.throughput_rps")
    )  # fmt: skip
    return "\n".join(out)


def scheduling(doc, results):
    groups = by_variant(doc)
    policies = ordered(groups, ("fifo", "priority", "weighted (batches)", "weighted (tokens)", "deadline"))
    knobs = {"weighted (tokens), cap 4096": groups.get("weighted (tokens)")} | {
        k: v for k, v in groups.items() if k not in policies
    }
    knobs = dict(sorted((k, v) for k, v in knobs.items() if v))
    slo = doc["settings"]["slo_ms"]
    columns = [
        ("P50 ms", "open.latency_ms.p50", ""),
        ("P95 ms", "open.latency_ms.p95", ""),
        ("P99 ms", "open.latency_ms.p99", ""),
        ("Offered", "open.offered", ""),
        ("Timeouts", "open.timeouts", ""),
        ("Rejected", "open.rejected", ""),
        (f"Goodput/s within {slo} ms", "open.goodput_rps", ""),
        ("Background items/s in window", "job.items_per_s_in_window", ""),
        ("Job completion s", "job.completion_s", ""),
    ]
    c = doc["calibration"]
    intro = (
        f"Offered {c['interactive_rps']} short texts/s and a burst of {doc['settings']['burst']}, against a job "
        f"of {c['job_items']} documents. A background batch takes {c['background_batch_ms'] / 1000:.2f} s "
        "without other load and is not preempted.\n"
    )
    out = [intro, figures(policies, columns, "Policy")]
    if len(knobs) > 1:
        out += ["Batch cap and reserved worker, all with weighted (tokens):\n", figures(knobs, columns)]
    for file, title, xlabel, path in (
        ("scheduling_p95.png", "Interactive P95 latency by policy", "ms, failed requests rank last",
         "open.latency_ms.p95"),
        ("scheduling_goodput.png", f"Interactive goodput within {slo} ms by policy", "requests per second",
         "open.goodput_rps"),
        ("scheduling_background.png", "Background throughput under interactive load", "documents per second",
         "job.items_per_s_in_window"),
    ):  # fmt: skip
        out.append(bars(doc, results, file, title, xlabel, policies, path, POLICY_COLOURS))
    return "\n".join(out)


def overload(doc, results):
    groups = dict(sorted(by_variant(doc).items(), key=lambda g: (g[1][0]["load"], g[1][0]["before"])))
    columns = [
        ("Offered/s", "open.offered_rps", ""),
        ("Answered in time/s", "open.goodput_rps", ""),
        ("Of capacity", "goodput_of_capacity", "%"),
        ("Short texts answered", "answered_short", "%"),
        ("Long texts answered", "answered_long", "%"),
        ("P50 ms", "open.latency_ms.p50", ""),
        ("P95 ms", "open.latency_ms.p95", ""),
        ("Timeouts", "open.timeouts", ""),
        ("Rejected", "open.rejected", ""),
        ("Requests in the whole run", "requests", ""),
        ("Dropped before running", "expired", ""),
        ("Run for nothing", "stale", ""),
    ]
    capacity, title = doc["calibration"]["capacity_rps"], "Requests answered in time, by offered load"
    colours = {name: ORANGE for name in groups if name.endswith("before")}
    chart = bars(doc, results, "overload.png", title, "requests per second, one worker", groups,
                 "open.goodput_rps", colours)  # fmt: skip
    intro = (
        f"Mixed texts, timeout {doc['settings']['timeout_ms']} ms, measured capacity {capacity} texts/s.\n"
    )
    return "\n".join([intro, figures(groups, columns, "Load"), chart])


def scaling(doc, results):
    groups = by_variant(doc)
    counts = doc["settings"]["workers"]
    out = []
    for kind, label in (("long", "documents"), ("short", "queries")):
        rows, base = [], None
        for n in counts:
            runs = groups.get(f"{kind} x{n}")
            if not runs or spread(runs, "rate.items_per_s") is None:
                continue  # fewer than three batches in a window, only possible on a very slow machine
            rate = spread(runs, "rate.items_per_s")[0]
            speed = spread(runs, "background.tokens_per_busy_s")[0]
            if n == counts[0]:
                base = (rate, speed)
            rows.append(
                [
                    n,
                    cell(runs, "rate.items_per_s"),
                    f"{rate / base[0]:.2f}x" if base else "–",
                    f"{rate / base[0] / n:.0%}" if base else "–",
                    cell(runs, "busy_share", "%"),
                    f"{speed / base[1]:.0%}" if base else "–",
                    cell(runs, "background.mean_batch_size"),
                ]
            )
        header = ["Workers", "Items/s", "Speedup", "Parallel efficiency", "Time spent computing",
                  "Speed while computing, against one worker", "Mean batch"]  # fmt: skip
        out += [f"Background job of {label}:\n", table(header, rows)]
        shown = {str(n): groups[f"{kind} x{n}"] for n in counts if f"{kind} x{n}" in groups}
        title = f"Background throughput by number of workers, {label}"
        out.append(
            bars(doc, results, f"scaling_{kind}.png", title, "items per second", shown, "rate.items_per_s")
        )
    return "\n".join(out)


def faults(doc, results):
    names = [
        ("Items", "items"),
        ("Passed all checks", "passed"),
        ("Missing results", "missing_results"),
        ("Duplicate results", "duplicate_results"),
        ("Result rows changed after commit", "result_rows_changed_later"),
        ("Executions started", "executions_started"),
        ("Items run more than once", "items_retried"),
        ("Most attempts for one item", "max_attempts"),
        ("Stale items reported", "stale_items_reported"),
        ("Job duration s", "duration_s"),
        ("Lowest cosine against undisturbed run", "embeddings_vs_undisturbed.min_cosine"),
        ("Largest difference of one component", "embeddings_vs_undisturbed.max_abs_difference"),
    ]
    titles = [f"{r['variant']} #{r['rep'] + 1}" for r in doc["runs"]]

    def show(value):
        if value is None:
            return "–"
        if isinstance(value, bool):
            return "yes" if value else "NO"
        return f"{value:.7g}" if isinstance(value, float) else value

    rows = [[title, *(show(dig(r["checks"], path)) for r in doc["runs"])] for title, path in names]
    rows.insert(1, ["Kills", *(len(r["events"]) for r in doc["runs"])])
    out = [table(["Check", *titles], rows)]
    for target, columns in (
        ("worker", ("held_items", "first_reassigned_after_s", "all_reassigned_after_s")),
        ("control", ("held_items", "held_items_run_again", "ready_after_s", "first_commit_after_s")),
    ):
        events = [
            (t, e) for t, r in zip(titles, doc["runs"]) for e in r["events"] if e["target"].startswith(target)
        ]
        if events:
            header = ["Run", "Killed", *(c.replace("_", " ") for c in columns)]
            rows = [
                [t, e["target"], *("–" if (v := e.get(c)) is None else text(v) for c in columns)]
                for t, e in events
            ]
            out.append(table(header, rows))
    return "\n".join(out)


def runtimes(doc, results):
    groups = ordered(by_variant(doc), doc["settings"]["runtimes"])
    columns = [
        ("Short texts/s", "short.throughput_rps", ""),
        ("Mixed texts/s", "mixed.throughput_rps", ""),
        ("P50 ms", "open.latency_ms.p50", ""),
        ("P95 ms", "open.latency_ms.p95", ""),
        ("P99 ms", "open.latency_ms.p99", ""),
        ("Timeouts", "open.timeouts", ""),
        ("Rejected", "open.rejected", ""),
        ("Lowest cosine", "embeddings_vs_first_runtime.min_cosine", ""),
        ("Mean cosine", "embeddings_vs_first_runtime.mean_cosine", ""),
    ]
    c = doc["calibration"]
    out = [f"Latency at {c['offered_rps']} short texts/s; cosines against {c['runtime']}.\n"]
    out.append(figures(groups, columns, "Runtime"))
    title = "Saturated throughput by runtime, short texts"
    out.append(
        bars(
            doc,
            results,
            "runtimes.png",
            title,
            "texts per second, one worker",
            groups,
            "short.throughput_rps",
        )
    )
    return "\n".join(out)


def autoscaling(results):
    """The runs of autoscaling.py: one column per load, in it one line per overlay."""
    names = {"queue": "queue (KEDA)", "cpu": "CPU (HPA)"}
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in results.glob("*-autoscaling-*x.json")]
    if not docs:
        return None
    docs.sort(key=lambda d: (d["steps"][1]["rate"], d["overlay"] != "queue-autoscaling"))

    def show(value):
        return "–" if value is None else text(value)

    def share(doc, step, key):
        inside = [b for b in doc["buckets"] if 0 <= b["t"] - step["start"] < step["seconds"]]
        return text(sum(b[key] for b in inside) / sum(b["offered"] for b in inside), "%")

    lines = [
        [title, *(show(d["summary"][key]) for d in docs)]
        for title, key in (
            ("Decision to scale up after s", "scale_up_decided_s"),
            ("First new worker ready after s", "first_new_worker_ready_s"),
            ("Most workers ready", "peak_ready"),
            ("Most workers ready after s", "peak_ready_s"),
            ("Back at the minimum, s after the load fell", "back_to_start_s"),
        )
    ]
    for i, step in enumerate(docs[0]["steps"]):
        for title, key in (("answered", "ok"), (f"within {docs[0]['slo_ms']} ms", "within_slo")):
            lines.append([f"{step['name']}: {title}", *(share(d, d["steps"][i], key) for d in docs)])

    rates = sorted({d["steps"][1]["rate"] for d in docs})
    fig, axes = plt.subplots(
        2,
        len(rates),
        figsize=(5 * len(rates), 5),
        sharex=True,
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    for column, rate in enumerate(rates):
        top, bottom = axes[:, column]
        top.set_title(f"P95 of answered requests, ms ({rate:.0f}/s)", loc="left", color=INK, fontsize=11)
        bottom.set_title("Ready workers", loc="left", color=INK, fontsize=11)
        for doc in (d for d in docs if d["steps"][1]["rate"] == rate):
            kind = doc["overlay"].split("-")[0]
            colour = {"queue": BLUE, "cpu": ORANGE}[kind]
            buckets = [b for b in doc["buckets"] if b["ok"]]
            top.plot(
                [b["t"] for b in buckets], [b["p95_ms"] for b in buckets], color=colour, label=names[kind]
            )
            seconds, _, ready = zip(*doc["replicas"], strict=True)
            bottom.step(seconds, ready, where="post", color=colour)
        high = docs[0]["steps"][1]
        for ax in (top, bottom):
            ax.axvspan(high["start"], high["start"] + high["seconds"], color=GRID, alpha=0.5, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=MUTED, length=0)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_ylim(0)
        bottom.set_xlabel("seconds; the high load is shaded", color=MUTED)
    axes[0][-1].legend(frameon=False, loc="upper right")
    fig.savefig(results / "autoscaling.png", dpi=150, facecolor="white")
    plt.close(fig)
    header = ["", *(f"{d['steps'][1]['rate']:.0f}/s, {names[d['overlay'].split('-')[0]]}" for d in docs)]
    return f"{table(header, lines)}\n![Autoscaling](autoscaling.png)\n"


def render(results):
    intro = (
        "Generated by `python benchmarks/run.py report`. Values are the median over the repetitions, with the "
        "lowest and highest in parentheses. Failed requests rank as slower than every answered one, so a "
        f"percentile that falls on one reads “{FAILED}”.\n"
    )
    out = ["# Benchmark tables\n", intro]
    for section in (overhead, batching, scheduling, overload, scaling, faults, runtimes):
        path = results / f"{section.__name__}.json"
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        env, host = doc["environment"], doc["host_before"]
        out.append(f"## {section.__name__.capitalize()}\n")
        if doc["provisional"] or not doc["finished"]:
            reasons = [*(["short smoke run"] if doc["quick"] else []), *host["warnings"]]
            reasons += [] if doc["finished"] else ["not finished"]
            out.append(f"**Provisional, not for quoting:** {'; '.join(reasons)}.\n")
        out.append(
            f"{env['cpu']}, Docker VM with {env['docker']['cpus']} vCPUs and {env['docker']['memory_gb']} GB; "
            f"commit `{env['git_commit'][:7]}`{' with local changes' if env['git_dirty'] else ''}; "
            f"{env['started_at']}; {doc['duration_s'] / 60:.1f} min; host CPU {host['cpu_percent']:.0f}% busy before; "
            f"{'on AC power' if host['on_ac_power'] else 'on battery or unknown power'}.\n"
        )
        out.append(section(doc, results))
    if scaled := autoscaling(results):
        out += [
            "## Autoscaling\n",
            "One run of `autoscaling.py` per column, on Kind. The low load is 15 requests/s.\n",
            scaled,
        ]
    path = results / "tables.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"{path} written")
