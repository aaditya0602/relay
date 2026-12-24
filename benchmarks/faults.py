"""Kills processes of the bench stack in the middle of a job and checks what the database ends up with."""

import time

import numpy as np

# The primary key of results alone would hide a result that was replaced. This records every write.
AUDIT = """
CREATE TABLE bench_audit (job_seq bigint, idx int, op text);
CREATE FUNCTION bench_audit() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
  INSERT INTO bench_audit VALUES (coalesce(NEW.job_seq, OLD.job_seq), coalesce(NEW.idx, OLD.idx), TG_OP);
  RETURN NULL; END $$;
CREATE TRIGGER bench_audit AFTER INSERT OR UPDATE OR DELETE ON results
  FOR EACH ROW EXECUTE FUNCTION bench_audit();
"""


def vectors(items):
    return np.array([i["embedding"] for i in items], dtype=np.float32)


def compare(got, want):
    cosine = (got * want).sum(1) / np.linalg.norm(got, axis=1) / np.linalg.norm(want, axis=1)
    return {
        "items": len(got),
        "max_abs_difference": float(np.abs(got - want).max()),
        "min_cosine": float(cosine.min()),
        "mean_cosine": float(cosine.mean()),
        "bit_identical": int((got == want).all(1).sum()),
        # What the comparison would show if results had been stored under the wrong item.
        "max_cosine_with_the_neighbour": float((got * np.roll(want, 1, axis=0)).sum(1).max()),
    }


def verify(stack, job, reference):
    """Checks the finished job by SQL and through the API. Returns the checks and the embeddings."""
    with stack.sql() as db:

        def one(query):
            return db.execute(query).fetchone()[0]

        checks = {
            "items": one("SELECT total FROM jobs"),
            "job_state": one("SELECT state FROM jobs"),
            "job_counter_completed": one("SELECT completed FROM jobs"),
            "missing_results": one(
                "SELECT count(*) FROM job_items i LEFT JOIN results r USING (job_seq, idx) WHERE r.idx IS NULL"
            ),
            "duplicate_results": one(
                "SELECT count(*) FROM (SELECT 1 FROM results GROUP BY job_seq, idx HAVING count(*) > 1) d"
            ),
            "unfinished_or_failed_items": one("SELECT count(*) FROM job_items WHERE state <> 'COMPLETED'"),
            "result_rows_written": one("SELECT count(*) FROM bench_audit WHERE op = 'INSERT'"),
            "result_rows_changed_later": one("SELECT count(*) FROM bench_audit WHERE op <> 'INSERT'"),
            "executions_started": one("SELECT sum(attempts)::int FROM job_items"),
            "items_retried": one("SELECT count(*) FROM job_items WHERE attempts > 1"),
            "max_attempts": one("SELECT max(attempts) FROM job_items"),
            "duration_s": one("SELECT extract(epoch FROM finished_at - created_at)::float8 FROM jobs"),
        }
    items, total = stack.results(job), checks["items"]
    checks["api_completed"] = sum(i["state"] == "COMPLETED" for i in items)
    checks["api_indices_complete"] = [i["index"] for i in items] == list(range(total))
    # Counted in the memory of the control plane, so reports from before a restart of it are missing.
    checks["stale_items_reported"] = int(stack.metrics()[("relay_items_total", "background", "stale")])
    got = vectors(items)
    checks["embeddings_vs_undisturbed"] = None if reference is None else compare(got, reference)
    checks["passed"] = (
        checks["job_state"] == "COMPLETED"
        and total
        == checks["job_counter_completed"]
        == checks["result_rows_written"]
        == checks["api_completed"]
        and checks["api_indices_complete"]
        and not checks["missing_results"]
        and not checks["duplicate_results"]
        and not checks["unfinished_or_failed_items"]
        and not checks["result_rows_changed_later"]
        and (reference is None or checks["embeddings_vs_undisturbed"]["min_cosine"] > 0.99999)
    )
    return checks, got


def held_by(db, container):
    """Items a container's worker is running, and the database clock. Worker ids contain the hostname."""
    held, at = db.execute(
        "SELECT array_agg(idx), clock_timestamp() FROM job_items WHERE state = 'RUNNING' AND worker_id LIKE %s",
        (f"w-{container}-%",),
    ).fetchone()
    return held or [], at


def kill_worker(stack, db, victim):
    """SIGKILL while the worker holds a batch; the container then starts again as a new worker."""
    container = stack.compose("ps", "-q", victim).strip()[:12]
    stack.wait(lambda: held_by(db, container)[0], f"{victim} to hold a batch", 60, 0.02)
    stack.docker("kill", victim)
    orphans, killed = held_by(db, container)
    stack.docker("start", victim)
    event = {"target": victim, "held_items": len(orphans)}
    if not orphans:
        return event  # it reported its batch before the signal arrived

    def ask(query):
        return db.execute(query, (orphans, killed)).fetchone()

    stack.wait(
        lambda: (
            ask("SELECT count(*) FROM job_items WHERE idx = ANY(%s) AND claimed_at > %s")[0] == len(orphans)
        ),
        "the lost items to be assigned again",
        60,
        0.05,
    )
    first, last = ask(
        "SELECT min(claimed_at), max(claimed_at) FROM job_items WHERE idx = ANY(%s) AND claimed_at > %s"
    )
    event["first_reassigned_after_s"] = (first - killed).total_seconds()
    event["all_reassigned_after_s"] = (last - killed).total_seconds()
    return event


def kill_control_plane(stack, db, down_s):
    stack.docker("kill", "control-plane")
    held, killed = db.execute(
        "SELECT coalesce(array_agg(idx), '{}'), clock_timestamp() FROM job_items WHERE state = 'RUNNING'"
    ).fetchone()
    time.sleep(down_s)
    stack.docker("start", "control-plane")
    stack.wait(lambda: stack.http.get("/readyz").status_code == 200, "the control plane", 60, 0.05)
    ready = db.execute("SELECT clock_timestamp()").fetchone()[0]

    def held_left():
        return db.execute(
            "SELECT count(*) FROM job_items WHERE idx = ANY(%s) AND state <> 'COMPLETED'", (held,)
        ).fetchone()[0]

    stack.wait(lambda: held_left() == 0, "the interrupted batches to finish", 60, 0.05)
    first_commit, first_claim, again = db.execute(
        "SELECT (SELECT min(created_at) FROM results WHERE created_at > %(at)s),"
        " (SELECT min(claimed_at) FROM job_items WHERE claimed_at > %(at)s),"
        " (SELECT count(*) FROM job_items WHERE idx = ANY(%(held)s) AND claimed_at > %(at)s)",
        {"at": killed, "held": held},
    ).fetchone()
    return {
        "target": "control-plane",
        "held_items": len(held),
        "held_items_run_again": again,
        "ready_after_s": (ready - killed).total_seconds(),
        "first_commit_after_s": (first_commit - killed).total_seconds(),
        "first_claim_after_s": (first_claim - killed).total_seconds() if first_claim else None,
    }
