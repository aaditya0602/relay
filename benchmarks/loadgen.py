"""Load generator. Runs inside the bench network, reads a plan on stdin and writes every request to stdout.

Standard library only, because it runs in the worker image. A plan is a list of phases:

  {"mode": "open", "warm": 2, "seconds": 10, "arrivals": [0.01, ...], "inputs": [3, ...], "timeout_ms": 5000}
  {"mode": "closed", "warm": 2, "seconds": 10, "concurrency": 256, "inputs": [...], "timeout_ms": 60000}

Open phases send at the given offsets whatever happens to earlier requests. Closed phases keep a fixed
number of requests outstanding and only serve to find the saturation throughput.
"""

import asyncio
import json
import resource
import sys
import time

HOST, PORT = "control-plane", 8080
COLUMNS = ("scheduled", "sent", "finished", "status", "queue_ms", "batch_size", "input")
MAX_IDLE_S = 60  # the server closes connections that were idle for two minutes
CLIENT_GRACE_S = 5  # the server enforces timeout_ms; this only catches a server that never answers


class Client:
    """Keep-alive HTTP/1.1 client. httpx needs milliseconds of CPU per request, this one microseconds."""

    def __init__(self, host, port, key):
        self.host, self.port, self.key = host, port, key
        self.idle = []

    async def request(self, method, path, body=b""):
        while self.idle and time.monotonic() - self.idle[0][2] > MAX_IDLE_S:
            self.idle.pop(0)[1].close()
        if self.idle:
            reader, writer, _ = self.idle.pop()
        else:
            reader, writer = await asyncio.open_connection(self.host, self.port, limit=1 << 22)
        reusable = False
        try:
            writer.write(
                f"{method} {path} HTTP/1.1\r\nHost: {self.host}\r\nAuthorization: Bearer {self.key}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            head = await reader.readuntil(b"\r\n\r\n")
            status = int(head[9:12])
            headers = head.lower()
            if b"transfer-encoding: chunked" in headers:
                chunks = []
                while size := int(await reader.readuntil(b"\r\n"), 16):
                    chunks.append((await reader.readexactly(size + 2))[:-2])
                await reader.readexactly(2)
                payload = b"".join(chunks)
            else:
                at = headers.index(b"content-length:") + 15
                payload = await reader.readexactly(int(headers[at : headers.index(b"\r\n", at)]))
            reusable = b"connection: close" not in headers
            return status, payload
        finally:
            if reusable:
                self.idle.append((reader, writer, time.monotonic()))
            else:
                writer.close()


def fields(payload):
    """queue_ms and batch_size, without parsing the embedding in front of them."""
    try:
        tail = json.loads(b"{" + payload[payload.rindex(b'"latency_ms"') :])
        return tail["queue_ms"], tail["batch_size"]
    except (ValueError, KeyError):
        return None, None


async def run_phase(client, phase, bodies, base):
    rows = []
    scrapes = []

    def now():
        return time.monotonic() - base

    async def send(scheduled, i):
        sent = now()
        queue_ms = batch_size = None
        try:
            async with asyncio.timeout(phase["timeout_ms"] / 1000 + CLIENT_GRACE_S):
                status, payload = await client.request("POST", "/v1/inference", bodies[i])
            finished = now()
            if status == 200:
                queue_ms, batch_size = fields(payload)
        except TimeoutError:
            finished, status = now(), -1
        except (OSError, asyncio.IncompleteReadError):
            finished, status = now(), -2
        rows.append((scheduled, sent, finished, status, queue_ms, batch_size, i))

    async def scrape(at):
        await asyncio.sleep(max(0, at - now()))
        t = now()
        scrapes.append((t, (await client.request("GET", "/metrics"))[1].decode()))

    for i in range(len(bodies)):
        bodies[i] = bodies[i] if isinstance(bodies[i], bytes) else json.dumps(bodies[i]).encode()
    start = now() + 0.05
    window = (start + phase["warm"], start + phase["warm"] + phase["seconds"])
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(scrape(window[0]))
        tasks.create_task(scrape(window[1]))
        if phase["mode"] == "open":
            for offset, i in zip(phase["arrivals"], phase["inputs"], strict=True):
                if (delay := start + offset - now()) > 0:
                    await asyncio.sleep(delay)
                tasks.create_task(send(start + offset, i))
        else:
            order = iter(phase["inputs"] * 1000)

            async def loop():
                while True:
                    await send(now(), next(order))

            loops = [tasks.create_task(loop()) for _ in range(phase["concurrency"])]
            await asyncio.sleep(window[1] - now())
            for task in loops:  # hanging up makes the server drop what is still queued
                task.cancel()
    return {"window": window, "rows": rows, "metrics": sorted(scrapes)}


async def main():
    plan = json.load(sys.stdin)
    client = Client(plan.get("host", HOST), plan.get("port", PORT), plan["key"])
    base, epoch = time.monotonic(), time.time()
    out = {"epoch": epoch, "columns": COLUMNS, "phases": []}
    bodies = {}
    for phase in plan["phases"]:
        timeout = phase["timeout_ms"]
        if timeout not in bodies:
            bodies[timeout] = [
                {"model": plan["model"], "input": text, "timeout_ms": timeout} for text in plan["texts"]
            ]
        cpu = time.process_time()
        began = time.monotonic()
        result = await run_phase(client, phase, bodies[timeout], base)
        result["generator_cpu"] = (time.process_time() - cpu) / (time.monotonic() - began)
        out["phases"].append(result)
    out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    json.dump(out, sys.stdout)


async def null_server():
    """Answers at once with a body the size of a MiniLM response, to measure the generator alone."""
    body = (
        json.dumps({"embedding": [0.0123456789] * 384}).encode()[:-1]
        + b',"latency_ms":1.0,"queue_ms":0.0,"batch_size":1}'
    )
    reply = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)

    async def serve(reader, writer):
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).lower()
                at = head.index(b"content-length:") + 15
                await reader.readexactly(int(head[at : head.index(b"\r\n", at)]))
                writer.write(reply)
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 9000)
    await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(null_server() if "--null-server" in sys.argv else main())
