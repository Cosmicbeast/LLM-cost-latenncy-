"""Load test against a pretend model: how much time does the gateway add? Makes no paid calls.

    uv run gateway/loadtest.py --rates 10 50 100

Requests arrive at random moments, even if earlier ones are unfinished (docs/06-evaluation.md, section 12).
At each rate, every request goes both straight to the model and through the gateway, in the same mixed stream.
"""

import argparse
import multiprocessing
import random
import socket
import statistics
import tempfile
import time
from pathlib import Path

import anyio
import httpx2
import uvicorn


def run_fake(port: int, delay_s: float) -> None:
    from fake_backend import FakeBackend

    uvicorn.run(FakeBackend(delay_s).app, host="127.0.0.1", port=port, log_level="error")


def run_gateway(port: int, backend_port: int, folder: str) -> None:
    from server import HERE, Gateway, build_app, load_config, open_cache

    config = load_config(HERE / "gateway.toml")
    config["providers"]["gemini"].update(base_url=f"http://127.0.0.1:{backend_port}/v1", max_concurrent=1000, max_waiting=1000)
    config["limits"] = {"daily_usd": 1e9, "session_usd": 1e9}
    config["server"]["log"], config["cache"]["path"] = f"{folder}/log.jsonl", f"{folder}/cache.sqlite"
    uvicorn.run(build_app(Gateway(config, open_cache(config["cache"]), {"GEMINI_API_KEY": "none"})), host="127.0.0.1", port=port, log_level="error")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int) -> None:
    for _ in range(600):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise SystemExit("The test servers did not start.")


async def drive(ports: dict[str, int], rate: float, seconds: float, seed: int) -> dict[str, list]:
    rng = random.Random(seed)
    results = {name: [] for name in ports}

    async def one(client, name, due, number):
        # "id" is spelled in letters: digits would trip the number check and never reach the index.
        word = "".join(chr(97 + int(d)) for d in f"{seed}{number}")
        body = {"model": "gemini-helium", "messages": [{"role": "user", "content": f"Tell me about {word}"}]}
        try:
            answer = await client.post(f"http://127.0.0.1:{ports[name]}/v1/chat/completions", json=body)
            ok = answer.status_code == 200 and answer.headers.get("x-gateway-path", "model") == "model"
        except httpx2.HTTPError:
            ok = False
        # Counted from when it was due, so a late start is not hidden.
        results[name].append((time.perf_counter() - due, ok))

    limits = httpx2.Limits(max_connections=2000, max_keepalive_connections=2000)
    async with httpx2.AsyncClient(timeout=60, limits=limits) as client, anyio.create_task_group() as group:
        begin = due = time.perf_counter()
        number = 0
        while due < begin + seconds:
            await anyio.sleep(max(0, due - time.perf_counter()))
            for name in rng.sample(list(ports), len(ports)):
                group.start_soon(one, client, name, due, number)
            number += 1
            due += rng.expovariate(rate)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rates", type=float, nargs="+", default=[10, 50, 100], help="requests per second")
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--model-time", type=float, default=0.5, help="how long the pretend model takes")
    parser.add_argument("--target", type=float, default=0.7, help="an answer slower than this is late")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        ports = {"direct": free_port(), "gateway": free_port()}
        servers = [
            multiprocessing.Process(target=run_fake, args=(ports["direct"], args.model_time), daemon=True),
            multiprocessing.Process(target=run_gateway, args=(ports["gateway"], ports["direct"], folder), daemon=True),
        ]
        for server in servers:
            server.start()
        try:
            for port in ports.values():
                wait_for(port)
            anyio.run(drive, ports, 5, 1, 99)  # warm up
            print(f"{'rate/s':>7} {'path':<8}{'p50 ms':>8}{'p95 ms':>8}{'on time':>9}{'failed':>8}")
            for i, rate in enumerate(args.rates):
                for name, rows in anyio.run(drive, ports, rate, args.seconds, i + 1).items():
                    times = sorted(t for t, _ in rows)
                    p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
                    good = sum(ok and t <= args.target for t, ok in rows) / len(rows)
                    print(f"{rate:>7.0f} {name:<8}{statistics.median(times) * 1000:>8.0f}{p95 * 1000:>8.0f}"
                          f"{good:>9.0%}{sum(not ok for _, ok in rows):>8}")
        finally:
            for server in servers:
                server.terminate()
                server.join()


if __name__ == "__main__":
    main()
