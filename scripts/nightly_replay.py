#!/usr/bin/env python3
"""Drive one recorded MCP session for the nightly replay check.

Usage: nightly_replay.py WEYLC PROGRAM LOG

Starts `WEYLC mcp PROGRAM --log LOG`, performs the MCP handshake, inspects the graph,
submits a small schedule and waits for its result, then closes stdin. The workflow then
runs `WEYLC replay LOG`, which re-executes every logged action and fails on any
difference in the result hashes.
"""
import json
import subprocess
import sys


def main() -> int:
    weylc, program, log = sys.argv[1:4]
    proc = subprocess.Popen(
        [weylc, "mcp", program, "--log", log],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    def send(msg):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    def recv(want_id):
        for line in proc.stdout:
            reply = json.loads(line)
            if reply.get("id") == want_id:
                if "error" in reply:
                    raise SystemExit(f"request {want_id} failed: {reply['error']}")
                return reply["result"]
        raise SystemExit(f"server closed before answering request {want_id}")

    def call(rid, name, arguments):
        send({"jsonrpc": "2.0", "id": rid, "method": "tools/call",
              "params": {"name": name, "arguments": arguments}})
        result = recv(rid)
        if result.get("isError"):
            raise SystemExit(f"{name} refused: {result.get('content')}")
        return result["structuredContent"]

    send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                     "clientInfo": {"name": "nightly-replay", "version": "0"}}})
    recv(1)
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    graph = call(2, "weyl.graph.inspect", {})["graph"]
    submitted = call(3, "weyl.schedule.submit", {
        "schema": "weyl.action",
        "kind": "schedule.submit",
        "graph": graph,
        "plan": [
            {"node": "cluster.eval", "params": {"order": 4, "alt_order": 2}},
            {"node": "oracle.ed", "params": {"size_l": 4, "order": 2}},
        ],
        "rationale": "nightly replay",
        "budget": {"wall_minutes": 5},
    })
    result = submitted["result"]
    call(4, "weyl.run.telemetry", {"run_id": submitted["run_id"]})
    proc.stdin.close()
    status = proc.wait()
    if result.get("status") != "completed":
        raise SystemExit(f"nightly schedule did not complete: {result}")
    return status


if __name__ == "__main__":
    sys.exit(main())
