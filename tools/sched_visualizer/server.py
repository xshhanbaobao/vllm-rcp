# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
vLLM Scheduler Visualizer — standalone web server.

Reads JSONL trace files produced by the sched_tracer module and serves
a real-time visualization dashboard via WebSocket.

Usage:
    python -m tools.sched_visualizer \
        --trace-path /tmp/vllm_sched_trace_dp{rank}.jsonl \
        --dp-size 4 \
        --port 8899
"""

import argparse
import asyncio
import io
import json
import time
from pathlib import Path

try:
    import aiohttp
    from aiohttp import web
except ImportError:
    raise ImportError(
        "aiohttp is required for the visualizer server.\n"
        "Install it with: pip install aiohttp"
    )


class TraceFileReader:
    """Incrementally read new lines from a JSONL trace file (like tail -f)."""

    def __init__(self, path: str):
        self.path = path
        self._pos = 0
        self._ensure_file()

    def _ensure_file(self):
        p = Path(self.path)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()

    def read_new_events(self) -> list[dict]:
        events = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                # Detect file truncation or replacement (e.g. rm + recreate)
                f.seek(0, 2)  # seek to end
                file_size = f.tell()
                if file_size < self._pos:
                    # File was truncated or replaced — reset to start
                    self._pos = 0
                f.seek(self._pos)
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
                self._pos = f.tell()
        except FileNotFoundError:
            self._pos = 0  # File might be recreated later
        return events


class VisualizerServer:

    def __init__(self, trace_paths: list[str], dp_size: int, port: int,
                 poll_interval: float = 0.5):
        self.trace_paths = trace_paths
        self.dp_size = dp_size
        self.port = port
        self.poll_interval = poll_interval
        self.readers = [TraceFileReader(p) for p in trace_paths]
        self.clients: list[web.WebSocketResponse] = []
        self.all_events: list[dict] = []

    async def websocket_handler(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.clients.append(ws)

        # Send metadata first
        await ws.send_json({
            "event": "vis_metadata",
            "dp_size": self.dp_size,
            "ts": time.time(),
        })

        # Send all accumulated events to the new client
        for ev in self.all_events:
            try:
                await ws.send_json(ev)
            except Exception:
                break

        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.ERROR:
                    break
        finally:
            if ws in self.clients:
                self.clients.remove(ws)

        return ws

    async def index_handler(self, request):
        html_path = Path(__file__).parent / "index.html"
        return web.FileResponse(html_path)

    async def download_handler(self, request):
        """Download the current trace file(s) as JSONL.

        For dp_size==1: return the single file directly.
        For dp_size>1: combine all files, each line tagged with dp_rank.
        """
        combined = io.BytesIO()
        for path in self.trace_paths:
            p = Path(path)
            if p.exists():
                combined.write(p.read_bytes())
        combined.seek(0)
        data = combined.read()
        if not data:
            return web.Response(status=404, text="No trace data available")
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"vllm_trace_{ts}.jsonl"
        return web.Response(
            body=data,
            content_type="application/x-ndjson",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )

    async def upload_handler(self, request):
        """Upload a JSONL trace file and broadcast all events to clients."""
        reader = await request.multipart()
        field = await reader.next()
        if field is None:
            return web.Response(status=400, text="No file uploaded")

        data = await field.read(decode=False)
        text = data.decode("utf-8", errors="replace")

        events = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

        if not events:
            return web.Response(status=400, text="No valid events in file")

        # Clear server state and replace with uploaded data
        self.all_events.clear()
        self.all_events.extend(events)

        # Reset file readers so they don't re-send old data
        for reader_obj in self.readers:
            reader_obj._pos = 0

        # Broadcast reset + all events to connected clients
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json({
                    "event": "vis_reset",
                    "ts": time.time(),
                })
                for ev in events:
                    await ws.send_json(ev)
                await ws.send_json({
                    "event": "vis_load_complete",
                    "ts": time.time(),
                    "total_events": len(events),
                })
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.clients:
                self.clients.remove(ws)

        return web.json_response({
            "status": "ok",
            "events_loaded": len(events),
        })

    async def reset_handler(self, request):
        """Reset server state and notify clients to clear."""
        self.all_events.clear()
        for reader_obj in self.readers:
            reader_obj._pos = 0
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json({
                    "event": "vis_reset",
                    "ts": time.time(),
                })
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.clients:
                self.clients.remove(ws)
        return web.json_response({"status": "ok"})

    async def poll_traces(self):
        """Periodically read new trace events and broadcast to clients."""
        while True:
            new_events = []
            for reader in self.readers:
                new_events.extend(reader.read_new_events())

            if new_events:
                self.all_events.extend(new_events)
                dead_clients = []
                for ws in self.clients:
                    try:
                        for ev in new_events:
                            await ws.send_json(ev)
                    except Exception:
                        dead_clients.append(ws)
                for ws in dead_clients:
                    if ws in self.clients:
                        self.clients.remove(ws)

            await asyncio.sleep(self.poll_interval)

    async def start_background_tasks(self, app):
        app["poll_task"] = asyncio.create_task(self.poll_traces())

    async def cleanup_background_tasks(self, app):
        app["poll_task"].cancel()
        try:
            await app["poll_task"]
        except asyncio.CancelledError:
            pass

    def run(self):
        app = web.Application()
        app.router.add_get("/", self.index_handler)
        app.router.add_get("/ws", self.websocket_handler)
        app.router.add_get("/api/download", self.download_handler)
        app.router.add_post("/api/upload", self.upload_handler)
        app.router.add_post("/api/reset", self.reset_handler)

        # Serve static files if directory exists
        static_dir = Path(__file__).parent / "static"
        if static_dir.exists():
            app.router.add_static("/static/", static_dir)

        app.on_startup.append(self.start_background_tasks)
        app.on_cleanup.append(self.cleanup_background_tasks)

        print("=" * 50)
        print("  vLLM Scheduler Visualizer")
        print("=" * 50)
        print(f"  Trace files:")
        for p in self.trace_paths:
            print(f"    - {p}")
        print(f"  DP size:  {self.dp_size}")
        print(f"  URL:      http://localhost:{self.port}")
        print("=" * 50)
        web.run_app(app, port=self.port, print=None)


def main():
    parser = argparse.ArgumentParser(
        description="vLLM Scheduler Visualizer — "
                    "real-time scheduling timeline dashboard",
    )
    parser.add_argument(
        "--trace-path",
        type=str,
        default="/tmp/vllm_sched_trace_dp{rank}.jsonl",
        help="Trace file path pattern. Use {rank} as DP rank placeholder. "
             "(default: /tmp/vllm_sched_trace_dp{rank}.jsonl)",
    )
    parser.add_argument(
        "--dp-size",
        type=int,
        default=1,
        help="Number of data-parallel ranks. (default: 1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8899,
        help="HTTP port for the visualizer. (default: 8899)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.5,
        help="Trace file polling interval in seconds. (default: 0.5)",
    )
    args = parser.parse_args()

    trace_paths = []
    for rank in range(args.dp_size):
        trace_paths.append(args.trace_path.replace("{rank}", str(rank)))

    server = VisualizerServer(
        trace_paths, args.dp_size, args.port, args.poll_interval,
    )
    server.run()


if __name__ == "__main__":
    main()
