"""Benchmark-side tool bridge for the SuperNav agent; shared RGB codec and online observations only.

The agent's MCP server reaches this loopback HTTP endpoint. Requests are queued and
executed on the caller's thread, so the simulator is only touched from the thread
that owns it. Only public observations and the documented navigation result cross
this boundary; task targets, routes and scoring stay in the benchmark.
"""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import time

import numpy as np

from LivinPolicyLab.utils.process_data import encode_image_bit

from .geometry import GeometrySettings

VIEWS = ("front", "right", "back", "left")


class ToolError(ValueError):
    """A rejected tool call; reported to the agent, not a benchmark failure."""


class LivinBridge:
    def __init__(self, task_env, *, native_geometry_source, trace_path, geometry,
                 views=VIEWS, jpeg_quality=90, clock=time.monotonic, action_limits=None,
                 native_turn_tolerance_degrees=None, merge_collinear_path=False):
        if tuple(views) != VIEWS:
            raise ValueError("The SuperNav four-view protocol requires front, right, back and left")
        self.geometry_backend = 'collision'
        self.native_geometry_source = native_geometry_source
        self.native_turn_tolerance_degrees = native_turn_tolerance_degrees
        if type(merge_collinear_path) is not bool:
            raise ValueError('merge_collinear_path must be boolean')
        self.merge_collinear_path = merge_collinear_path
        if not native_geometry_source or trace_path is None or geometry is None:
            raise ValueError('Native geometry requires native Skills, collision queries and an artifact directory')
        self.last_execution_event = None
        self.action_limits = action_limits
        self.initialized = False
        self.initialized_connections = set()
        self.last_execution_xy = None
        self.stage_generation = 0
        self.geometry = GeometrySettings.from_config(geometry) if geometry is not None else None
        self.vision = None
        self.task_env = task_env
        self.jpeg_quality = int(jpeg_quality)
        self.clock = clock
        self.requests = queue.Queue()
        self.observation_id = None
        self.observation_count = 0
        self.actions = 0
        self.tool_calls = 0
        self.stop_called = False
        self.fresh = False
        self.instruction = None
        self.trace = open(trace_path, "a", encoding="utf-8") if trace_path else None
        self.server = None
        self.thread = None
        self.finished = threading.Event()

    # HTTP side: runs on the server thread and only queues work.
    def start(self, port=0):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, body):
                content = json.dumps(body, allow_nan=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                if self.path == "/healthz":
                    self.send(200, dict(ok=True, state="ready", views=list(VIEWS), success_scoring="withheld"))
                else:
                    connection = self.headers.get('X-Livin-Connection')
                    self.send(*bridge.submit("GET", self.path, {'connection_id': connection} if connection else None))

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 <= length <= 16384:
                        raise ValueError("Invalid request size")
                    body = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("Request body must be a JSON object")
                except ValueError as exc:
                    self.send(400, dict(error=str(exc)))
                    return
                self.send(*bridge.submit("POST", self.path, body))

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, name="supernav-bridge", daemon=True)
        self.thread.start()
        return self.server.server_address[1]

    def submit(self, method, path, body):
        if self.finished.is_set():
            # Execution has ended; never touch the simulator from this thread.
            return 400, dict(error="Episode is terminal", terminal=True)
        reply = queue.Queue(maxsize=1)
        self.requests.put((method, path, body, reply))
        while True:
            try:
                return reply.get(timeout=.2)
            except queue.Empty:
                if self.finished.is_set():
                    return 400, dict(error="Episode is terminal", terminal=True)

    # Simulator side: runs on the caller's thread.
    def serve(self, keep_running, poll_s=0.2):
        """Execute queued tool calls until keep_running() is false or the episode ends."""
        try:
            while keep_running() and not self.task_env.is_episode_end():
                try:
                    method, path, body, reply = self.requests.get(timeout=poll_s)
                except queue.Empty:
                    continue
                try:
                    reply.put(self.handle(method, path, body))
                except Exception:
                    reply.put((500, dict(error="Simulator/observation failure; episode aborted", terminal=True)))
                    raise
        finally:
            if self.task_env.is_episode_end():
                self.write_continuation(dict(terminal=True))
            self.finished.set()
            self.drain()

    def drain(self):
        """Answer requests that arrive after execution has finished."""
        while True:
            try:
                method, path, body, reply = self.requests.get_nowait()
            except queue.Empty:
                return
            reply.put((400, dict(error="Episode is terminal", terminal=True)))

    def handle(self, method, path, body):
        started = self.clock()
        record = dict(method=method, path=path, args=body, wall_time=time.time())
        try:
            self.tool_calls += 1
            if path != '/observation' and not self.initialized:
                raise ToolError('Call hab_init_scene once before navigation or close')
            if method == "GET" and path == "/observation":
                connection = (body or {}).get('connection_id')
                if self.initialized and (
                        not self.stage_generation or not connection or connection in self.initialized_connections):
                    raise ToolError('Scene already initialized; use the latest tool observation')
                result = self.observe()
                self.initialized = True
                self.initialized_connections.add(connection)
            elif method == 'POST' and path == '/native_visual_point':
                if not self.native_geometry_source:
                    raise ToolError('Native visual-point backend is not enabled')
                if self.terminal() or not self.fresh:
                    raise ToolError('A current nonterminal observation is required')
                from .native_geometry import navigate
                result = navigate(self, body, self.native_geometry_source, Path(self.trace.name).parent/'native_geometry')
            elif method == 'POST' and path == '/native_turn':
                if not self.native_geometry_source:
                    raise ToolError('Native geometry backend is not enabled')
                from .native_geometry import turn
                result = turn(self, body, self.native_geometry_source)
            elif method == "POST" and path == "/stop":
                result = self.stop(body)
            elif method == "POST" and path in ("/navigate", "/claim"):
                raise ToolError("This tool is not available in the Livin deployment")
            else:
                raise ToolError(f"Unknown endpoint {method} {path}")
            status = 200
        except ToolError as exc:
            status, result = 400, dict(error=str(exc))
        record.update(status=status, seconds=self.clock() - started,
                      result={k: v for k, v in result.items() if k not in ("images", "overlay_image", "overlay_png")})
        if self.trace is not None:
            self.trace.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self.trace.flush()
        return status, result

    def terminal(self):
        return self.stop_called or self.task_env.is_episode_end()

    def observe(self):
        if self.terminal():
            return dict(terminal=True, observation_id=self.observation_id, success_scoring="withheld")
        obs = self.task_env.get_obs()
        instruction = obs.get("instruction")
        if not isinstance(instruction, str) or not instruction:
            raise RuntimeError("Observation lacks a nonempty instruction")
        if self.instruction is not None and instruction != self.instruction:
            raise RuntimeError("Instruction changed within an episode")
        self.instruction = instruction
        images = {}
        for view in VIEWS:
            rgb = obs["vision"][view]["color"]
            images[view] = base64.b64encode(encode_image_bit(rgb, quality=self.jpeg_quality)).decode("ascii")
        self.vision = {name: {key: np.array(value, copy=True) for key, value in obs["vision"][name].items()}
                       for name in VIEWS}
        self.observation_count += 1
        self.observation_id = f"obs-{self.observation_count:04d}"
        self.fresh = True
        result = dict(instruction=instruction, observation_id=self.observation_id, views=list(VIEWS),
                    view_refs={view: f"{self.observation_id}:{view}" for view in VIEWS},
                    images=images, action_index=self.actions, terminal=False, success_scoring="withheld")
        return result




    def execute(self, trajectory, *, action_limits=None, observation_only=False):
        if self.terminal():
            raise ToolError("Episode is terminal")
        if not self.fresh:
            self.observe()
        self.actions += 1
        self.fresh = False
        limits = action_limits if action_limits is not None else self.action_limits
        kwargs = {'action_limits': limits} if limits is not None else {}
        event = self.task_env.take_action({"trajectory": trajectory, "stop": False}, **kwargs)
        self.last_execution_event = event
        self.last_execution_xy = event.get('action_end_base_xy') if isinstance(event, dict) else None
        if observation_only:
            return self.observe()
        reason = event.get("event") if isinstance(event, dict) else None
        feedback = {}
        if isinstance(event, dict):
            feedback = dict(steps_executed=event.get('action_control_steps'),
                            displacement_m=event.get('displacement_m'))
        if self.terminal():
            return dict(executed=True, execution_event=reason, terminal=True,
                        action_index=self.actions, success_scoring="withheld", **feedback)
        return dict(self.observe(), executed=True, execution_event=reason, **feedback)

    def stop(self, body=None):
        body = body or {}
        if body.get('outcome') not in (None, 'achieved', 'blocked'):
            raise ToolError('outcome must be achieved or blocked')
        closed = dict(closed=True, outcome=body.get('outcome'), reason=body.get('reason', ''))
        if self.terminal():
            raise ToolError("Episode is terminal")
        if not self.fresh:
            self.observe()
        event = self.task_env.take_action({"trajectory": [], "stop": True})
        if isinstance(event, dict) and event.get("event") == "stage_complete":
            self.initialized = False
            self.initialized_connections.clear()
            self.instruction = None  # Explicit stage boundary authorizes a new instruction.
            self.fresh = False
            result = dict(self.observe(), stopped=True, stage_complete=True, stage_index=event["stage_index"], **closed)
            self.stage_generation += 1
            self.write_continuation(result)
            return result
        self.stop_called = True
        self.write_continuation(dict(terminal=True))
        return dict(stopped=True, terminal=True, action_index=self.actions, success_scoring="withheld", **closed)

    def write_continuation(self, result):
        if self.trace is not None:
            path = Path(self.trace.name).parent / 'stage_continuation.json'
            pending = path.with_suffix('.tmp')
            write_json(pending, dict(generation=self.stage_generation, terminal=result['terminal'],
                                     instruction=result.get('instruction')))
            pending.replace(path)

    def close(self):
        self.finished.set()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        if self.trace is not None:
            self.trace.close()
            self.trace = None

    def summary(self):
        return dict(actions=self.actions, tool_calls=self.tool_calls, observations=self.observation_count,
                    stop_called=self.stop_called, movement="visual_point")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
