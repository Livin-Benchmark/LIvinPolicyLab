"""Queue public benchmark calls onto the simulator owner thread."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading
import time
from urllib.request import Request, urlopen

import numpy as np
from LivinPolicyLab.utils.process_data import encode_image_bit, decode_image_bit


def pack_observation(obs, ended):
    result = {"instruction": obs["instruction"], "state": obs["state"], "ended": ended, "vision": {}}
    for name, view in obs["vision"].items():
        result["vision"][name] = {key: np.asarray(value).tolist() for key, value in view.items() if key != "color"}
        result["vision"][name]["color"] = base64.b64encode(encode_image_bit(view["color"])).decode("ascii")
    return result


class Transport:
    def __init__(self, url):
        self.url = url

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        # Physical requests are never retried after transport failure.
        with urlopen(Request(self.url + path, data=data, headers={"Content-Type": "application/json"}), timeout=3700) as response:
            result = json.load(response)
        for view in result["vision"].values():
            view["color"] = decode_image_bit(base64.b64decode(view["color"]))
        return result

    def observe(self):
        return self.request("/observation")

    def act(self, action):
        return self.request("/action", action)


class Bridge:
    def __init__(self, task_env, trace_path, max_requests=4000):
        self.env, self.max_requests = task_env, max_requests
        self.requests = queue.Queue()
        self.closed = threading.Event()
        self.trace = open(trace_path, "w", encoding="utf-8")
        self.count = 0
        self.cached = None
        self.server = None

    def start(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def handle_request(self):
                reply = queue.Queue(maxsize=1)
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 <= length <= 65536:
                        raise ValueError("Invalid request length")
                    body = json.loads(self.rfile.read(length)) if length else None
                    owner.requests.put((self.path, body, reply))
                    while not owner.closed.is_set():
                        try:
                            status, output = reply.get(timeout=.2)
                            break
                        except queue.Empty:
                            continue
                    else:
                        status, output = 503, {"error": "Bridge closed"}
                except ValueError as exc:
                    status, output = 400, {"error": str(exc)}
                content = json.dumps(output, allow_nan=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            do_GET = do_POST = handle_request

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def serve(self, process, timeout_s, exit_grace_s=30):
        deadline, ended_at = time.monotonic() + timeout_s, None
        while process.poll() is None:
            ended = self.env.is_episode_end()
            if ended and ended_at is None:
                ended_at = time.monotonic()
            if time.monotonic() >= deadline or (ended_at is not None and time.monotonic() - ended_at >= exit_grace_s):
                return
            try:
                path, action, reply = self.requests.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                self.count += 1
                if self.count > self.max_requests:
                    raise RuntimeError("OpenRUA bridge request budget exhausted")
                if path == "/action":
                    if ended:
                        raise RuntimeError("Episode already ended")
                    self.cached = None  # Invalidate before any potentially partial physical execution.
                    self.env.take_action(action)
                    self.trace.write(json.dumps({"request": self.count, "action": action}, allow_nan=False) + "\n")
                    self.trace.flush()
                elif path != "/observation" or action is not None:
                    raise ValueError("Unsupported bridge request")
                if self.cached is None:
                    self.cached = pack_observation(self.env.get_obs(), self.env.is_episode_end())
                self.cached["ended"] = self.env.is_episode_end()
                reply.put((200, self.cached))
            except Exception as exc:
                reply.put((500, {"error": str(exc)}))
                raise

    def close(self):
        self.closed.set()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=2)
        self.trace.close()
