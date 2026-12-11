"""Run an owned policy process until the controller's stdin lease expires.

Used over SSH by Livin's pretest controller. No daemon, PID-file kill, or borrowed
service: EOF, STOP, signals, a dead child, or 60 seconds without a heartbeat all
tear down the process group created here. Output is an exclusive run directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import subprocess
import sys
import time


def stop_group(process, grace=15):
    if process is None:
        return
    # Descendants can survive a failed group leader; always signal our group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(.1)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--env-json', default='{}')
    parser.add_argument('--lease-seconds', type=float, default=60)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not 0 < args.lease_seconds <= 600:
        parser.error('A command and a lease in (0, 600] seconds are required')
    # Refuse occupied ports before launching any heavyweight model.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', args.port))
    args.output.mkdir(parents=True, exist_ok=False)
    repository = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=repository).split(b'\0')
    hashes = {}
    for name in tracked:
        if not name:
            continue
        relative = os.fsdecode(name)
        path = repository / relative
        if path.is_file() and path.suffix in {'.py', '.yml', '.sh'}:
            hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output/'code_provenance.json').write_text(json.dumps(dict(
        head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repository, text=True).strip(),
        source_sha256=hashes), indent=2))
    env = os.environ.copy()
    env.update(json.loads(args.env_json))
    ready_path = (args.output / 'service.ready').resolve()
    env['LIVINPOLICYLAB_SERVICE_READY_PATH'] = str(ready_path)
    env['PYTHONUNBUFFERED'] = '1'
    child = None
    stopping = False
    def interrupted(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    reason = 'controller_stop'
    try:
        with (args.output / 'service.log').open('x') as log:
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            (args.output / 'launch.json').write_text(json.dumps(dict(
                command=command, pid=child.pid, started_unix_ns=time.time_ns(),
                cuda_visible_devices=env.get('CUDA_VISIBLE_DEVICES'),
            ), indent=2))
            print(json.dumps(dict(event='started', pid=child.pid, output=str(args.output))), flush=True)
            selector = selectors.DefaultSelector()
            selector.register(sys.stdin, selectors.EVENT_READ)
            last_lease = time.monotonic()
            ready = False
            pending = b''
            while not stopping:
                if child.poll() is not None:
                    reason = 'service_exit'
                    break
                if time.monotonic() - last_lease > args.lease_seconds:
                    reason = 'lease_expired'
                    break
                if selector.select(timeout=.2):
                    data = os.read(sys.stdin.fileno(), 4096)
                    if not data:
                        reason = 'controller_eof'
                        break
                    pending += data
                    while b'\n' in pending:
                        line, pending = pending.split(b'\n', 1)
                        if line == b'PING':
                            last_lease = time.monotonic()
                        elif line == b'STOP':
                            stopping = True
                        else:
                            raise ValueError('Unknown lease command')
                if not ready and ready_path.exists():
                    print(json.dumps(dict(event='ready', server_instance_id=ready_path.read_text())), flush=True)
                    ready = True
            selector.close()
    finally:
        stop_group(child)
        result = dict(event='exit', reason=reason, returncode=child.returncode if child else None)
        (args.output / 'service_result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
