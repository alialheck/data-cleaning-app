"""Where AI-written code runs: never in the application's own processes.

    api / worker  --(unix socket, JSON)-->  sandbox container  -->  child process
                                            (python -m app.sandbox)

The sandbox container has no network, no secrets, a read-only file system, a
user without privileges, and caps on memory, CPU and processes (see
docker-compose.yml).  Inside it, every request is statically checked again
(``app.codecheck``) and run in a fresh child process with resource limits and
an empty environment (``app/sandbox_child.py``).  The socket is the only way in;
the shared volume holds nothing but that socket, so one person's data is never
written where another request could read it.

Client modes (``run_code``):
* ``SANDBOX_SOCKET``  - path of the socket (production);
* ``SANDBOX_LOCAL=1`` - start the child directly on this machine.  For tests and
  development only: the walls of the container are missing;
* neither - ``SandboxUnavailable``: code rules are neither learned nor applied.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from app import codecheck

CHILD = Path(__file__).with_name("sandbox_child.py")
MAX_VALUES = 5000
MAX_VALUE_CHARS = 1000
MAX_SECONDS = 30
MAX_MEMORY_MB = 512
MAX_MESSAGE = 8 * 1024 * 1024
DEFAULT_SOCKET = "/run/sandbox/sandbox.sock"


class SandboxUnavailable(RuntimeError):
    """No sandbox to run code in: code rules are skipped, never run elsewhere."""


class SandboxError(RuntimeError):
    """The code could not run at all (static check, syntax, crash, time)."""


# --------------------------------------------------------------------------- #
# wire format: 4-byte length + JSON
# --------------------------------------------------------------------------- #
def _send(sock, data):
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)


def _recv(sock):
    head = _exactly(sock, 4)
    size = struct.unpack(">I", head)[0]
    if size > MAX_MESSAGE:
        raise SandboxError("message too large")
    return json.loads(_exactly(sock, size).decode("utf-8"))


def _exactly(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise SandboxError("connection closed")
        buf += chunk
    return buf


# --------------------------------------------------------------------------- #
# running one request (inside the sandbox, or locally in tests)
# --------------------------------------------------------------------------- #
def _checked(request):
    """A clean copy of the request, or SandboxError."""
    if not isinstance(request, dict) or not isinstance(request.get("code"), str):
        raise SandboxError("bad request")
    values = request.get("values")
    if (not isinstance(values, list) or len(values) > MAX_VALUES
            or not all(isinstance(v, str) and len(v) <= MAX_VALUE_CHARS for v in values)):
        raise SandboxError(f"values must be at most {MAX_VALUES} texts")
    problems = codecheck.check(request["code"])
    if problems:
        raise SandboxError("static check failed: " + "; ".join(problems[:5]))
    seconds = min(max(int(request.get("seconds", 5)), 1), MAX_SECONDS)
    memory = min(max(int(request.get("memory_mb", 256)), 64), MAX_MEMORY_MB)
    return {"code": request["code"], "values": values, "seconds": seconds, "memory_mb": memory}


# exit codes of a child stopped by its RLIMIT_CPU (SIGKILL at the hard limit,
# SIGXCPU at the soft one): a busy loop can reach it before the wall clock
_CPU_KILLED = (-9, -24)


def _run_child(request):
    request = _checked(request)
    env = {} if os.name != "nt" else {"SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(CHILD)],
            input=json.dumps(request, ensure_ascii=False).encode("utf-8"),
            capture_output=True, timeout=request["seconds"] + 3, env=env,
            cwd=tempfile.gettempdir())
    except subprocess.TimeoutExpired:
        raise SandboxError(f"ran longer than {request['seconds']} s") from None
    try:
        reply = json.loads(proc.stdout.decode("utf-8"))
    except ValueError:
        if proc.returncode in _CPU_KILLED:          # the CPU-time cap, not a crash
            raise SandboxError(f"ran longer than {request['seconds']} s of CPU time") from None
        raise SandboxError(
            f"the code ended the process (exit {proc.returncode}): "
            + proc.stderr.decode("utf-8", "replace")[-200:]) from None
    if "fatal" in reply:
        raise SandboxError(reply["fatal"])
    if len(reply.get("outputs", [])) != len(request["values"]):
        raise SandboxError("incomplete result")
    return reply


# --------------------------------------------------------------------------- #
# client
# --------------------------------------------------------------------------- #
def configured() -> bool:
    return bool(os.environ.get("SANDBOX_SOCKET")) or os.environ.get("SANDBOX_LOCAL") == "1"


def run_code(code, values, *, seconds=5, memory_mb=256):
    """``(outputs, errors)``: outputs[i] is the text ``clean(values[i])`` returned,
    or None where it raised (``errors[str(i)]`` says why)."""
    request = {"code": code, "values": list(values), "seconds": seconds,
               "memory_mb": memory_mb}
    path = os.environ.get("SANDBOX_SOCKET")
    if path:
        if not hasattr(socket, "AF_UNIX"):
            raise SandboxUnavailable("unix sockets are not available here")
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(seconds + 15)
                sock.connect(path)
                _send(sock, request)
                reply = _recv(sock)
        except (OSError, SandboxError) as exc:
            raise SandboxUnavailable(f"sandbox not reachable ({exc})") from exc
        if "fatal" in reply:
            raise SandboxError(reply["fatal"])
    elif os.environ.get("SANDBOX_LOCAL") == "1":
        reply = _run_child(request)
    else:
        raise SandboxUnavailable("no sandbox configured (SANDBOX_SOCKET)")
    return reply["outputs"], reply.get("errors", {})


# --------------------------------------------------------------------------- #
# server (runs in the sandbox container)
# --------------------------------------------------------------------------- #
def _not_dumpable():
    """Other processes of the same user (the code being run) cannot read this
    process's memory through /proc."""
    try:
        import ctypes
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)          # PR_SET_DUMPABLE = 0
    except Exception:  # noqa: BLE001 - not Linux
        pass


def serve(path=None, workers=2):
    import socketserver

    path = path or os.environ.get("SANDBOX_SOCKET") or DEFAULT_SOCKET
    _not_dumpable()
    busy = threading.BoundedSemaphore(workers)

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(MAX_SECONDS + 10)
            try:
                request = _recv(self.request)
                if request == {"ping": True}:
                    reply = {"ok": True}
                else:
                    with busy:
                        reply = _run_child(request)
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                reply = {"fatal": f"{type(exc).__name__}: {exc}"[:300]}
            try:
                _send(self.request, reply)
            except OSError:
                pass

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    if os.path.exists(path):
        os.unlink(path)
    with Server(path, Handler) as server:
        os.chmod(path, 0o600)
        print(f"sandbox listening on {path}", flush=True)
        server.serve_forever()


def ping(path=None) -> bool:
    path = path or os.environ.get("SANDBOX_SOCKET") or DEFAULT_SOCKET
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(3)
            sock.connect(path)
            _send(sock, {"ping": True})
            return _recv(sock) == {"ok": True}
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    if sys.argv[1:] == ["ping"]:
        sys.exit(0 if ping() else 1)
    serve()
