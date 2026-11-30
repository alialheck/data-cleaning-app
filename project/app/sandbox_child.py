"""Runs one untrusted ``clean(value)`` function over a list of values.

Standalone on purpose: started as ``python -I -S sandbox_child.py`` with an
empty environment, it imports nothing from the application.  Reads one JSON
request on stdin, writes one JSON reply on stdout:

    in : {"code": "...", "values": ["..."], "seconds": 5, "memory_mb": 256}
    out: {"outputs": ["..." | null], "errors": {"index": "message"}}

On Linux every resource is capped before the code is even compiled: memory,
CPU time, open files (no new file can be opened), file writes and processes.
The code gets only allow-listed built-ins and three modules (see
``app.codecheck``, which the caller ran first).
"""

import json
import math
import re
import sys
import unicodedata

MAX_OUTPUT = 200

_SAFE = {name: getattr(__builtins__, name, None) if not isinstance(__builtins__, dict)
         else __builtins__.get(name)
         for name in ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int",
                      "isinstance", "len", "list", "max", "min", "range", "reversed",
                      "round", "set", "sorted", "str", "sum", "tuple", "zip", "ValueError",
                      "IndexError", "KeyError", "TypeError", "ZeroDivisionError")}


def _limit(seconds, memory_mb):
    try:
        import resource
    except ImportError:                      # Windows (tests only): no rlimits
        return
    mb = 1024 * 1024
    for name, value in (("RLIMIT_AS", memory_mb * mb), ("RLIMIT_CPU", seconds),
                        ("RLIMIT_FSIZE", 0), ("RLIMIT_NOFILE", 3), ("RLIMIT_NPROC", 0),
                        ("RLIMIT_CORE", 0)):
        if hasattr(resource, name):
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError):
                pass


def _reply(data):
    # no locale in an empty environment: write bytes, never the console encoding
    sys.stdout.buffer.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))


def main():
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    values = [str(v) for v in request["values"]]
    _limit(int(request.get("seconds", 5)) + 1, int(request.get("memory_mb", 256)))
    scope = {"__builtins__": _SAFE, "re": re, "math": math, "unicodedata": unicodedata}
    outputs, errors = [], {}
    try:
        exec(compile(request["code"], "<rule>", "exec"), scope)  # noqa: S102 - checked + caged
        clean = scope["clean"]
    except BaseException as exc:  # noqa: BLE001
        _reply({"fatal": f"{type(exc).__name__}: {exc}"[:300]})
        return
    for i, value in enumerate(values):
        try:
            out = clean(value)
            if not isinstance(out, str):
                raise TypeError(f"returned {type(out).__name__}, not text")
            if len(out) > MAX_OUTPUT:
                raise ValueError(f"returned more than {MAX_OUTPUT} characters")
            outputs.append(out)
        except BaseException as exc:  # noqa: BLE001 - MemoryError / RecursionError too
            outputs.append(None)
            errors[str(i)] = f"{type(exc).__name__}: {exc}"[:200]
    _reply({"outputs": outputs, "errors": errors})


if __name__ == "__main__":
    main()
