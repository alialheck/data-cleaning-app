"""Serve the app:  ``python serve.py``

``HTTPS=off`` serves plain HTTP (fine while it listens on this PC only).

Uses ``TLS_CERT`` / ``TLS_KEY`` when set (a certificate from your organisation).
Otherwise it makes a self-signed certificate in ``TLS_DIR`` for localhost plus
the comma-separated ``HTTPS_HOSTS``, and renews it when it is close to expiring
or the hosts change.
"""

import ipaddress
import os
import re
import subprocess
from pathlib import Path

import uvicorn

from app.config import MAX_CONNECTIONS

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("HTTPS_PORT") or 8443)
DAYS, RENEW_SECONDS = 397, 30 * 24 * 3600
_HOST = re.compile(r"(\*\.)?[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*")


def subject_names(extra):
    names = ["DNS:localhost", "IP:127.0.0.1", "IP:::1"]
    for host in filter(None, (h.strip() for h in extra.split(","))):
        try:
            name = f"IP:{ipaddress.ip_address(host)}"
        except ValueError:
            if not _HOST.fullmatch(host):
                raise SystemExit(f"HTTPS_HOSTS: {host!r} is not a host name or IP address")
            name = f"DNS:{host}"
        if name not in names:
            names.append(name)
    return ",".join(names)


def _openssl(*args):
    try:
        return subprocess.run(["openssl", *args], capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        raise SystemExit("openssl was not found; set TLS_CERT and TLS_KEY instead")


def certificate(folder, names):
    """(certificate, key) paths, made or renewed if needed."""
    folder.mkdir(parents=True, exist_ok=True)
    cert, key, made_for = folder / "cert.pem", folder / "key.pem", folder / "hosts.txt"
    current = (cert.is_file() and key.is_file() and made_for.is_file()
               and made_for.read_text(encoding="utf-8") == names
               and _openssl("x509", "-in", str(cert), "-noout",
                            "-checkend", str(RENEW_SECONDS)).returncode == 0)
    if not current:
        old = os.umask(0o077)              # the key is readable by this user only
        try:
            made = _openssl(
                "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
                "-nodes", "-days", str(DAYS), "-subj", "/CN=Amel Data Cleaner",
                "-keyout", str(key), "-out", str(cert),
                "-addext", f"subjectAltName={names}",
                # trusting it must never let its key sign for other sites
                "-addext", "basicConstraints=critical,CA:FALSE",
                "-addext", "keyUsage=critical,digitalSignature",
                "-addext", "extendedKeyUsage=serverAuth")
            if made.returncode:
                raise SystemExit(f"could not make the HTTPS certificate:\n{made.stderr}")
            made_for.write_text(names, encoding="utf-8")
        finally:
            os.umask(old)
    return cert, key


def main():
    tls = {}
    if (os.environ.get("HTTPS") or "on").lower() not in ("off", "0", "false", "no"):
        cert, key = os.environ.get("TLS_CERT"), os.environ.get("TLS_KEY")
        if not (cert and key):
            cert, key = certificate(Path(os.environ.get("TLS_DIR") or ROOT / "data" / "tls"),
                                    subject_names(os.environ.get("HTTPS_HOSTS") or ""))
        tls = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    uvicorn.run("main:app", host=os.environ.get("HTTPS_BIND") or "127.0.0.1", port=PORT, **tls,
                proxy_headers=False,       # nothing in front of it to trust
                access_log=False,          # app/logs.py logs requests, without file names
                server_header=False, backlog=2048, timeout_keep_alive=15,
                limit_concurrency=MAX_CONNECTIONS, timeout_graceful_shutdown=20)


if __name__ == "__main__":
    main()
