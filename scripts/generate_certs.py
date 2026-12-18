"""TLS/SSL Certificate Provisioner for WinGo Services.

Generates self-signed X.509 server certificate (certs/server.crt) and RSA private key
(certs/server.key) via the OpenSSL CLI across Windows and Linux/macOS.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CERTS_DIR = PROJECT_ROOT / "certs"


def generate_certificates(
    certs_dir: Optional[Path] = None,
    subject: str = "localhost",
    valid_days: int = 365,
) -> dict[str, Path]:
    target_dir = certs_dir or CERTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    crt_path = target_dir / "server.crt"
    key_path = target_dir / "server.key"

    if crt_path.exists() and key_path.exists():
        return {"cert": crt_path, "key": key_path}

    openssl_bin = shutil.which("openssl")
    if openssl_bin:
        cmd = [
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "rsa:4096",
            "-keyout",
            str(key_path),
            "-out",
            str(crt_path),
            "-days",
            str(valid_days),
            "-nodes",
            "-subj",
            f"/CN={subject}",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return {"cert": crt_path, "key": key_path}

    raise RuntimeError(
        "OpenSSL binary ('openssl') was not found on PATH; cannot generate valid X.509 certificate and RSA PEM key."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="WinGo Enterprise TLS Certificate Generator")
    parser.add_argument("--subject", default="localhost", help="Certificate domain subject")
    parser.add_argument("--days", type=int, default=365, help="Validity duration in days")
    args = parser.parse_args()

    res = generate_certificates(subject=args.subject, valid_days=args.days)
    print(f"[OK] Enterprise TLS certificates ready:\n     Certificate: {res['cert']}\n     Private Key: {res['key']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
