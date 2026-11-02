#!/usr/bin/env python3
"""Create .env from .env.example, filling every {{generate:<name>:<kind>}} with a random secret.

The same <name> always gets the same value (so the database password in SENTINEL_DB_PASSWORD
and SENTINEL_DATABASE_URL match). Refuses to overwrite an existing .env unless --force.
Standard library only, so it runs before `uv sync`.
"""

# GAP G18: secrets live in .env; a deployment should use a secret manager (docs/GAPS.md).

from __future__ import annotations

import argparse
import re
import secrets
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKEN = re.compile(r"\{\{generate:(\w+):(\w+)\}\}")


def make(kind: str) -> str:
    if kind == "password":
        return secrets.token_urlsafe(24)
    if kind == "hex32":
        return secrets.token_hex(32)
    if kind == "pk":
        return f"pk-lf-{uuid.uuid4()}"
    if kind == "sk":
        return f"sk-lf-{uuid.uuid4()}"
    raise ValueError(f"unknown secret kind: {kind}")


def render(template: str) -> str:
    values: dict[str, str] = {}

    def fill(match: re.Match[str]) -> str:
        name, kind = match.group(1), match.group(2)
        if name not in values:
            values[name] = make(kind)
        return values[name]

    return TOKEN.sub(fill, template)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing .env")
    args = parser.parse_args()

    target = ROOT / ".env"
    if target.exists() and not args.force:
        print(".env already exists; leaving it alone (use --force to regenerate secrets).")
        return 0
    target.write_text(render((ROOT / ".env.example").read_text()))
    target.chmod(0o600)
    print("Created .env with generated secrets.")
    print("Next: add OPENAI_API_KEY (or ANTHROPIC_API_KEY) to .env, then run `make up`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
