# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command-line entry point for llm-kit.

Run the stdio JSON-RPC helper with ``llmkit stdio`` or the optional loopback
HTTP service with ``llmkit serve``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from llmkit import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmkit", description="llm-kit multi-provider execution core.")
    parser.add_argument("--version", action="version", version=f"llmkit {__version__}")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve", help="serve the optional loopback HTTP API")
    serve.add_argument("--host", default="127.0.0.1", help="host interface (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8080, help="TCP port (default: 8080)")
    commands.add_parser("stdio", help="run the stdio JSON-RPC helper")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_in = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not args_in:
        parser.print_help()
        return 0
    args = parser.parse_args(args_in)
    if args.command == "stdio":
        from llmkit.stdio import serve_stdio
        return serve_stdio()
    if args.command == "serve":
        from llmkit.http import API, serve
        print(f"Serving llm-kit HTTP API on http://{args.host}:{args.port}", file=sys.stderr, flush=True)
        serve(API(), host=args.host, port=args.port)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
