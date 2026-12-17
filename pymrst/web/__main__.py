# -*- coding: utf-8 -*-
"""CLI entry point for launching the pymrst GPSNet local web server."""
from __future__ import absolute_import

import matplotlib
matplotlib.use("Agg")

import argparse
from typing import List, Optional

from pymrst.web.app import create_app


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the GPSNet / pymrst local web workbench server."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Bind port (default: 8050)")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args(argv)

    app = create_app()
    app.run(host=args.host, port=int(args.port), debug=bool(args.debug), threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
