from __future__ import annotations

import argparse
import threading
import webbrowser
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> None:
    """Start the local web app and open it in the default browser."""
    parser = argparse.ArgumentParser(
        prog="text2cypher-composer-app",
        description="Build and test text2cypher-composer pipelines visually, in your browser.",
    )
    parser.add_argument("--port", type=int, default=8321, help="port to listen on (default: 8321)")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = parser.parse_args(argv)

    try:
        import uvicorn

        from .server import create_app
    except ImportError as e:
        raise SystemExit(
            f"The web app needs optional dependencies that aren't installed ({e.name}). "
            'Install them with: pip install "text2cypher-composer[webapp]"'
        ) from e

    url = f"http://127.0.0.1:{args.port}"
    print(f"text2cypher-composer app: {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        timer = threading.Timer(1.0, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    # Loopback only, on purpose: whoever reaches this server can spend the user's API credits
    # and query their database.
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")
