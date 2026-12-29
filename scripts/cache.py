"""Show or clear the answer and web search caches (data/cache.sqlite).

uv run python -m scripts.cache stats
uv run python -m scripts.cache clear            # everything
uv run python -m scripts.cache clear answer     # saved answers only ("web" for search results)

Clearing is safe: the next question is simply worked out again.
"""

import argparse

from app.agent.cache import ResultCache
from app.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stats", help="live entries per kind")
    clear = sub.add_parser("clear", help="delete saved entries")
    clear.add_argument("namespace", nargs="?", choices=["answer", "web"])
    args = parser.parse_args()

    cache = ResultCache(get_settings().data_dir / "cache.sqlite")
    if args.command == "stats":
        stats = cache.stats()
        print(f"Saved answers: {stats.get('answer', 0)}")
        print(f"Saved web searches: {stats.get('web', 0)}")
    else:
        print(f"Deleted {cache.clear(args.namespace)} entries.")


if __name__ == "__main__":
    main()
