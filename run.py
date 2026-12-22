"""One entry point for the whole project.

    uv run python run.py              set up on first use, then start the API and the UI
    uv run python run.py setup        download and index the corpus, create demo passwords
    uv run python run.py status       show what is configured and running
    uv run python run.py ask "What was Microsoft's revenue in fiscal year 2025?" --user fiona
    uv run python run.py test         lint and run the test suite
    uv run python run.py eval         run the benchmarks (retrieval, end to end, injection)
    uv run python run.py stop         stop the Qdrant server this project started

Press Ctrl+C to stop the API and the UI.
"""

import argparse
import functools
import os
import sqlite3
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # every path in the settings is relative to the project root

API_PORT = 8000
UI_PORT = 8501
DB = ROOT / "data" / "app.sqlite"
PASSWORDS = ROOT / "data" / "demo-passwords.txt"
print = functools.partial(print, flush=True)  # noqa: A001 - show progress in logs too
KEYS = ("google_api_key", "groq_api_key", "openrouter_api_key")


def python(*args: str) -> list[str]:
    return [sys.executable, *args]


def run(*args: str) -> None:
    """Run a step and stop if it fails."""
    print(f"\n> {' '.join(args)}")
    if subprocess.call(python(*args)) != 0:
        sys.exit(f"Step failed: {' '.join(args)}")


def keys_set() -> list[str]:
    """Names of the providers with a key; values are never printed."""
    from app.config import get_settings

    settings = get_settings()
    return [k.split("_")[0] for k in KEYS if getattr(settings, k).get_secret_value()]


def document_count() -> int:
    if not DB.exists():
        return 0
    try:
        with sqlite3.connect(DB) as connection:
            return connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    except sqlite3.Error:
        return 0


def is_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def require_keys() -> None:
    if not (ROOT / ".env").exists():
        sys.exit("No .env file. Copy .env.example to .env and add at least one API key.")
    if not keys_set():
        sys.exit("No API key in .env. Add GOOGLE_API_KEY, GROQ_API_KEY or OPENROUTER_API_KEY.")


def ensure_qdrant() -> None:
    from app.config import get_settings
    from app.retrieval import qdrant_server

    settings = get_settings()
    if qdrant_server.is_up(settings):
        return
    if settings.qdrant_manage and not settings.qdrant_exe.exists():
        sys.exit(
            f"Qdrant is not running and {settings.qdrant_exe} is missing.\n"
            "Download the server from https://github.com/qdrant/qdrant/releases, put the "
            "binary there, or set QDRANT_URL to a running server."
        )
    print("Starting Qdrant...")
    qdrant_server.ensure_running(settings)


# Commands ------------------------------------------------------------------------------------


def setup(args: argparse.Namespace) -> None:
    require_keys()
    ensure_qdrant()
    ingest = ["-m", "scripts.ingest_corpus"] + (["--no-captions"] if args.no_captions else [])
    run(*ingest)
    if PASSWORDS.exists():
        print(f"\nDemo passwords already exist in {PASSWORDS.relative_to(ROOT)}; kept.")
    else:
        run("-m", "scripts.users", "set-password", "--generate", "--all")
        print(f"\nDemo passwords written to {PASSWORDS.relative_to(ROOT)} (not shown here).")


def start(args: argparse.Namespace) -> None:
    require_keys()
    ensure_qdrant()
    if document_count() == 0:
        print("First run: setting up the corpus. This takes about 10-15 minutes.")
        setup(args)

    api_url = f"http://127.0.0.1:{API_PORT}"
    if is_up(f"{api_url}/health"):
        sys.exit(f"Something is already answering on port {API_PORT}. Stop it first.")
    env = os.environ | {"API_URL": api_url}
    processes = [
        subprocess.Popen(
            python(
                "-m", "uvicorn", "app.api.main:app", "--host", "127.0.0.1", "--port", str(API_PORT)
            )
        ),
    ]
    try:
        print("Starting the API (loads the search models, about a minute)...")
        deadline = time.time() + 300
        while not is_up(f"{api_url}/health"):
            if processes[0].poll() is not None:
                sys.exit("The API stopped during startup; see the messages above.")
            if time.time() > deadline:
                sys.exit("The API did not start within 5 minutes.")
            time.sleep(2)
        processes.append(
            subprocess.Popen(
                python(
                    "-m",
                    "streamlit",
                    "run",
                    "ui/app.py",
                    "--server.headless=true",
                    "--server.address=127.0.0.1",
                    f"--server.port={UI_PORT}",
                    "--browser.gatherUsageStats=false",
                ),
                env=env,
            )
        )
        ui_url = f"http://localhost:{UI_PORT}"
        print(
            f"\nReady.\n  UI:  {ui_url}\n  API: {api_url}/docs\n"
            f"  Users: admin, fiona (finance), sam (security); "
            f"passwords in {PASSWORDS.relative_to(ROOT)}\n"
            "Press Ctrl+C to stop.\n"
        )
        if not args.no_browser:
            time.sleep(3)
            webbrowser.open(ui_url)
        while all(p.poll() is None for p in processes):
            time.sleep(1)
        print("A process stopped; shutting down the rest.")
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()


def status(_args: argparse.Namespace) -> None:
    from app.config import get_settings
    from app.retrieval import qdrant_server

    settings = get_settings()
    providers = keys_set() if (ROOT / ".env").exists() else []
    print(f".env file        {'found' if (ROOT / '.env').exists() else 'missing'}")
    print(f"API keys         {', '.join(providers) or 'none'}")
    print(
        f"Qdrant           {'up' if qdrant_server.is_up(settings) else 'down'} "
        f"({settings.qdrant_url})"
    )
    print(f"Documents        {document_count()}")
    print(f"Demo passwords   {'created' if PASSWORDS.exists() else 'not created'}")
    print(f"API              {'up' if is_up(f'http://127.0.0.1:{API_PORT}/health') else 'down'}")
    print(f"UI               {'up' if is_up(f'http://127.0.0.1:{UI_PORT}') else 'down'}")


def ask(args: argparse.Namespace) -> None:
    require_keys()
    ensure_qdrant()
    extra = ["--baseline"] if args.baseline else []
    run("-m", "scripts.ask", args.question, "--user", args.user, *extra)


def test(_args: argparse.Namespace) -> None:
    run("-m", "ruff", "check", ".")
    run("-m", "ruff", "format", "--check", ".")
    run("-m", "pytest", "-q")


def evaluate(args: argparse.Namespace) -> None:
    ensure_qdrant()
    if args.which in ("retrieval", "all"):
        run("-m", "scripts.eval_retrieval")
    if args.which in ("e2e", "all"):
        require_keys()
        run("-m", "scripts.eval_agent", "--split", args.split)
    if args.which in ("injection", "all"):
        require_keys()
        run("-m", "scripts.eval_injection")
    print("\nReports are in eval/results/.")


def stop(_args: argparse.Namespace) -> None:
    from app.retrieval import qdrant_server

    stopped = qdrant_server.stop()
    print("Qdrant stopped." if stopped else "No Qdrant server started by this project is running.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command")

    p = commands.add_parser("start", help="start the API and the UI (default)")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--no-captions", action="store_true", help="first-run setup without captions")
    p.set_defaults(func=start)

    p = commands.add_parser("setup", help="download and index the corpus, create passwords")
    p.add_argument("--no-captions", action="store_true", help="skip figure captions (saves quota)")
    p.set_defaults(func=setup)

    commands.add_parser("status", help="show configuration and services").set_defaults(func=status)

    p = commands.add_parser("ask", help="ask one question from the terminal")
    p.add_argument("question")
    p.add_argument("--user", default="admin", help="answer with this user's permissions")
    p.add_argument("--baseline", action="store_true", help="also run plain RAG to compare")
    p.set_defaults(func=ask)

    commands.add_parser("test", help="lint and run the tests").set_defaults(func=test)

    p = commands.add_parser("eval", help="run the benchmarks")
    p.add_argument(
        "which", nargs="?", default="retrieval", choices=["retrieval", "e2e", "injection", "all"]
    )
    p.add_argument("--split", default="heldout", choices=["heldout", "dev"])
    p.set_defaults(func=evaluate)

    commands.add_parser("stop", help="stop the Qdrant server").set_defaults(func=stop)

    args = parser.parse_args()
    if args.command is None:
        args = parser.parse_args(["start"])
    args.func(args)


if __name__ == "__main__":
    main()
