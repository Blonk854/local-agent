"""Entry point for the local agent.

Usage:
    local-agent --acp        # run as an ACP agent over stdio (how Zed launches it)
    python -m local_agent --acp

Logging goes to stderr and to ``<state_dir>/agent.log`` so it never corrupts the
stdout JSON-RPC stream that Zed reads.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from acp import run_agent

from .acp_server import LocalAgent
from .config import AgentConfig


def _setup_logging(config: AgentConfig) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    try:
        state_dir = Path.cwd() / config.state_dir
        state_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(state_dir / "agent.log", encoding="utf-8"))
    except OSError:
        # If we can't create the log file, stderr logging is enough.
        pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


async def _run_acp(config: AgentConfig) -> None:
    await run_agent(LocalAgent(config))


def main() -> None:
    parser = argparse.ArgumentParser(prog="local-agent", description="Local ACP agent for Zed + LM Studio")
    parser.add_argument(
        "--acp",
        action="store_true",
        help="Run as an ACP agent over stdio (used by Zed).",
    )
    args = parser.parse_args()

    config = AgentConfig.load()
    _setup_logging(config)

    if not args.acp:
        parser.print_help(sys.stderr)
        print(
            "\nThis program is meant to be launched by an ACP client such as Zed "
            "with the --acp flag.",
            file=sys.stderr,
        )
        sys.exit(2)

    try:
        asyncio.run(_run_acp(config))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
