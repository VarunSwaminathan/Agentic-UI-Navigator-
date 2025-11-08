from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from agent_b.executor import run_plan
from agent_b.parser import InstructionParser
from agent_b.utils import logger


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agent B orchestrator")
    parser.add_argument("instruction", help="Natural language request from Agent A")
    parser.add_argument("--base-url", default=None, help="Base URL to open (auto-detected when omitted)")
    parser.add_argument("--session-dir", default="sessions", help="Directory to store artifacts")
    parser.add_argument("--execute", action="store_true", help="Execute the parsed plan in the browser")
    parser.add_argument("--headless", action="store_true", help="Run browser without opening a window")
    parser.add_argument("--auto-login", action="store_true", help="Skip the manual login pause (use only if auth is cached)")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    parser = InstructionParser()
    plan = parser.parse(args.instruction)
    print(plan.to_json())
    if args.execute:
        base_url = args.base_url or parser.lookup_base_url(plan.app)
        logger.info("Starting execution", base_url=base_url)
        results, session_path = asyncio.run(
            run_plan(
                plan,
                Path(args.session_dir),
                base_url,
                headless=args.headless,
                require_manual_login=not args.auto_login,
            )
        )
        successes = sum(1 for result in results if result.success)
        logger.info("Execution finished", completed=successes, total=len(results), session=str(session_path))


if __name__ == "__main__":
    main()
