from __future__ import annotations

import argparse
import json
from typing import Iterable, Optional

from agent_a.profiles import AppProfileCatalog
from agent_b.api import run_instruction
from agent_b.utils import logger


def summarize_plan(plan: dict) -> str:
    steps = plan.get("steps", [])
    summary = "\n".join(f"  {idx+1}. {step['description']}" for idx, step in enumerate(steps))
    return summary or "  (no steps generated)"


def handle_instruction(
    instruction: str,
    catalog: AppProfileCatalog,
    *,
    execute: bool,
    default_base_url: Optional[str],
    headless: bool,
    require_manual_login: bool,
) -> dict:
    app_hint = catalog.detect_app(instruction)
    base_url = catalog.base_url_for(app_hint, fallback=default_base_url or "https://example.com")
    payload = run_instruction(
        instruction,
        base_url=base_url,
        execute=execute,
        headless=headless,
        require_manual_login=require_manual_login,
    )
    logger.info(
        "Agent A handled instruction",
        instruction=instruction,
        app=payload["plan"]["app"],
        executed=execute,
        session=payload.get("session_path"),
    )
    return payload


def interactive_loop(args, catalog: AppProfileCatalog) -> None:
    print("Agent A interactive mode. Type 'quit' to exit.")
    while True:
        try:
            instruction = input("Agent A> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not instruction or instruction.lower() in {"quit", "exit"}:
            break
        payload = handle_instruction(
            instruction,
            catalog,
            execute=args.execute,
            default_base_url=args.base_url,
            headless=args.headless,
            require_manual_login=not args.auto_login,
        )
        print_plan(payload)


def print_plan(payload: dict) -> None:
    plan = payload["plan"]
    print(f"\nInstruction: {payload['instruction']}")
    print(f"Target App: {plan['app']}  |  Goal: {plan['goal']}")
    print("Steps:")
    print(summarize_plan(plan))
    if payload.get("executed"):
        print("Session artifacts:", payload.get("session_path"))
        print("Results summary:", json.dumps(payload.get("results", []), indent=2))
    print("-" * 40)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agent A dispatcher for Agent B")
    parser.add_argument("instructions", nargs="*", help="Questions to forward to Agent B")
    parser.add_argument("--profiles", default=None, help="Path to app_profiles.yaml")
    parser.add_argument("--base-url", default=None, help="Fallback base URL if app not recognized")
    parser.add_argument("--execute", action="store_true", help="Execute workflows instead of just planning")
    parser.add_argument("--headless", action="store_true", help="Run browser without opening a window")
    parser.add_argument("--auto-login", action="store_true", help="Skip manual login confirmation (requires saved auth)")
    parser.add_argument("--interactive", action="store_true", help="Start an interactive Agent A prompt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = AppProfileCatalog(profile_path=args.profiles)
    if args.interactive or not args.instructions:
        interactive_loop(args, catalog)
        return
    for instruction in args.instructions:
        payload = handle_instruction(
            instruction,
            catalog,
            execute=args.execute,
            default_base_url=args.base_url,
            headless=args.headless,
            require_manual_login=not args.auto_login,
        )
        print_plan(payload)


if __name__ == "__main__":
    main()
