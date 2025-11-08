from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_b.executor import run_plan
from agent_b.parser import InstructionParser, WorkflowPlan


def _plan_to_dict(plan: WorkflowPlan) -> Dict[str, Any]:
    return json.loads(plan.to_json())


async def run_instruction_async(
    instruction: str,
    *,
    base_url: str = "https://linear.app",
    session_dir: Optional[Path] = None,
    execute: bool = True,
    headless: bool = False,
    require_manual_login: bool = True,
) -> Dict[str, Any]:
    """Async entrypoint for Agent A to invoke Agent B."""

    parser = InstructionParser()
    plan = parser.parse(instruction)
    execution_payload: List[Dict[str, Any]] = []
    session_path: Optional[Path] = None
    if execute:
        results, session_path = await run_plan(
            plan,
            Path(session_dir or "sessions"),
            base_url,
            headless=headless,
            require_manual_login=require_manual_login,
        )
        for result in results:
            execution_payload.append(
                {
                    "success": result.success,
                    "message": result.message,
                    "metadata": result.metadata,
                }
            )
    return {
        "instruction": instruction,
        "plan": _plan_to_dict(plan),
        "executed": execute,
        "session_path": str(session_path) if session_path else None,
        "results": execution_payload,
    }


def run_instruction(
    instruction: str,
    *,
    base_url: str = "https://linear.app",
    session_dir: Optional[Path] = None,
    execute: bool = True,
    headless: bool = False,
    require_manual_login: bool = True,
) -> Dict[str, Any]:
    """Synchronous helper for environments where Agent A cannot await."""

    return asyncio.run(
        run_instruction_async(
            instruction,
            base_url=base_url,
            session_dir=session_dir,
            execute=execute,
            headless=headless,
            require_manual_login=require_manual_login,
        )
    )
