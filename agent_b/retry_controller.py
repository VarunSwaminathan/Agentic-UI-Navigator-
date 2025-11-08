from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

from agent_b.utils import logger


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    patience_seconds: float = 2.0


class RetryController: #Adaptive retry loop that re-checks DOM or visual diffs to confirm action success.
    def __init__(self, policy: RetryPolicy | None = None) -> None:
        self.policy = policy or RetryPolicy()

    async def run_with_retries(self, action: Callable[[], object], verifier: Callable[[], bool]) -> bool:
        import asyncio

        for attempt in range(1, self.policy.max_attempts + 1):
            logger.info("Retry controller executing", attempt=attempt)
            await asyncio.to_thread(action)
            if await asyncio.to_thread(verifier):
                return True
            await asyncio.sleep(self.policy.patience_seconds)
        logger.warning("Retries exhausted")
        return False
