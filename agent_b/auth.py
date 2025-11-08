from __future__ import annotations

import asyncio
from dataclasses import dataclass

from playwright.async_api import Page

from agent_b.utils import logger


@dataclass
class ManualLoginCoordinator:
    require_manual_login: bool = True
    prompt: str = (
        "[Agent B] Please complete any required login/2FA in the opened browser, "
        "then press Enter here to continue."
    )

    async def ensure_login(self, page: Page) -> None:
        if not self.require_manual_login:
            return
        logger.info("Waiting for manual login confirmation")
        print("\n" + self.prompt)
        await asyncio.to_thread(input, "Press Enter once logged in: ")
        logger.info("Manual login confirmed")
