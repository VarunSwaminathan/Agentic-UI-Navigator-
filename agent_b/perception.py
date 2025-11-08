from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2  # type: ignore
import numpy as np
from playwright.async_api import Page

from agent_b.utils import logger


@dataclass
class CaptureResult:
    screenshot_path: Path
    dom_path: Path
    diff_path: Optional[Path]


class PerceptionSuite: # Captures screenshots and DOM snapshots, computes visual diffs
    def __init__(self, session_manager) -> None:
        self.session_manager = session_manager
        self.last_image: Optional[np.ndarray] = None

    async def capture_state(self, page: Page, label: str) -> CaptureResult:
        screenshot_path = self.session_manager.next_artifact_path(f"{label}.png")
        dom_path = self.session_manager.next_artifact_path(f"dom_{label}.html")
        await page.screenshot(path=str(screenshot_path))
        html = await page.content()
        dom_path.write_text(html, encoding="utf-8")
        diff_path = await asyncio.to_thread(self._diff_with_last, screenshot_path)
        logger.info("Captured state", label=label)
        return CaptureResult(screenshot_path, dom_path, diff_path)

    def _diff_with_last(self, screenshot_path: Path) -> Optional[Path]:
        image = cv2.imread(str(screenshot_path))
        if image is None:
            return None
        if self.last_image is None:
            self.last_image = image
            return None
        diff = cv2.absdiff(self.last_image, image)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
        if np.count_nonzero(thresh) < 100:
            logger.info("No significant visual change detected")
            self.last_image = image
            return None
        diff_path = screenshot_path.with_name(screenshot_path.stem + "_diff.png")
        cv2.imwrite(str(diff_path), thresh)
        self.last_image = image
        return diff_path
