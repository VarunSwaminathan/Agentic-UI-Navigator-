from __future__ import annotations

import asyncio
import re
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from playwright.async_api import async_playwright, Browser, Page

from agent_b.auth import ManualLoginCoordinator
from agent_b.parser import WorkflowPlan, WorkflowStep
from agent_b.perception import PerceptionSuite
from agent_b.semantic_matching import SemanticMatcher
from agent_b.state_manager import SessionStateManager
from agent_b.utils import logger


@dataclass
class ExecutionResult:
    success: bool
    message: str
    metadata: Dict[str, str]


class UIExecutor:
    """Playwright automation engine with dynamic waits and selector fallbacks."""

    def __init__(
        self,
        session_manager: SessionStateManager,
        perception: PerceptionSuite,
        headless: bool = False,
        browser: str = "chromium",
        enable_semantics: bool = True,
        require_manual_login: bool = True,
    ) -> None:
        self.session_manager = session_manager
        self.perception = perception
        self.headless = headless
        self.browser_name = browser
        self.browser: Optional[Browser] = None
        self.page: Optional[Page] = None
        self.semantic_matcher: Optional[SemanticMatcher] = SemanticMatcher() if enable_semantics else None
        self.base_url: Optional[str] = None
        self.auth = ManualLoginCoordinator(require_manual_login=require_manual_login)

    async def __aenter__(self) -> "UIExecutor":
        self._playwright = await async_playwright().start()
        browser_launcher = getattr(self._playwright, self.browser_name)
        self.browser = await browser_launcher.launch(headless=self.headless)
        self.page = await self.browser.new_page()
        logger.info("Playwright session started", browser=self.browser_name)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self.browser:
            await self.browser.close()
        await self._playwright.stop()
        logger.info("Playwright session closed")

    async def execute_plan(self, steps: List[WorkflowStep], base_url: str) -> List[ExecutionResult]:
        if not self.page:
            raise RuntimeError("Page not initialized. Use 'async with UIExecutor'.")
        results: List[ExecutionResult] = []
        await self.page.goto(base_url)
        await self.auth.ensure_login(self.page)
        self.base_url = base_url
        await self.perception.capture_state(self.page, label="landing")
        for idx, step in enumerate(steps, start=1):
            try:
                await self._execute_step(step)
                await self.perception.capture_state(self.page, label=f"step_{idx}")
                payload = {"step": step.description, "status": "completed", "index": idx}
                self.session_manager.log_action(payload)
                results.append(ExecutionResult(True, "completed", {"step": step.description}))
            except Exception as exc:  # pragma: no cover
                logger.error(
                    "Execution step failed",
                    step=step.description,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                )
                payload = {"step": step.description, "status": "failed", "error": str(exc), "index": idx}
                self.session_manager.log_action(payload)
                results.append(ExecutionResult(False, str(exc), {"step": step.description}))
                break
        return results

    async def _execute_step(self, step: WorkflowStep) -> None:
        if not self.page:
            raise RuntimeError("Page not ready")
        action = step.metadata.get("action")
        target = step.metadata.get("target")
        description = step.description
        if action == "open":
            await self._handle_open(description, target)
        elif action == "navigate":
            await self._navigate(description, target)
        elif action in {"click", "press"}:
            await self._click_by_text(description, target)
        elif action == "fill":
            await self._fill_field(description, step.metadata)
        else:
            await self._heuristic_action(description)

    async def _click_by_text(self, step: str, explicit_target: Optional[str] = None) -> None:
        assert self.page
        target = explicit_target or self._parse_target(step) or step
        await self._click_candidate(target)

    async def _fill_field(self, step: str, metadata: Optional[Dict[str, str]] = None) -> None:
        assert self.page
        parts = step.split(":", 1)
        label_text: Optional[str]
        value_text: Optional[str]
        if len(parts) == 2:
            label, value = parts
            label_text = label.strip()
            value_text = value.strip()
        elif metadata:
            label_text = metadata.get("field") or metadata.get("target")
            value_text = metadata.get("value", "")
        else:
            logger.warning("Fill step missing label or value", step=step)
            return
        if not label_text:
            logger.warning("Fill step missing label", step=step)
            return
        label_text = re.sub(r"^(fill|type|enter)\s+", "", label_text, flags=re.IGNORECASE)
        value_text = value_text or ""
        label_candidates = [label_text] + self._label_synonyms(label_text)
        for candidate in label_candidates:
            strategies: List[tuple[str, Callable[[], any]]] = [
                ("label", lambda c=candidate: self.page.get_by_label(c, exact=False)),
                ("placeholder", lambda c=candidate: self.page.get_by_placeholder(c, exact=False)),
                (
                    "placeholder css",
                    lambda c=candidate: self.page.locator(f"[placeholder*='{c}']", has_text=None),
                ),
                ("aria-label", lambda c=candidate: self.page.locator(f"[aria-label*='{c}']")),
                ("name attribute", lambda c=candidate: self.page.locator(f"input[name*='{c.lower()}']")),
                ("data-test attribute", lambda c=candidate: self.page.locator(f"input[data-test*='{c.lower()}']")),
                ("data-testid attribute", lambda c=candidate: self.page.locator(f"input[data-testid*='{c.lower()}']")),
                ("role textbox", lambda c=candidate: self.page.get_by_role("textbox", name=c, exact=False)),
            ]
            for name, locate in strategies:
                try:
                    locator = locate()
                    if await locator.count() == 0:
                        continue
                    await locator.first.click(timeout=4000)
                    await locator.first.fill(value_text, timeout=4000)
                    logger.info("Filled field", label=candidate, strategy=name)
                    return
                except Exception:
                    continue
        generic_locators = [
            ("text input fallback", self.page.locator("input:not([type='hidden'])")),
            ("textarea fallback", self.page.locator("textarea")),
            ("contenteditable", self.page.locator("[contenteditable='true']")),
        ]
        for name, locator in generic_locators:
            try:
                if await locator.count() == 0:
                    continue
                await locator.first.click(timeout=4000)
                await locator.first.fill(value_text, timeout=4000)
                logger.info("Filled field", label=label_text, strategy=name)
                return
            except Exception:
                continue
        if await self._semantic_fill(label_text, value_text):
            return
        logger.warning("Failed to fill field via heuristics", label=label_text, value=value_text)
        raise RuntimeError(f"Unable to fill field {label_text}")

    async def _semantic_fill(self, label: str, value: str) -> bool:
        if not self.semantic_matcher or not self.page:
            return False
        texts = await self.page.locator("label, span, div").all_inner_texts()
        clean = [text.strip() for text in texts if isinstance(text, str) and text.strip()]
        if not clean:
            return False
        loop = asyncio.get_running_loop()
        matches = await loop.run_in_executor(None, self.semantic_matcher.best_match, clean, label, 3)
        for match in matches:
            snippet = match.text.strip()
            container = self.page.get_by_text(snippet, exact=False).first
            input_locator = container.locator("xpath=following::input[not(@type='hidden')][1] | following::textarea[1]")
            try:
                await input_locator.first.fill(value, timeout=4000)
                logger.info("Semantic fill succeeded", label=label, match=snippet, score=match.score)
                return True
            except Exception:
                continue
        return False

    def _label_synonyms(self, label: str) -> List[str]:
        lower = label.lower()
        mappings = {
            "name": ["title", "summary", "subject", "task name", "write a task name", "Write a task name"],
            "title": ["name", "summary", "task name"],
            "summary": ["title", "name"],
        }
        for key, values in mappings.items():
            if key in lower:
                return values
        return []

    async def _navigate(self, step: str, explicit_target: Optional[str] = None) -> None:
        assert self.page
        target = explicit_target or self._parse_target(step, keywords=("navigate to", "navigate"))
        if not target:
            logger.warning("Could not parse navigation target", step=step)
            return
        try:
            await self._click_candidate(target, prefer_links=True)
        except RuntimeError:
            fallback = None
            lowered = target.lower()
            if self.base_url:
                if "project" in lowered:
                    fallback = self.base_url.rstrip("/") + "/projects"
                elif "issue" in lowered:
                    fallback = self.base_url.rstrip("/") + "/issues"
                else:
                    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
                    fallback = self.base_url.rstrip("/") + f"/{slug}" if slug else None
            if fallback:
                logger.info("Fallback navigation", url=fallback, target=target)
                await self.page.goto(fallback)
                return
            raise

    async def _handle_open(self, step: str, explicit_target: Optional[str] = None) -> None:
        assert self.page
        target = explicit_target or step.split(" ", 1)[-1].strip()
        if target.startswith("http://") or target.startswith("https://"):
            url = target
        elif hasattr(self, "base_url") and self.base_url:
            url = self.base_url
            logger.info("Defaulting open step to base URL", step=step, base_url=url)
        else:
            logger.warning("Open step missing recognizable URL", step=step)
            return
        await self.page.goto(url)

    async def _heuristic_action(self, step: str) -> None:
        assert self.page
        await self.page.wait_for_timeout(500)
        if not self.semantic_matcher:
            logger.info("Semantic matcher disabled; skipping heuristic action", step=step)
            return
        texts = await self.page.locator("body *").all_inner_texts()
        if not texts:
            logger.warning("No DOM text candidates for heuristic action", step=step)
            return
        loop = asyncio.get_running_loop()
        matches = await loop.run_in_executor(None, self.semantic_matcher.best_match, texts, step)
        if matches:
            logger.info(
                "Semantic match candidates",
                step=step,
                top=[{"text": match.text[:80], "score": round(match.score, 3)} for match in matches],
            )
            top_target = matches[0].text.strip()
            if top_target:
                try:
                    await self._click_candidate(top_target)
                    return
                except Exception as exc:  # pragma: no cover
                    logger.warning("Semantic click attempt failed", target=top_target, error=str(exc))

    async def _click_candidate(self, target: str, prefer_links: bool = False) -> None:
        assert self.page
        locators = []
        if prefer_links:
            locators.append(self.page.get_by_role("link", name=target, exact=False))
            locators.append(self.page.get_by_role("navigation", name=target, exact=False))
            locators.append(self.page.get_by_role("tab", name=target, exact=False))
        locators.extend(
            [
                self.page.get_by_role("button", name=target, exact=False),
                self.page.get_by_role("menuitem", name=target, exact=False),
                self.page.get_by_role("option", name=target, exact=False),
                self.page.get_by_test_id(re.sub(r"[^a-z0-9]+", "-", target.lower())),
                self.page.get_by_text(target, exact=False),
            ]
        )
        for locator in locators:
            try:
                await locator.first.click(timeout=6000)
                logger.info("Clicked target", target=target)
                return
            except Exception:
                continue
        await self._click_via_css(target)
        if await self._semantic_click(target):
            return
        raise RuntimeError(f"Unable to interact with target: {target}")

    async def _click_via_css(self, target: str) -> None:
        assert self.page
        lowered = target.lower()
        slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
        selectors = [
            f"[data-test='{slug}']",
            f"[data-test-id='{slug}']",
            f"[aria-label*='{target}']",
            f"[role='button'][aria-label*='{target}']",
        ]
        for selector in selectors:
            try:
                locator = self.page.locator(selector)
                await locator.first.click(timeout=5000)
                logger.info("Clicked target via CSS", target=target, selector=selector)
                return
            except Exception:
                continue
        # leave final decision to caller

    async def _semantic_click(self, target: str) -> bool:
        if not self.semantic_matcher or not self.page:
            return False
        texts = await self.page.locator("body *").all_inner_texts()
        clean = [text.strip() for text in texts if isinstance(text, str) and text.strip()]
        if not clean:
            return False
        loop = asyncio.get_running_loop()
        matches = await loop.run_in_executor(None, self.semantic_matcher.best_match, clean, target, 3)
        for match in matches:
            snippet = match.text.strip()
            locator = self.page.get_by_text(snippet, exact=False)
            try:
                await locator.first.click(timeout=4000)
                logger.info("Semantic click succeeded", target=target, match=snippet, score=match.score)
                return True
            except Exception:
                continue
        return False
    def _parse_target(self, step: str, keywords: tuple[str, ...] = ("click", "select")) -> Optional[str]:
        quoted = re.search(r"'([^']+)'|\"([^\"]+)\"", step)
        if quoted:
            return quoted.group(1) or quoted.group(2)
        lower_step = step.lower()
        for keyword in keywords:
            if keyword in lower_step:
                idx = lower_step.index(keyword)
                start = idx + len(keyword)
                return step[start:].strip(" :.-")
        return None


async def run_plan(
    plan: WorkflowPlan,
    session_dir: Path,
    base_url: str,
    *,
    headless: bool = False,
    require_manual_login: bool = True,
) -> tuple[List[ExecutionResult], Path]:
    raw_slug = f"{plan.app}_{plan.goal}"
    session_manager = SessionStateManager(session_dir=session_dir, session_name=raw_slug)
    perception = PerceptionSuite(session_manager)
    async with UIExecutor(
        session_manager,
        perception,
        headless=headless,
        require_manual_login=require_manual_login,
    ) as executor:
        results = await executor.execute_plan(plan.steps, base_url=base_url)
    session_manager.finalize()
    return results, session_manager.session_path
