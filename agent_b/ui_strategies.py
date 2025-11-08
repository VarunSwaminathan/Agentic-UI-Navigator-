from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from agent_b.utils import logger


@dataclass
class UIStrategy:
    app: str
    selectors: Dict[str, str]
    notes: str = ""


class UIStrategyRegistry:
    """Registry of heuristic selector templates per application."""

    def __init__(self) -> None:
        self._strategies: Dict[str, UIStrategy] = {}

    def register(self, strategy: UIStrategy) -> None:
        self._strategies[strategy.app.lower()] = strategy
        logger.info("Registered UI strategy", app=strategy.app)

    def get(self, app: str) -> UIStrategy | None:
        return self._strategies.get(app.lower())

    def available_apps(self) -> List[str]:
        return list(self._strategies.keys())


registry = UIStrategyRegistry()
registry.register(
    UIStrategy(
        app="Linear",
        selectors={
            "new_project_button": "button:has-text('New Project')",
            "project_name_field": "input[placeholder='Name']",
        },
        notes="Linear favors data-test-id attributes; prefer them when available.",
    )
)
registry.register(
    UIStrategy(
        app="Notion",
        selectors={
            "filter_button": "[aria-label='Filter']",
            "add_filter": "button:has-text('Add filter')",
        },
        notes="Use role=menuitem for view options; pages often virtualize DOM.",
    )
)
