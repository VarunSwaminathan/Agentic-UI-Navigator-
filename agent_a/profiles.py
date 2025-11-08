from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional

import yaml

from agent_a import DEFAULT_PROFILE_PATH


class AppProfileCatalog:
    """Keeps metadata about supported apps (login URL, notes, etc.)."""

    def __init__(self, profile_path: Path | None = None) -> None:
        path = Path(profile_path or DEFAULT_PROFILE_PATH)
        if not path.exists():
            raise FileNotFoundError(f"Missing app profile file at {path}")
        with path.open("r", encoding="utf-8") as fh:
            self._profiles: Dict[str, Dict[str, str]] = yaml.safe_load(fh) or {}

    def base_url_for(self, app_name: str | None, fallback: Optional[str] = None) -> Optional[str]:
        if not app_name:
            return fallback
        profile = self._profiles.get(app_name.lower())
        if profile:
            return profile.get("base_url") or fallback
        return fallback

    def detect_app(self, instruction: str) -> Optional[str]:
        lowered = instruction.lower()
        for app in self._profiles:
            if re.search(rf"\\b{re.escape(app)}\\b", lowered):
                return app
        return None

    def describe_app(self, app_name: str) -> Dict[str, str]:
        return self._profiles.get(app_name.lower(), {})

    @property
    def registered_apps(self) -> Dict[str, Dict[str, str]]:
        return self._profiles
