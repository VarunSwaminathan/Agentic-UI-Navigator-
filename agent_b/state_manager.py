from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_b import default_session_dir
from agent_b.utils import logger


class SessionStateManager: # Handles artifact storage and session bookkeeping
    def __init__(self, session_dir: Path | None = None, session_name: Optional[str] = None) -> None:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        base = Path(session_dir or default_session_dir)
        slug = self._slugify(session_name) if session_name else None
        folder = f"{slug}_{timestamp}" if slug else f"session_{timestamp}"
        self.session_path = base / folder
        self.session_path.mkdir(parents=True, exist_ok=True)
        self.actions: List[Dict[str, Any]] = []
        logger.info("Initialized session", path=str(self.session_path))

    def next_artifact_path(self, filename: str) -> Path:
        return self.session_path / filename

    def log_action(self, action: Dict[str, Any]) -> None:
        self.actions.append(action)

    def finalize(self) -> None:
        actions_file = self.session_path / "actions.json"
        actions_file.write_text(json.dumps(self.actions, indent=2), encoding="utf-8")
        logger.info("Session finalized", actions=len(self.actions))

    def _slugify(self, name: str) -> str:
        import re

        cleaned = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        return cleaned or "session"
