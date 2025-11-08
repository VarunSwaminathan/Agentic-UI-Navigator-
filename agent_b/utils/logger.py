import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional


class StructuredLogger:
    """Centralized JSON logger with optional file persistence."""

    def __init__(self, name: str = "agent_b", log_path: Optional[Path] = None) -> None:
        self._logger = logging.getLogger(name)
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(message)s")
            handler.setFormatter(formatter)
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)
        self.log_path = log_path
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def info(self, message: str, **payload: Any) -> None:
        self._log("INFO", message, payload)

    def warning(self, message: str, **payload: Any) -> None:
        self._log("WARNING", message, payload)

    def error(self, message: str, **payload: Any) -> None:
        self._log("ERROR", message, payload)

    def _log(self, level: str, message: str, payload: Dict[str, Any]) -> None:
        record = {"level": level, "message": message, **payload}
        serialized = json.dumps(record, default=str)
        self._logger.info(serialized)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(serialized + "\n")


logger = StructuredLogger()
