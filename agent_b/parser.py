from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import spacy
from spacy.tokens import Doc

# try:
#     from rasa.nlu.model import Interpreter  # type: ignore
# except Exception:  # pragma: no cover - optional dependency
#     Interpreter = None  # type: ignore

from agent_b.utils import logger


@dataclass
class WorkflowStep:
    description: str
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class WorkflowPlan:
    app: str
    goal: str
    steps: List[WorkflowStep]

    def to_json(self) -> str:
        payload = {
            "app": self.app,
            "goal": self.goal,
            "steps": [
                {"description": step.description, "metadata": step.metadata}
                for step in self.steps
            ],
        }
        return json.dumps(payload, indent=2)


class InstructionParser: # Parses natural language instructions into structured workflow plans
    def __init__(
        self,
        model: str = "en_core_web_sm",
        task_library_path: Path = Path("agent_b/patterns/task_library.yaml"),
    ) -> None:
        self.model_name = model
        self._nlp = spacy.load(model)
        self.task_library_path = task_library_path
        self.rasa_interpreter = None
        # if Interpreter and task_library_path.exists():
        #     try:
        #         self.rasa_interpreter = Interpreter.load(str(task_library_path.parent))
        #     except Exception:
        #         logger.warning("Rasa interpreter not initialized", model_path=str(task_library_path.parent))

    def parse(self, instruction: str) -> WorkflowPlan:
        doc = self._nlp(instruction)
        app = self._extract_app(doc)
        intent = self._extract_intent(doc)
        steps = self._pattern_steps(app, intent)
        if not steps:
            steps = self._pattern_steps(app, instruction)
        if not steps:
            steps = self._general_plan(app, intent, doc, instruction)
        steps = [self._classify_step(step) for step in steps]
        plan = WorkflowPlan(app=app, goal=intent, steps=steps)
        self._augment_plan(plan, doc, instruction)
        logger.info("Parsed instruction", app=app, goal=intent, steps=len(steps))
        return plan

    def _extract_app(self, doc: Doc) -> str:
        candidates = [ent.text for ent in doc.ents if ent.label_ in {"ORG", "PRODUCT"}]
        if candidates:
            return candidates[0]
        stopwords = {"in", "on", "at", "into", "inside"}
        for token in doc:
            if token.text.istitle() and token.text.lower() not in stopwords:
                return token.text
        return "Unknown"

    def _extract_intent(self, doc: Doc) -> str:
        verbs = [token.lemma_ for token in doc if token.pos_ == "VERB"]
        dobj = [chunk.text for chunk in doc.noun_chunks]
        goal = " ".join((verbs[:1] + dobj[:1])).strip()
        return self._normalize_phrase(goal or doc.text)

    def _pattern_steps(self, app: str, goal: str) -> List[WorkflowStep]:
        if not self.task_library_path.exists():
            return []
        import yaml

        with self.task_library_path.open("r", encoding="utf-8") as fh:
            library = yaml.safe_load(fh) or {}
        patterns = library.get(app.lower()) or library.get(app) or {}
        normalized_map = {self._normalize_phrase(key): value for key, value in patterns.items()}
        entries = normalized_map.get(self._normalize_phrase(goal), [])
        return [self._classify_step(WorkflowStep(description=entry)) for entry in entries]

    def _llm_coarse_plan(self, app: str, goal: str, instruction: str) -> List[WorkflowStep]:
        """Fallback to local LLM via Ollama/Llama 3 style interface."""
        try:
            import ollama  # type: ignore

            prompt = (
                "You are an assistant generating UI automation steps. "
                f"Create a numbered plan for {instruction}."
            )
            response = ollama.generate(model="llama3", prompt=prompt)
            text = response.get("response", "")
            steps = [line.split(". ", 1)[-1] for line in text.splitlines() if line.strip()]
            logger.info("Generated plan via Ollama", steps=len(steps))
        except Exception:
            logger.warning("Ollama unavailable, using heuristic fallback")
            steps = [
                f"Open {app}",
                f"Navigate to relevant page for {goal}",
                f"Perform action: {goal}",
                "Verify success message",
            ]
        return [WorkflowStep(description=step) for step in steps]

    def _general_plan(self, app: str, goal: str, doc: Doc, instruction: str) -> List[WorkflowStep]:
        """Heuristic planner that does not rely on per-app templates."""
        intent = goal or instruction
        entity = self._extract_object(doc) or intent.split(" ", 1)[-1]
        entity = entity.strip() or "target"
        steps: List[WorkflowStep] = [
            WorkflowStep(description=f"Open {app}", metadata={"action": "open", "target": app}),
            WorkflowStep(
                description=f"Navigate to {entity}",
                metadata={"action": "navigate", "target": entity},
            ),
        ]
        if "create" in intent or "new" in intent:
            steps.extend(
                [
                    WorkflowStep(
                        description=f"Click 'New {entity.title()}'",
                        metadata={"action": "click", "target": f"New {entity.title()}"},
                    ),
                    WorkflowStep(
                        description=f"Fill {entity} form",
                        metadata={"action": "fill", "target": entity},
                    ),
                    WorkflowStep(
                        description="Click 'Submit'",
                        metadata={"action": "click", "target": "Submit"},
                    ),
                    WorkflowStep(
                        description="Verify creation success",
                        metadata={"action": "verify", "target": entity},
                    ),
                ]
            )
        elif "filter" in intent:
            steps.extend(
                [
                    WorkflowStep(
                        description="Open filter controls",
                        metadata={"action": "click", "target": "Filter"},
                    ),
                    WorkflowStep(
                        description=f"Set filter for {entity}",
                        metadata={"action": "fill", "target": entity},
                    ),
                    WorkflowStep(
                        description="Verify filtered results",
                        metadata={"action": "verify", "target": entity},
                    ),
                ]
            )
        else:
            steps.append(
                WorkflowStep(
                    description=f"Perform action: {intent}",
                    metadata={"action": "heuristic", "target": intent},
                )
            )
        return steps

    def _normalize_phrase(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _augment_plan(self, plan: WorkflowPlan, doc: Doc, instruction: str) -> None:
        entity_name = self._extract_named_value(doc, instruction)
        if not entity_name:
            return
        app = plan.app.lower()
        goal = plan.goal
        if app == "linear" and "create" in goal:
            if "project" in goal:
                self._inject_name(plan, entity_name, placeholder="Fill project form")
            elif "issue" in goal:
                self._inject_name(plan, entity_name, placeholder="Fill issue form")

    def _inject_name(self, plan: WorkflowPlan, entity_name: str, placeholder: str) -> None:
        for idx, step in enumerate(plan.steps):
            if placeholder.lower() in step.description.lower() or "fill" in step.description.lower():
                plan.steps[idx] = self._classify_step(
                    WorkflowStep(
                        description=f"Fill Name: {entity_name}",
                        metadata={"action": "fill", "field": "Name", "value": entity_name},
                    )
                )
                return

    def _extract_named_value(self, doc: Doc, instruction: str) -> Optional[str]:
        match = re.search(r"(?:called|named)\s+([A-Za-z0-9][\w\s\-]+)", instruction, re.IGNORECASE)
        if match:
            return match.group(1).strip().strip("\"'")
        quoted = re.findall(r"\"([^\"]+)\"", instruction)
        if quoted:
            return quoted[-1].strip()
        for ent in doc.ents:
            if ent.label_ in {"WORK_OF_ART", "PRODUCT"} and ent.text.lower() not in {"linear", "notion"}:
                return ent.text
        return None

    def _extract_object(self, doc: Doc) -> Optional[str]:
        for chunk in doc.noun_chunks:
            if chunk.root.dep_ in {"dobj", "pobj"}:
                return chunk.text
        return None

    def _classify_step(self, step: WorkflowStep) -> WorkflowStep:
        text = step.description.strip()
        lower = text.lower()
        metadata = dict(step.metadata)
        if "action" in metadata:
            return step
        if lower.startswith("open "):
            metadata["action"] = "open"
            metadata["target"] = text.split(" ", 1)[-1]
        elif lower.startswith("navigate"):
            metadata["action"] = "navigate"
            remainder = text.lower().split("navigate", 1)[-1].strip()
            if remainder.startswith("to "):
                remainder = remainder[3:]
            metadata["target"] = remainder.strip().title() or text
        elif "click" in lower or "press" in lower:
            metadata["action"] = "click"
            metadata["target"] = self._extract_quoted(text)
        elif "fill" in lower:
            metadata["action"] = "fill"
            metadata["field"] = self._extract_field(text)
            if ":" in text:
                metadata["value"] = text.split(":", 1)[1].strip()
        elif "verify" in lower:
            metadata["action"] = "verify"
            metadata["target"] = text.split("verify", 1)[-1].strip()
        return WorkflowStep(description=step.description, metadata=metadata)

    def _extract_quoted(self, text: str) -> Optional[str]:
        match = re.search(r"'([^']+)'|\"([^\"]+)\"", text)
        if match:
            return match.group(1) or match.group(2)
        return None

    def _extract_field(self, text: str) -> Optional[str]:
        if ":" in text:
            return text.split(":", 1)[0].split()[-1]
        return None
    def lookup_base_url(self, app: str) -> str:
        from agent_a.profiles import AppProfileCatalog

        try:
            catalog = AppProfileCatalog()
            match = catalog.base_url_for(app.lower(), fallback=None)
            if match:
                return match
        except FileNotFoundError:
            pass
        return "https://www.google.com"
