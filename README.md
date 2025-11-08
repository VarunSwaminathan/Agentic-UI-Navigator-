# Agent B

Agent B is an autonomous browser agent scaffold that interprets natural-language instructions from Agent A, plans workflows with local NLP + LLM tooling, executes steps in live web apps via Playwright, and captures rich visual/DOM telemetry for verification.

## Features
- **Task parsing pipeline**: SpaCy intent/entity extraction, optional Rasa interpreter, and Ollama/Llama fallback for generalization.
- **Reusable knowledge**: YAML task library plus UI selector registry for Linear, Notion, and future apps.
- **Generalized planner**: When no template exists, the parser produces heuristic plans with structured metadata so the executor can operate on unseen apps/tasks.
- **Automation core**: Async Playwright driver with heuristic actions, CV/OCR-ready perception hooks, and adaptive retry controller powered by SentenceTransformers semantic matching.
- **Visual intelligence**: Screenshot + DOM capture per step, OpenCV diffing, and structured session artifacts.
- **Self-correction loop**: Retry controller plugs into executor/perception to verify DOM/visual changes before proceeding.

## Project Layout
```
agent_b/
├── main.py               # CLI orchestrator
├── parser.py             # SpaCy/Rasa/Ollama planner
├── executor.py           # Playwright automation engine
├── perception.py         # Screenshots, DOM dumps, visual diffing
├── state_manager.py      # Session folder + artifact tracking
├── retry_controller.py   # Feedback-driven retries
├── ui_strategies.py      # App-specific selector hints
├── patterns/
│   └── task_library.yaml # Reusable YAML workflows
└── utils/
    └── logger.py         # Structured logger
agent_a/
├── main.py               # Agent A dispatcher (interactive/CLI)
├── profiles.py           # Loads app metadata
└── app_profiles.yaml     # Base URLs + login hints
sessions/                # Auto-created at runtime for artifacts
```

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download a spaCy model (default `en_core_web_sm`):
   ```bash
   python -m spacy download en_core_web_sm
   ```
4. Install and run Ollama locally, then pull `llama3` for richer planning:
   ```bash
   ollama pull llama3
   ```

## Example Run
### Create a project in Linear
```bash
python -m agent_b.main "Create a project in Linear called UI State" --base-url https://linear.app --execute
```
Sample parsed plan:
```json
{
  "app": "Linear",
  "goal": "create project",
  "steps": [
    {"description": "Open Linear workspace"},
    {"description": "Navigate to project list"},
    {"description": "Click 'New Project'"},
    {"description": "Fill form fields"},
    {"description": "Click 'Create Project'"},
    {"description": "Wait for success message"}
  ]
}
```
Execution captures screenshots/DOM in `./sessions/session_YYYYMMDD_HHMMSS/` and logs structured output such as:
```
Captured 5 UI states in 13.4 s for: "Create a project in Linear"
Session stored at ./sessions/session_2025-11-06_14-22-33/
```
When the browser opens, complete any required login/2FA, then return to the terminal and press Enter when prompted so the workflow can continue.

## Task Library & Patterns
Modify `agent_b/patterns/task_library.yaml` to expand reusable flows per app/intent. Add UI selector hints via `agent_b/ui_strategies.py` to guide heuristic DOM targeting. When no entry exists, Agent B falls back to a heuristic plan builder that infers actions (open, navigate, click, fill, verify) from the instruction itself, so it can operate on apps it has never seen before with the help of semantic DOM matching.

To preview those generalized plans without touching a browser, run:


## Outputs
After each run, check the session directory for:
- `NN_step.png` screenshots and `_diff.png` visual deltas
- `dom_NN.html` DOM dumps
- `actions.json` structured action log
- `session_log.txt` (if `StructuredLogger` file path configured)

This system is fully local, using only open-source dependencies, and is structured for rapid extension across new web applications.
