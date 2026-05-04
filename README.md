# AI Data Scientist

A local-first Streamlit portfolio project that runs a baseline end-to-end ML analysis over tabular CSV data using a cognitive scaffolded agent.

The repository separates:

- data science tools in `src/tools/` (real workload)
- workflow orchestration in `src/agent/` (reasoning + execution flow)
- optional integrations in `src/integrations/`

## Cognitive scaffold

The workflow is explicitly structured as:

`THOUGHTS → PLAN → MILESTONES → ACTIONS → EVIDENCE → CRITIQUE → SUMMARY`

Implemented flow nodes:

1. `understand_task`
2. `inspect_data`
3. `form_hypotheses`
4. `plan_analysis`
5. `execute_tools`
6. `evaluate_evidence`
7. `critique_result`
8. `generate_report`

`AgentState` tracks the scaffold fields:

- `user_goal`
- `dataset_summary`
- `assumptions`
- `hypotheses`
- `plan`
- `milestones`
- `actions_taken`
- `evidence`
- `critique`
- `final_summary`

## What the app does

1. Loads a CSV dataset
2. Profiles data and infers column types
3. Infers classification vs regression target behavior
4. Trains baseline scikit-learn models
5. Evaluates model quality
6. Generates permutation feature importance
7. Optionally computes SHAP signals (if installed)
8. Writes markdown + HTML report
9. Shows outputs in a Streamlit UI

## Project structure

```text
ai-data-scientist/
  README.md
  requirements.txt
  pyproject.toml
  .env.example
  .gitignore
  app.py

  src/
    agent/
    tools/
    integrations/
    utils/

  data/sample/
  reports/
  notebooks/01_demo.ipynb
  tests/
```

## Quickstart

1. Create and activate a virtual environment.
2. Install core dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) Install extras from `pyproject.toml`:

```bash
pip install -e ".[llm,graph,explain,dev]"
```

4. (Optional) Add an OpenAI key to `.env`:

```bash
cp .env.example .env
```

5. Run Streamlit:

```bash
streamlit run app.py
```

## Architecture

- `src/tools/`: pure data science functionality (load, EDA, inference, model, eval, explainability, reporting)
- `src/agent/state.py`: shared workflow state including cognitive scaffold fields
- `src/agent/cognitive_scaffold.py`: deterministic thought/assumption/hypothesis/milestone builders
- `src/agent/verifier.py`: evidence evaluation checks
- `src/agent/critic.py`: critique and risk flagging
- `src/agent/nodes.py`: workflow node implementations
- `src/agent/graph.py`: LangGraph builder + deterministic sequential fallback
- `src/integrations/openai_client.py`: optional OpenAI planner wrapper (`OPENAI_API_KEY` only)
- `src/integrations/langchain_adapter.py`: optional LangChain-friendly adapter stub
- `app.py`: Streamlit UI

## Optional integrations and fallbacks

- No API key? Planning falls back to deterministic rule-based logic.
- No `langgraph` installed? Workflow runs as deterministic sequential Python.
- No `shap` installed? Explainability uses permutation importance only.
- No paid APIs are required for local execution.

Optional packages:

- `llm` extras: `openai`, `langchain`
- `graph` extras: `langgraph`
- `explain` extras: `shap`
- `dev` extras: `pytest`
- `all` extras: all optional packages above

## Tests

Run:

```bash
pip install -e ".[dev]"
pytest -q
```
