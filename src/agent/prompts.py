PLANNING_PROMPT = """
You are a practical data scientist. Given dataset profile and inferred columns,
produce a concise JSON plan for baseline tabular modeling with sklearn.
Return keys:
- feature_columns (list[str])
- preprocessing_notes (list[str])
- model_candidates (list[str])
- evaluation_focus (list[str])
"""
