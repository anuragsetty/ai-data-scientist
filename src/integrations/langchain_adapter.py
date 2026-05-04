from __future__ import annotations

from collections.abc import Callable
from typing import Any


def wrap_function_as_tool(name: str, fn: Callable[..., Any], description: str) -> dict[str, Any]:
    """
    Minimal adapter stub for future LangChain integration.
    Returns a serializable descriptor to keep this repo dependency-light.
    """
    return {"name": name, "description": description, "callable": fn}
