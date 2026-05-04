from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any


@dataclass
class OpenAIPlanner:
    client: Any
    model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> "OpenAIPlanner | None":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            return cls(client=client)
        except Exception:
            return None

    def safe_plan(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        try:
            response = self.client.responses.create(
                model=self.model,
                input=[
                    {
                        "role": "system",
                        "content": "Return compact JSON only for baseline tabular ML planning.",
                    },
                    {"role": "user", "content": json.dumps(payload)},
                ],
                temperature=0,
            )
            text = response.output_text
            if not text:
                return None
            return json.loads(text)
        except Exception:
            return None
