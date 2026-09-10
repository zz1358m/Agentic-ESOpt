from typing import Any

from ..geometric_common import evaluate_code, score_heilbronn_reference_ratio
from ..settings_prompts import SettingsPrompts


class HEILBRONNCONVEX:
    def __init__(self, paras: Any | None = None) -> None:
        self.problem_size = 13
        self.prompts = SettingsPrompts("heilbronn_convex")
        self.seed_code = (self.prompts.prompt_dir / "seed_func.txt").read_text(
            encoding="utf-8"
        )

    def evaluate(self, code_string: str) -> float | None:
        return evaluate_code(
            code_string,
            "heilbronn_convex13",
            score_heilbronn_reference_ratio,
        )
