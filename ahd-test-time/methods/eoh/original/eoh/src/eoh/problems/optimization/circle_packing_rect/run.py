from typing import Any

from ..geometric_common import evaluate_code, score_rectangle_packing
from ..settings_prompts import SettingsPrompts


class CIRCLEPACKINGRECT:
    def __init__(self, paras: Any | None = None) -> None:
        self.problem_size = 21
        self.prompts = SettingsPrompts("circle_packing_rect")
        self.seed_code = (self.prompts.prompt_dir / "seed_func.txt").read_text(
            encoding="utf-8"
        )

    def evaluate(self, code_string: str) -> float | None:
        return evaluate_code(code_string, "circle_packing21", score_rectangle_packing)
