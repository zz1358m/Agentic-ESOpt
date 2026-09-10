from typing import Any

from ..geometric_common import evaluate_code, score_square_packing
from ..settings_prompts import SettingsPrompts


class CIRCLEPACKINGSQUARE:
    def __init__(self, paras: Any | None = None) -> None:
        self.problem_size = 26
        self.prompts = SettingsPrompts("circle_packing_square")
        self.seed_code = (self.prompts.prompt_dir / "seed_func.txt").read_text(
            encoding="utf-8"
        )

    def evaluate(self, code_string: str) -> float | None:
        return evaluate_code(code_string, "construct_packing", score_square_packing)
