from typing import Any, Annotated, List, Tuple
from pydantic import BaseModel, Field, model_validator, StringConstraints

class GenerateOp(BaseModel):
    response: str = Field(default="", description="Your solution for this problem")


class CodeGenerateOp(BaseModel):
    code: str = Field(default="", description="Your complete code solution for this problem")


class AnswerGenerateOp(BaseModel):
    thought: str = Field(default="", description="The step by step thinking process")
    answer: str = Field(default="", description="The final answer to the question")


class FormatOp(BaseModel):
    solution: str = Field(default="", description="Your formatted answer for this problem")


class ScEnsembleOp(BaseModel):
    thought: str = Field(default="", description="The thought of the most consistent solution.")
    solution_letter: str = Field(default="", description="The letter of most consistent solution.")


class ReflectionTestOp(BaseModel):
    reflection_and_solution: str = Field(
        default="", description="Corrective solution for code execution errors or test case failures"
    )


class MdEnsembleOp(BaseModel):
    thought: str = Field(default="", description="Step-by-step analysis of the solutions to determine the best one.")
    solution_letter: str = Field(default="", description="The letter of the chosen best solution (only one letter).")


class ReviewOp(BaseModel):
    review_result: bool = Field(
        default=False,
        description="The Review Result (Bool). If you think this solution looks good for you, return 'true'; If not, return 'false'",
    )
    feedback: str = Field(
        default="",
        description="Your FeedBack for this problem based on the criteria. If the review result is true, you can put it 'nothing here'.",
    )


class ReviseOp(BaseModel):
    solution: str = Field(default="", description="Based on the feedback, revised solution for this problem")


class RetrieverOp(BaseModel):
    sp: List[Tuple[str, int]] = Field(
        default_factory=list,
        description='Predicted supporting facts, e.g., [["Title A", 3], ["Title B", 0]].'
    )
    selected_indices: List[Tuple[str, List[int]]] = Field(default_factory=list)
    selected_context: List[Tuple[str, List[str]]] = Field(default_factory=list)
    context: str = ""

class MathSolverOp(BaseModel):
    """Math solver output schema: CoT + final numeric answer (integer only)."""
    thought: str = Field(
        default="",
        description="Step-by-step chain-of-thought for solving the problem."
    )
    answer: Annotated[
        str,
        StringConstraints(strip_whitespace=True, pattern=r"^-?\d+$")
    ] = Field(
        default="",
        description="Final answer as an integer string (digits only, optional leading '-')."
    )

    @model_validator(mode="before")
    def _normalize_and_extract_number(cls, values: Any):
        """
        - 规范 thought 为字符串并去首尾空白；
        - 从 answer（或原始响应）中提取“最后一个整数”，用于稳健通过校验；
        """
        if not isinstance(values, dict):
            return values

        th = values.get("thought", "")
        values["thought"] = "" if th is None else str(th).strip()
        raw_ans = values.get("answer", "")
        raw_ans = "" if raw_ans is None else str(raw_ans)
        if raw_ans:
            import re
            nums = re.findall(r"-?\d+", raw_ans)
            if nums:
                values["answer"] = nums[-1]
        return values

    def as_int(self) -> int:
        return int(self.answer)