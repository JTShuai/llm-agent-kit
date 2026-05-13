"""
LLM Task
========

A structured LLM task bundles a prompt template, input arguments,
and an output validation schema into a single composable unit.
"""

import json
import re
from typing import Generic, List, Optional, TypeVar

from pydantic import ValidationError

from llm_agent_kit._types import Paths
from llm_agent_kit._utils import setup_path
from llm_agent_kit.config import CallOptions
from llm_agent_kit.errors import OutputValidationError, TemplateError
from llm_agent_kit.schemas import LLMTaskOutputs, PromptArgs

T = TypeVar("T", bound=LLMTaskOutputs)


def _llm_post_process(llm_output: str) -> str:
    """Clean LLM output by stripping Markdown code blocks."""
    cleaned = llm_output.replace("```json", "").replace("```", "")
    return cleaned.strip()


def extract_json(raw: str) -> str:
    """Robustly extract a JSON object or array from raw LLM output.

    Handles:
    - Markdown code blocks (```json ... ```)
    - Preamble/postamble text ("Here is the JSON:" ...)
    - Falls back to full string if no JSON block found.
    """
    # Step 1: Try to find a fenced code block
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", raw, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    # Step 2: Try to find the outermost { ... } or [ ... ]
    for open_char, close_char in [("{", "}"), ("[", "]")]:
        start = raw.find(open_char)
        if start == -1:
            continue
        # Find the matching closing bracket
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == open_char:
                depth += 1
            elif raw[i] == close_char:
                depth -= 1
                if depth == 0:
                    return raw[start : i + 1]

    # Step 3: Fallback — return stripped string
    return raw.strip()


class LLMTask(Generic[T]):
    """A structured LLM task = prompt template + input schema + output schema.

    ``n`` (number of completions) is NOT stored here — it is an
    execution-time concern passed to ``agent.run(task, n=...)``.
    """

    def __init__(
        self,
        prompt_template_path: Paths,
        prompt_args: PromptArgs,
        output_type: type[T],
        image_path_list: Optional[List[Paths]] = None,
        call_options: Optional[CallOptions] = None,
    ):
        self.prompt_template_path = prompt_template_path
        self.prompt_args = prompt_args
        self.output_type = output_type
        self.image_path_list = image_path_list
        self.call_options = call_options

    def build_prompt(self) -> str:
        """Load the template file and format it with prompt_args."""
        try:
            path = setup_path(self.prompt_template_path, is_file=True, mkdir=False)
            with path.open("r", encoding="utf-8") as f:
                template = f.read()
            return template.format(**self.prompt_args.model_dump())
        except FileNotFoundError as e:
            raise TemplateError(f"Template not found: {self.prompt_template_path}") from e
        except KeyError as e:
            raise TemplateError(
                f"Missing template variable {e} in {self.prompt_template_path}"
            ) from e

    def validate(self, raw_output: str) -> T:
        """Extract JSON from raw output and validate against output_type.

        Uses robust JSON extraction before Pydantic validation.
        """
        try:
            cleaned = extract_json(raw_output)
            return self.output_type.model_validate_json(cleaned)
        except (ValidationError, json.JSONDecodeError) as e:
            raise OutputValidationError(
                f"Failed to validate LLM output against {self.output_type.__name__}: {e}\n"
                f"Raw output:\n{raw_output[:500]}"
            ) from e
