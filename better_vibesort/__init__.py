"""
Vibesort with guarantees
"""

import textwrap
from typing import Any, Callable, cast

from lark import Lark, UnexpectedCharacters, UnexpectedInput
from openai import Client, OpenAIError
from openai.types.responses import ResponseCustomToolCall, ResponseOutputItem

__all__ = ["better_vibesort"]

class VibeCheckFailedError(Exception):
    """Exception raised when vibesort fails."""

try:
    client = Client()
except OpenAIError as e:
    raise VibeCheckFailedError("set OPENAI_API_KEY env variable to use vibesort") from e


def _make_list_grammar(n: int) -> str:
    """
    Make a Lark grammar for a python list of integers with length n.
    """
    if n == 0:
        int_pattern = ""
    elif n > 0:
        int_pattern = "INT" + ' "," INT' * (n - 1)
    else:
        raise ValueError(f"{n} not nat")

    return textwrap.dedent(
        f"""
        start: "[" {int_pattern} "]"
        %import common.INT
        %import common.WS
        %ignore WS
    """
    )


def _parse_list(text: str, n: int) -> list[int]:
    """
    Use the grammar to safely parse the model output into a list of integers
    """
    try:
        grammar = _make_list_grammar(n)
        parser = Lark(grammar, parser="lalr")
        tree = parser.parse(text)
        vals = [
            int(t.value)
            for t in tree.scan_values(lambda v: hasattr(v, "type") and v.type == "INT")
        ]
        return vals
    except (UnexpectedInput, UnexpectedCharacters) as e:
        raise ValueError(f"Invalid syntax: {e}") from e




def _maybe_custom_tool_call(response_item: ResponseOutputItem):
    if isinstance(response_item, ResponseCustomToolCall):
        return cast(ResponseCustomToolCall, response_item)
    else:
        return None


def better_vibesort(
    lst: list[Any], key: Callable[[Any], Any] = lambda x: x
) -> list[Any]:
    """
    Vibesort with grammar guarantees.

    Args:
        lst: The list of items to sort. Can contain any hashable objects.
        key: A callable that extracts a comparison key from each element.
             Defaults to the built-in hash function.

    Returns:
        A new sorted list.
    """
    n = len(lst)

    keys_to_values = {key(obj): obj for obj in set(lst)}
    values_to_keys = {v: k for k, v in keys_to_values.items()}
    keys = [values_to_keys[value] for value in lst]

    sort_prompt = f"Respond by calling the sorted_grammar tool with the sorted indices (zero-indexed) of the <given_list>. <example> [1, 3, 2] -> [0, 2, 1] </example>. <given_list>{keys}</given_list>"

    grammar = _make_list_grammar(n)

    response = client.responses.create(
        model="gpt-5",
        input=sort_prompt,
        text={"format": {"type": "text"}},
        reasoning={"effort": "minimal"},
        tools=[
            {
                "type": "custom",
                "name": "sorted_grammar",
                "description": "Present your sorted indices (zero-indexed) of the given python list to the user as required by the instructions.",
                "format": {"type": "grammar", "syntax": "lark", "definition": grammar},
            },
        ],
        parallel_tool_calls=False,
    )

    if len(response.output) < 2:
        raise ValueError(f"Failed to sort list: {response.output[0]}")

    if custom_tool_call := _maybe_custom_tool_call(response.output[1]):
        sorted_inds = _parse_list(custom_tool_call.input, n)
        sorted_values = [lst[ind] for ind in sorted_inds]
        return sorted_values
    else:
        raise VibeCheckFailedError()
