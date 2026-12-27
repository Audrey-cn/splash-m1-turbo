"""Client-side context planning for Chat agents. Only the standard library.

Count each path with the same optional document removed. Before every live
request, count again with the actual history, tool results and chosen document.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass


def _positive(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"expected positive integer {label}")
    return value


@dataclass(frozen=True)
class Turn:
    """The entire rendered input count and one explicit generation limit."""

    input_tokens: int
    output_tokens: int

    def __post_init__(self):
        _positive(self.input_tokens, "input tokens")
        _positive(self.output_tokens, "output tokens")

    @classmethod
    def from_chat(cls, body: dict, measure: Callable[[dict], int]):
        """Use Chat alias precedence, treating a top-level null as omitted."""
        output = body.get("max_completion_tokens")
        if output is None:
            output = body.get("max_tokens")
        _positive(output, "output limit")
        return cls(measure(body), output)


@dataclass(frozen=True)
class Plan:
    """All counts are tokens. Reserve includes the alignment margin."""

    context: int
    extra_tokens: int
    reserve: int
    alignment_margin: int


def plan_context(
    requested: int,
    limit: int,
    paths: Iterable[Iterable[Turn]],
    *,
    margin: int = 0,
    page_size: int = 32,
) -> Plan:
    """Bound the first prompt by the largest requirement on any one path.

    Requested is the target size of the first path's first prompt with the
    optional document. Each measured turn includes its complete fixed history
    with placeholders for prior outputs. Charge every output allowance on
    that path so far, even when the placeholder already covers part of it.
    Margin covers additions such as a tool hint absent from the probes.
    """
    _positive(requested, "requested context")
    _positive(limit, "context limit")
    _positive(page_size, "page size")
    if type(margin) is not int or margin < 0:
        raise ValueError("expected non-negative integer margin")

    fixed = None
    peak = 0
    for path in paths:
        outputs = 0
        for turn in path:
            if not isinstance(turn, Turn):
                raise ValueError("each path must contain Turn measurements")
            if fixed is None:
                fixed = turn.input_tokens
            outputs += turn.output_tokens
            peak = max(peak, turn.input_tokens + outputs)
        if not outputs:
            raise ValueError("empty path")
    if fixed is None:
        raise ValueError("at least one path is required")

    reserve = peak - fixed + margin
    target = min(requested, limit - reserve)
    if target < fixed:
        raise ValueError("cannot fit fixed prompt and complete output budget")
    # Preserve the requested fork's offset when reducing the document by
    # whole pages. Alignment gives way if that would remove fixed history.
    context = max(fixed, target - (target - requested) % page_size)
    padding = target - context
    return Plan(context, context - fixed, reserve + padding, padding)


def ensure_fit(body: dict, limit: int, measure: Callable[[dict], int]) -> int:
    """Count the actual Chat request and refuse an overrun without editing it."""
    _positive(limit, "context limit")
    turn = Turn.from_chat(body, measure)
    if turn.input_tokens + turn.output_tokens > limit:
        raise ValueError(
            f"insufficient full output budget: {turn.input_tokens} input + "
            f"{turn.output_tokens} output > {limit}"
        )
    return turn.input_tokens
