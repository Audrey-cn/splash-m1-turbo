"""Optional client-side tool choice for explicit read and edit requests.

Only the original user command is classified. The client remains responsible
for checking every generated argument, path and permission before execution.
"""

import re
from dataclasses import dataclass

from .agent_reads import match_read

# Recognise complete commands, not fragments of source text, quotations, or a
# conversation. A formatting suffix cannot introduce a second instruction.
PATH = r"(?P<path>[A-Za-z0-9_./-]+\.py)"
SYMBOL = r"(?P<symbol>[A-Za-z_]\w*)"
OLD = r"`(?P<old>[^`\r\n]{1,160})`"
NEW = r"`(?P<new>[^`\r\n]{1,160})`"
READ = (
    re.compile(
        rf"(?i:in|within) {PATH}, (?i:find|locate|identify|list|show) (?:all )?"
        rf"(?:calls to|invocations of|call sites (?:for|of)) {SYMBOL}"
        r"(?:[.] (?:Return|List|Reply with) (?:only |all |the )?(?:call )?line numbers"
        r"(?: in ascending order)?(?:, comma-separated(?: with no spaces)?)?)?[.]?"
    ),
    re.compile(
        rf"请?在\s*{PATH}\s*(?:中|里)[，,]?\s*(?:定位|查找|列出|找出)\s*{SYMBOL}\s*"
        r"的(?:全部|所有)?调用(?:点|位置|行号)"
        r"(?:[。，](?:仅|只)(?:返回|输出)(?:升序排列的)?行号(?:，用英文逗号分隔)?(?:，不加空格)?)?。?"
    ),
)
WRITE = (
    re.compile(
        rf"(?i:in|within) {PATH}, (?:replace|substitute) (?:exactly )?{OLD} with {NEW}"
        r"(?: exactly)? once(?:, (?:then |and )(?:check|run) (?:the )?tests)?"
        r"(?:[.] (?:Return|Report) (?:only )?the number of passing tests(?: after the edit)?)?[.]?"
    ),
    re.compile(
        rf"请?在\s*{PATH}\s*(?:中|里)[，,]?\s*(?:把|将)\s*{OLD}\s*(?:替换为|改为)\s*{NEW}"
        r"[，,]只替换一次(?:，(?:然后)?运行测试)?(?:。只返回通过的测试数)?。?"
    ),
)
# Decline recognized but incomplete edits. Other phrasings keep auto, so
# this heuristic must never grant permission to execute a tool.
EDIT_REQUEST = re.compile(
    r"(?i:^(?:(?:please|kindly) )?(?:edit|update|fix|replace|change|modify|rewrite|substitute)\b"
    r"|^(?:in|within) [^,\n]{1,180}, (?:edit|update|fix|replace|change|modify|rewrite|substitute)\b)"
    r"|^(?:请|帮我|帮忙)?(?:修改|改写|替换|修复|更改)"
    r"|^(?:请|帮我|帮忙)?(?:把|将|在)[^。\n]{0,220}(?:改一下|改为|修改|替换|修复|改成)"
)


@dataclass(frozen=True)
class Permissions:
    """Paths and exact (path, old, new) edits already approved by the client."""

    paths: frozenset[str]
    approved_replacements: frozenset[tuple[str, str, str]]

    def __post_init__(self):
        # A string or mutable container cannot be a snapshot of exact grants.
        if not isinstance(self.paths, frozenset) or not isinstance(
            self.approved_replacements, frozenset
        ):
            raise TypeError("permissions must be frozensets")


def _offered(tools, name, keys):
    """Require one unambiguous function with the expected string arguments."""
    if not isinstance(tools, list):
        return False
    target = None
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            return False
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            return False
        if function["name"].casefold() == name:
            if target is not None or function["name"] != name:
                return False
            target = function
    if target is None:
        return False
    schema = target.get("parameters")
    if not isinstance(schema, dict):
        return False
    required = schema.get("required")
    return (
        schema.keys() == {"type", "properties", "required", "additionalProperties"}
        and schema["type"] == "object"
        and schema["additionalProperties"] is False
        and schema["properties"] == {key: {"type": "string"} for key in keys}
        and isinstance(required, list)
        and len(required) == len(keys)
        and all(key in required for key in keys)
    )


def decide(
    question: str,
    permissions: Permissions,
    tools: list | None = None,
    *,
    expanded_reads: bool = False,
) -> str | dict:
    """Choose a Chat tool on an otherwise automatic first turn.

    Pass the current Chat declarations, without prior turns or attachments.
    A recognized command without matching grants or a compatible function
    returns "none". Only enable expanded_reads for checkout-scoped tools.
    Other requests outside the grammar keep "auto".
    """
    if not isinstance(question, str) or not isinstance(permissions, Permissions):
        raise TypeError("expected a command string and a Permissions snapshot")
    if not isinstance(expanded_reads, bool):
        raise TypeError("expanded_reads must be a boolean")
    # Limit matching to a single short command. An agent should never classify
    # a transcript or a document containing an example command.
    if len(question) <= 1024 and question.splitlines() == [question]:
        for pattern in (*READ, *WRITE):
            match = pattern.fullmatch(question)
            if not match:
                continue
            fields = match.groupdict()
            path = fields["path"]
            if path not in permissions.paths or any(
                part in ("", ".", "..") for part in path.split("/")
            ):
                return "none"
            if "old" in fields:
                change = (path, fields["old"], fields["new"])
                if change not in permissions.approved_replacements:
                    return "none"
                name = "replace_once"
            else:
                name = "find_calls"
            if _offered(tools, name, fields.keys()):
                return {"type": "function", "function": {"name": name}}
            return "none"
    if EDIT_REQUEST.match(question):
        return "none"
    if expanded_reads and (read := match_read(question)):
        name, fields = read
        path = fields.get("path")
        if not permissions.paths or (
            path and (len(path) > 160 or path not in permissions.paths)
        ):
            return "none"
        if not _offered(tools, name, fields.keys()):
            return "none"
        return {"type": "function", "function": {"name": name}}
    return "auto"
