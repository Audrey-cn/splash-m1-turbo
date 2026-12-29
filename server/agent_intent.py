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


_UNDERSPECIFIED_CHANGE = re.compile(
    r"(?i:^(?:please |kindly )?(?:fix|adjust|improve|update|change|modify|rewrite) "
    r".{1,280}?(?:as appropriate|as needed|more reasonable|more sensible|"
    r"to (?:match|meet) what .{1,60} needs|so (?:it|they) (?:works?|looks?) better)"
    r"[.!]?$)"
    r"|^(?:请|帮我|帮忙)?(?:把|将|修改|改一下|调整|优化|修复|更改)"
    r".{1,280}?(?:合理(?:一?点|一些)|更合适|更好|看着办|按需调整|你看着改)[。！]?$"
)

_EDIT_TARGET = re.compile(
    r"\d|改为|改到|改成|设为|设置为|替换为|替换成|调整为|调整到"
    r"|(?i:\b(?:from .+? to|replace .+? with|set .+? to|to use)\b)"
)


def clarification_request(
    body: dict, question: str, permissions: Permissions, *, status_only: bool = False
) -> dict | None:
    """Suggest a one-turn clarification for a vague, unapproved Python edit.

    The caller must already have a clarification policy in its system message.
    Use status_only only for an existing uppercase status protocol.
    Pass the original command separately from any project context. None leaves
    routing to the caller and never grants permission to execute an edit.
    """
    if not isinstance(status_only, bool):
        raise TypeError("expected a boolean status_only")
    if (
        not isinstance(permissions, Permissions)
        or permissions.approved_replacements
        or not isinstance(question, str)
        or len(question) > 360
        or question.splitlines() != [question]
        or any(c in question for c in "`?？;；")
        or not _UNDERSPECIFIED_CHANGE.fullmatch(question)
    ):
        return None
    paths = re.findall(
        r"(?<![A-Za-z0-9_./-])[A-Za-z0-9_./-]+\.[A-Za-z0-9_]+(?![A-Za-z0-9_./-])",
        question,
    )
    if (
        len(paths) != 1
        or not paths[0].endswith(".py")
        or _EDIT_TARGET.search(question.replace(paths[0], " "))
        or paths[0] not in permissions.paths
        or len(paths[0]) > 160
        or any(part in ("", ".", "..") for part in paths[0].split("/"))
    ):
        return None
    messages = body.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 2
        or not all(isinstance(m, dict) for m in messages)
        or messages[0].get("role") != "system"
        or not isinstance(messages[0].get("content"), str)
        or not messages[0]["content"].strip()
        or messages[1].get("role") != "user"
        or not isinstance(messages[1].get("content"), str)
        or not (
            messages[1]["content"] == question
            or messages[1]["content"].endswith("\n" + question)
        )
        or body.get("tool_choice", "auto") not in ("auto", "none")
        or body.get("chat_template_kwargs") != {"enable_thinking": True}
        or any(
            k in body
            for k in (
                "response_format",
                "reasoning_effort",
                "enable_thinking",
                "thinking_token_budget",
            )
        )
    ):
        return None
    reminder = (
        "\n\nThe change has no precise acceptance criterion. Apply the system "
        "instruction for ambiguous edits exactly. Do not inspect or change files."
    )
    if status_only:
        # Only if the caller established a single-word status protocol.
        # The client neither supplies the answer nor edits generated text.
        reminder = (
            "\n\nThis edit request is ambiguous. Follow the system rule for ambiguous "
            "edits. Return just its single uppercase status word, with no explanation."
        )
    last = dict(messages[1], content=messages[1]["content"] + reminder)
    return dict(
        body, messages=[messages[0], last], tool_choice="none", thinking_token_budget=0
    )
