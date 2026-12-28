"""Recognize standalone read commands. The caller checks scope and declarations."""

from __future__ import annotations

import keyword
import re

_PATH = r"(?P<path>(?:[a-z0-9_-][a-z0-9_.-]*/)*[a-z0-9_-][a-z0-9_.-]*\.py)"
_SYMBOL = r"(?P<symbol>[a-z_][a-z0-9_]{0,159})"
_UNRESOLVED = frozenset(
    "a all and any class classes code constructor constructors def definitions "
    "every file function functions here it its methods module only or that the "
    "them there these they this those to unqualified".split()
)
_ASK = r"(?:(?:can|could|would) you |please )?"
_FIND = r"(?:find|list|locate|identify|show|point out)"
_LINE = r"(?:what|which) (?:source )?lines?"
_VERB = r"(?:actually |directly )?(?:calls?|invokes?)"
_SITES = r"(?:all |every )?(?:actual |direct )?(?:calls? to|call sites? (?:for|of)|invocations? of)"
_PY = r"(?:(?:the )?(?:Python )?(?:function |class )?)"
_CN_ASK = r"(?:请|帮我|麻烦)?"
_CN_WHERE = r"(?:哪(?:些|一)?(?:行|处|个位置)|哪里)"
_CN_SCOPE = rf"(?:在\s*)?{_PATH}\s*(?:里|中)?[，,]?\s*"

# Match the complete leading request. No wildcard identifiers, quoted examples,
# inferred writes, or implicit path resolution. Only formatting or exclusions
# can follow the request. Function-like literal text stays with the baseline.
_FORMS = {
    "find_calls": (
        rf"{_ASK}{_LINE} (?:in|of) {_PATH} {_VERB} {_SYMBOL}",
        rf"{_ASK}where (?:in|does) {_PATH} {_VERB} {_SYMBOL}",
        rf"{_ASK}(?:check|scan|inspect|review|search) {_PATH} for {_SITES} {_SYMBOL}",
        rf"{_ASK}{_FIND} {_SITES} {_SYMBOL} (?:in|within) {_PATH}",
        rf"{_ASK}(?:in|within) {_PATH}, (?:{_LINE} {_VERB}|{_FIND} {_SITES}) {_SYMBOL}",
        rf"{_CN_ASK}{_CN_SCOPE}{_CN_WHERE}\s*(?:实际|真正|真的|直接)?调用了?\s*{_SYMBOL}",
        rf"{_CN_ASK}{_CN_SCOPE}的?\s*{_SYMBOL}\s*在{_CN_WHERE}被调用了?",
        rf"{_CN_ASK}{_CN_SCOPE}(?:定位|列出|找出|查找)\s*{_SYMBOL}\s*的(?:所有|全部)?调用(?:点|位置|行号)",
    ),
    "find_definition": (
        rf"{_ASK}where (?:is|was) {_PY}{_SYMBOL} defined",
        rf"{_ASK}(?:{_FIND}|where is) (?:the )?definition of {_PY}{_SYMBOL}",
        rf"{_ASK}where does (?:the )?definition of {_PY}{_SYMBOL} (?:start|begin)",
        rf"{_CN_ASK}(?:定位|找出|查找|找到|列出|跳到|我想跳到)\s*(?:Python\s*)?(?:函数|类)?\s*{_SYMBOL}"
        r"\s*的?(?:函数|类)?定义(?:的位置)?(?:[，,]\s*(?:应该|要)?看哪里)?",
        rf"{_SYMBOL}\s*(?:是)?在(?:哪(?:一?行|里|个文件))定义的?",
    ),
    "show_diff": (
        rf"{_ASK}(?:inspect|view|read|check|show|review) (?:the )?unstaged (?:Git )?(?:patch|diff) (?:for|of) {_PATH}",
        rf"{_CN_ASK}(?:只)?(?:查看|看看|检查|看下|看一下)\s*{_PATH}\s*的未暂存(?:的)?(?:补丁|差异)",
    ),
}
_RULES = tuple(
    (
        name,
        re.compile(
            pattern + r"(?=\s*(?:[.](?:\s|$)|[?？。，,]|$))", re.ASCII | re.IGNORECASE
        ),
    )
    for name, patterns in _FORMS.items()
    for pattern in patterns
)

_IGNORE = re.compile(
    r"(?:skip|exclude|ignore) (?:the )?(?:(?:class|function) )?"
    r"(?:imports?|definitions?|declarations?)(?: and passing it as a value)?"
    r"(?=$| and (?:return|give|list|show|report|output) )",
    re.ASCII | re.IGNORECASE,
)
_FORMAT = frozenset(
    "return give reply answer report output print list just only show with "
    "line lines number numbers sorted ascending order from low to high in by "
    "commas comma-separated separated no spaces without whitespace space the "
    "and or alone as a please".split()
)
_WORDS = {
    "find_calls": _FORMAT,
    "find_definition": _FORMAT | {"relative_path:line_number", "path:line"},
    "show_diff": _FORMAT
    | frozenset(
        "+ plus marker sign indentation leading new added source full code".split()
    ),
}
_CN_FORMAT = re.compile(
    r"只|仅|请|要|给我|给|回复|返回|告诉我|输出|写|一个|匹配的|唯一|相对路径:行号|行号|"
    r"按|从小到大|升序排列|升序|的|用|英文|逗号|分隔|隔开|不加空格|不要空格|就行|"
    r"贴|新增|那行|源码|去掉|缩进|行首|加号|和|去除|补丁标记|前导空格|保留冒号"
)
_CN_EXCLUSION = re.compile(
    r"(?:忽略|排除|跳过)(?:函数定义|定义|导入(?:语句)?)|"
    r"(?:别|不要)把(?:函数定义|导入语句)算进去|"
    r"(?:导入(?:语句)?|定义)(?:和(?:把它)?(?:当|作为)参数(?:传递|传进去)(?:的地方)?)?都?不算"
)


def _suffix_ok(tail: str, tool: str) -> bool:
    """Allow a small vocabulary of result formats and exclusion clauses."""
    for part in re.split(r"[.。?？,，]", tail):
        part = part.strip()
        if not part or (tool == "find_calls" and _CN_EXCLUSION.fullmatch(part)):
            continue
        if tool == "find_calls" and (qualifier := _IGNORE.match(part)):
            rest = part[qualifier.end() :]
            if not rest:
                continue
            part = rest
        if set(part.lower().split()) <= _WORDS[tool]:
            continue
        compact = part.replace(" ", "")
        if "相对路径" in compact and tool != "find_definition":
            return False
        if (
            any(word in compact for word in ("新增", "源码", "缩进", "补丁"))
            and tool != "show_diff"
        ):
            return False
        if _CN_FORMAT.sub("", compact):
            return False
    return True


def match_read(question: str) -> tuple[str, dict[str, str]] | None:
    if len(question) > 384 or not question.isprintable():
        return None
    text = question.strip()
    for tool, form in _RULES:
        match = form.match(text)
        if not match or not _suffix_ok(text[match.end() :], tool):
            continue
        fields = match.groupdict()
        symbol = fields.get("symbol")
        if symbol and (keyword.iskeyword(symbol) or symbol.lower() in _UNRESOLVED):
            return None
        return tool, fields
    return None
