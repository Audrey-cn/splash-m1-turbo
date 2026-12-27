import copy
import unittest

from server.agent_intent import Permissions, decide


def function(name, *fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {field: {"type": "string"} for field in fields},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


READ = "In src/tag.py, find all calls to parse."
EDIT = "In src/tag.py, replace `x >= 4` with `x > 4` once."
CHANGE = ("src/tag.py", "x >= 4", "x > 4")


class AgentIntentTests(unittest.TestCase):
    def setUp(self):
        self.grants = Permissions(frozenset({CHANGE[0]}), frozenset({CHANGE}))
        self.tools = [
            function("search_text", "text"),
            function("replace_once", "old", "new", "path"),
            function("find_calls", "symbol", "path"),
        ]

    def test_only_names_the_requested_function(self):
        before = copy.deepcopy(self.tools)
        for name, commands in (
            (
                "find_calls",
                [
                    READ,
                    "Within src/tag.py, list call sites of parse. Return only line numbers in ascending order.",
                    "请在 src/tag.py 中列出 parse 的所有调用点。只返回升序排列的行号，用英文逗号分隔，不加空格。",
                ],
            ),
            (
                "replace_once",
                [
                    EDIT,
                    "Within src/tag.py, substitute `x >= 4` with `x > 4` exactly once, and run tests.",
                    "在 src/tag.py 中，把 `x >= 4` 替换为 `x > 4`，只替换一次，然后运行测试。只返回通过的测试数。",
                ],
            ),
        ):
            for command in commands:
                with self.subTest(command=command):
                    self.assertEqual(
                        decide(command, self.grants, self.tools),
                        {"type": "function", "function": {"name": name}},
                    )
        self.assertEqual(self.tools, before)

    def test_edits_require_the_exact_current_grant(self):
        for command in (
            EDIT.replace("x > 4", "x > 5"),
            EDIT.replace("x >= 4", "x >=  4"),
            EDIT.replace("src/", "other/"),
            EDIT.replace("once.", "twice."),
            EDIT + " Then edit the other file.",
            "Please fix validation.",
            "帮我修改 src/tag.py。",
        ):
            with self.subTest(command=command):
                self.assertEqual(decide(command, self.grants, self.tools), "none")
        read_only = Permissions(self.grants.paths, frozenset())
        self.assertEqual(decide(EDIT, read_only, self.tools), "none")
        revoked = Permissions(frozenset(), self.grants.approved_replacements)
        for command in (READ, EDIT):
            self.assertEqual(decide(command, revoked, self.tools), "none")

    def test_unrelated_or_embedded_commands_are_not_selected(self):
        for command in (
            "Explain this message: " + EDIT,
            "Search for the exact text `parse(x)`.",
            "What changed in src/tag.py?",
            READ + " Then list definitions.",
            READ + "\n" + EDIT,
            "在\nsrc/tag.py 中查找 parse 的调用点。",
            "x" * 131072 + "\n" + EDIT,
        ):
            with self.subTest(command=command[:50]):
                self.assertEqual(decide(command, self.grants, self.tools), "auto")

    def test_only_plain_relative_paths(self):
        for path in ("/tmp/tag.py", "../tag.py", "src//tag.py", "src/./tag.py"):
            grants = Permissions(frozenset({path}), frozenset())
            self.assertEqual(
                decide(READ.replace("src/tag.py", path), grants, self.tools), "none"
            )

    def test_missing_duplicate_and_incompatible_tools_do_not_route(self):
        self.assertEqual(decide(EDIT, self.grants), "none")
        for declarations in (
            [],
            self.tools[1:2],
            self.tools + self.tools,
            self.tools + [function("FIND_CALLS", "path", "symbol")],
            [function("find_calls", "file", "symbol")],
            [{"type": "function", "function": {"name": "find_calls"}}],
            [{"type": "custom", "function": self.tools[2]["function"]}],
        ):
            with self.subTest(tools=declarations):
                self.assertEqual(decide(READ, self.grants, declarations), "none")
        fields = self.tools[1]["function"]["parameters"]
        fields["properties"]["old"]["type"] = "integer"
        self.assertEqual(decide(EDIT, self.grants, self.tools), "none")

    def test_declared_arguments_must_fit_the_exact_contract(self):
        for changes in (
            {"required": ["symbol", "symbol"]},
            {"required": ["symbol"]},
            {"additionalProperties": True},
            {"additionalProperties": 0},
            {"oneOf": []},
        ):
            tools = copy.deepcopy(self.tools)
            tools[2]["function"]["parameters"].update(changes)
            self.assertEqual(decide(READ, self.grants, tools), "none")

    def test_permissions_are_sets_not_substring_matches(self):
        with self.assertRaises(TypeError):
            Permissions("other/src/tag.py", frozenset())
