"""Opt-in prompt ordering for Qwen tools, without an HTTP server or weights."""

import copy
import json
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from server.chat_format import FLINT, QWEN
from server.chat_templates import ChatTemplates
from server.dialects import anthropic, responses
from server.errors import APIError
from server.frontend import Frontend
from server.tool_schema import MAX_SCHEMA_DEPTH, stable_render_tools

TEMPLATE = (
    Path(__file__).resolve().parents[1] / "fixtures/chat_templates/qwen4.jinja"
).read_text()
FLAG = "SPLASH_STABLE_TOOLS"


def tool(name):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Read {name}",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Number of lines"},
                    "offset": {"type": "integer"},
                },
                "required": ["offset", "limit"],
                "additionalProperties": False,
            },
        },
    }


def reversed_keys(value):
    if isinstance(value, dict):
        return {k: reversed_keys(value[k]) for k in reversed(value)}
    return value


def request(tools, **options):
    return {
        "messages": [{"role": "user", "content": "Read the test profile."}],
        "tools": tools,
        "enable_thinking": False,
        **options,
    }


class StableToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        backend = Tokenizer(models.BPE(dict(zip(alphabet, range(256))), []))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.add_special_tokens(["<|im_start|>", "<|im_end|>"])
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        cls.tokenizer.chat_template = TEMPLATE
        cls.templates = ChatTemplates(cls.tokenizer)
        cls.on = cls.frontend("1")
        cls.off = cls.frontend("0")

    @classmethod
    def frontend(cls, flag, templates=None, fmt=QWEN):
        limits = SimpleNamespace(
            max_concurrent_requests=2, vision=False, max_context_tokens=131072
        )
        backend = SimpleNamespace(runtime=SimpleNamespace(capabilities=limits))
        with patch.dict(os.environ, {FLAG: flag}):
            return Frontend(
                cls.tokenizer,
                backend,
                "test",
                60,
                constraint_factory=None,
                chat_templates=templates or cls.templates,
                chat_format=fmt,
                thinking_codec=None,
                response_store=None,
            )

    def render(self, body, app=None):
        return (app or self.on).apply_template(body, deadline=time.monotonic() + 30)

    def prepare(self, body, namespaces=None):
        end = time.monotonic() + 30
        with self.on.preparation(end) as gap:
            return self.on._prepare_prompt(
                body, namespaces, deadline=end, without_slot=gap
            )

    def test_twenty_tools_reordered_with_every_mapping_reversed(self):
        tools = [tool(f"read_{i:02}") for i in range(20)]
        shuffled = [reversed_keys(t) for t in reversed(tools)]
        original = json.dumps(shuffled)
        for choice in (None, "auto", "required", "none"):
            a = request(tools, tool_choice=choice)
            b = request(shuffled, tool_choice=choice)
            expected = self.render(a, self.off)
            self.assertNotEqual(expected, self.render(b, self.off))
            self.assertEqual(expected, self.render(a))
            self.assertEqual(expected, self.render(b))
            size = self.on.count_tokens(b, deadline=time.monotonic() + 30)
            self.assertEqual(
                size, self.on.count_tokens(a, deadline=time.monotonic() + 30)
            )
            policy = self.prepare(b).tool_policy
            self.assertEqual(policy.required, choice == "required")
            self.assertEqual(
                list(policy.schemas),
                [] if choice == "none" else [t["function"]["name"] for t in shuffled],
            )
        self.assertEqual(json.dumps(shuffled), original)

    def test_generation_preserves_cache_isolation_and_original_parameters(self):
        def job(tools, salt):
            body = request(tools, cache_salt=salt, max_tokens=2)
            return self.on.prepare(body, deadline=time.monotonic() + 30)

        original = [tool("a"), tool("b")]
        shuffled = [reversed_keys(t) for t in reversed(original)]
        a, b = job(original, "x"), job(shuffled, "x")
        c = job(shuffled, "y")
        self.assertEqual(a.prompt_tokens, b.prompt_tokens)
        self.assertEqual(a.tools_signature, b.tools_signature)
        self.assertEqual(a.cache_salt, b.cache_salt)
        self.assertNotEqual(a.cache_salt, c.cache_salt)
        self.assertEqual(
            list(b.tool_policy.schemas["b"]["properties"]), ["offset", "limit"]
        )

    def test_no_permission_or_definition_is_carried_over(self):
        first = request([tool("b"), tool("a")], cache_salt="same")
        original = self.render(first)
        changed = copy.deepcopy(first)
        changed["tools"][1]["function"]["description"] = "Different description"
        self.assertNotEqual(original, self.render(changed))
        changed = copy.deepcopy(first)
        changed["tools"][0]["function"]["parameters"]["properties"]["limit"]["type"] = (
            "string"
        )
        self.assertNotEqual(original, self.render(changed))
        smaller = request([tool("b")], cache_salt="same")
        larger = request([tool("b"), tool("a"), tool("c")], cache_salt="other")
        for body in (smaller, larger):
            self.assertNotEqual(original, self.render(body))
        self.assertEqual(self.prepare(smaller).tool_policy.names, {"b"})
        self.assertNotIn('"name": "a"', self.render(smaller))
        self.assertEqual(original, self.render(first))

    def test_duplicate_invalid_and_named_choices_use_original_validation(self):
        with self.assertRaisesRegex(APIError, "duplicate tool name"):
            self.render(request([tool("b"), tool("a"), tool("a")]))
        with self.assertRaisesRegex(APIError, "invalid named tool_choice"):
            self.render(request([tool("a")], tool_choice=tool("b")))
        for name in ("a", "b"):
            body = request([tool("b"), tool("a")], tool_choice=tool(name))
            self.assertEqual(self.render(body), self.render(body, self.off))
            policy = self.prepare(body).tool_policy
            self.assertEqual(list(policy.schemas), [name])
            self.assertTrue(policy.required)
            self.assertFalse(policy.parallel)

    def test_unsupported_tools_and_custom_template_keep_client_order(self):
        b, a = tool("b"), tool("a")
        strict = copy.deepcopy(b)
        strict["function"]["strict"] = True
        extension = b | {"order": 1}
        with_metadata = {"type": "function", "function": b["function"] | {"x": 1}}
        for tools in ([strict, a], [extension, a], [with_metadata, a], [b, tool("B")]):
            self.assertEqual(
                self.render(request(tools)), self.render(request(tools), self.off)
            )
        body = request([b, a], splash_stable_tools=False)
        self.assertEqual(self.render(body), self.render(body, self.off))
        self.assertFalse(self.frontend("true").stable_tools)
        self.assertFalse(self.frontend("1", fmt=FLINT).stable_tools)
        override = ChatTemplates(self.tokenizer, override=TEMPLATE)
        self.assertFalse(self.frontend("1", templates=override).stable_tools)
        namespace = {"b": ("files", "b")}
        prompt = self.prepare(request([b, a]), namespace)
        self.assertEqual(prompt.tools, [b, a])
        self.assertEqual(prompt.tool_policy.namespaces, namespace)

    def test_declarations_and_call_history_stay_in_place(self):
        body = request([tool("b"), tool("a")])
        for index in (0, 1):
            changed = copy.deepcopy(body)
            changed["messages"].insert(index, {"role": "system", "tools": [tool("c")]})
            self.assertEqual(self.render(changed), self.render(changed, self.off))
        body["messages"].extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "x",
                            "function": {
                                "name": "b",
                                "arguments": '{"offset": 3, "limit": 1}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "x", "content": "result"},
            ]
        )
        history = self.render(body).rsplit("</tools>", 1)[1]
        self.assertEqual(history, self.render(body, self.off).rsplit("</tools>", 1)[1])
        self.assertLess(
            history.index("<parameter=offset>"), history.index("<parameter=limit>")
        )

    def test_schema_data_and_array_order_are_preserved(self):
        spec = tool("b")
        params = spec["function"]["parameters"]
        params["enum"] = [{"z": 1, "a": 2}, {"b": 3}]
        params["oneOf"] = [{"title": "last"}, {"title": "first"}]
        params["default"] = {"z": 1, "a": 2}
        stable = stable_render_tools([spec])[0]["function"]["parameters"]
        for key in ("enum", "default", "required", "oneOf"):
            self.assertEqual(json.dumps(params[key]), json.dumps(stable[key]))
        changed = copy.deepcopy(spec)
        changed["function"]["parameters"]["required"].reverse()
        self.assertNotEqual(
            self.render(request([spec])), self.render(request([changed]))
        )
        deep = tool("z")
        node = deep["function"]["parameters"]
        for _ in range(MAX_SCHEMA_DEPTH):
            node["items"] = {}
            node = node["items"]
        tools = [deep, spec]
        self.assertIs(stable_render_tools(tools), tools)

    def test_opt_out_survives_message_counting_and_dialect_translation(self):
        from dev.tests import server_fixtures as fixtures

        request = fixtures.anthropic_body(splash_stable_tools=False)
        resolver = fixtures.no_signed_thinking
        prompt = anthropic.to_chat_prompt(request, thinking_resolver=resolver)
        chat, _ = anthropic.to_chat_body(request, thinking_resolver=resolver)
        body = fixtures.responses_body(splash_stable_tools=False)
        converted, _ = responses.to_chat_body(body, body["input"])
        for view in (prompt, chat, converted):
            self.assertIs(view["splash_stable_tools"], False)

    def test_two_concurrent_requests_share_no_tools(self):
        bodies = [request([tool("z"), tool(ch)]) for ch in ("b", "a")]
        expected = [self.render(body) for body in bodies]
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(self.render, bodies * 4)), expected * 4)


if __name__ == "__main__":
    unittest.main()
