import copy
import unittest

from server.agent_budget import Turn, ensure_fit, final_value_request, plan_context


class AgentBudgetTests(unittest.TestCase):
    def test_three_turn_chain_keeps_requested_page_offset(self):
        # Two alternatives to one call, one ending in a recall. The last
        # request's wrapper adds 85 tokens over the initial fixed prompt.
        call = Turn(1000, 64)
        paths = [
            [call, Turn(1066, 64), Turn(1085, 64)],
            [Turn(1002, 64), Turn(1066, 64)],
        ]
        short = plan_context(65543, 131072, paths, margin=32)
        self.assertEqual(short.context, 65543)
        self.assertEqual(short.reserve, 309)
        self.assertEqual(short.alignment_margin, 0)
        long = plan_context(130950, 131072, paths, margin=32)
        self.assertEqual(long.context, 130758)
        self.assertEqual(long.reserve, 314)
        self.assertEqual(long.alignment_margin, 5)
        self.assertEqual(long.context % 32, 130950 % 32)

    def test_every_prefix_counts_and_siblings_do_not_sum(self):
        # A long tool result can dominate a later, smaller skeleton.
        paths = [
            [Turn(100, 10), Turn(400, 20), Turn(210, 25)],
            [Turn(135, 100), Turn(170, 25)],
        ]
        budget = plan_context(900, 1000, paths, page_size=1)
        self.assertEqual(budget.reserve, 400 - 100 + 10 + 20)
        self.assertEqual(budget.context, 670)
        self.assertEqual(budget.extra_tokens, 570)

    def test_fixed_input_wins_over_alignment_but_never_output(self):
        paths = [[Turn(100, 20)]]
        plan = plan_context(115, 122, paths)
        self.assertEqual(plan.context, 100)
        self.assertEqual(plan.extra_tokens, 0)
        self.assertEqual(plan.alignment_margin, 2)
        for requested, limit in ((99, 200), (120, 119)):
            with self.assertRaisesRegex(ValueError, "cannot fit"):
                plan_context(requested, limit, paths)

    def test_recount_real_history_before_dispatch_without_rewriting_it(self):
        body = {
            "messages": [
                {"role": "user", "content": "read a file"},
                {"role": "tool", "tool_call_id": "call_1", "content": "keep"},
            ],
            "max_tokens": 500,
            "max_completion_tokens": 64,
        }
        saved = copy.deepcopy(body)
        self.assertEqual(ensure_fit(body, 131072, lambda b: 131008), 131008)
        with self.assertRaisesRegex(ValueError, "full output budget"):
            ensure_fit(body, 131072, lambda b: 131009)
        self.assertEqual(body, saved)
        # At the HTTP boundary, a top-level null counts as omitted.
        body["max_completion_tokens"] = None
        self.assertEqual(Turn.from_chat(body, lambda b: 20), Turn(20, 500))

    def test_invalid_counts_and_empty_paths_are_refused(self):
        for paths in ([], [[]], [[Turn(8, 2)], []], [[(1, 10)]]):
            with self.assertRaises(ValueError):
                plan_context(1100, 1200, paths)
        for n in (0, -1, False, 1.5, None, "2"):
            with self.subTest(value=n):
                with self.assertRaises(ValueError):
                    Turn(n, 16)
                with self.assertRaises(ValueError):
                    Turn(16, n)
                with self.assertRaises(ValueError):
                    ensure_fit({"max_tokens": n}, 100, lambda b: 3)
                with self.assertRaises(ValueError):
                    ensure_fit({"max_tokens": 5}, 100, lambda b: n)
                with self.assertRaises(ValueError):
                    plan_context(50, 100, [[Turn(1, 2)]], page_size=n)
                if type(n) is not int or n != 0:
                    with self.assertRaises(ValueError):
                        plan_context(50, 100, [[Turn(1, 2)]], margin=n)


class FinalValueTests(unittest.TestCase):
    def setUp(self):
        self.first = {
            "model": "test",
            "cache_salt": "a",
            "messages": [{"role": "user", "content": "Read the size."}],
            "tools": [{"type": "function", "function": {"name": "size"}}],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "chat_template_kwargs": {"enable_thinking": True},
            "max_tokens": 500,
        }
        call = {
            "type": "function",
            "id": "t",
            "function": {"name": "size", "arguments": "{}"},
        }
        self.answer = {
            **copy.deepcopy(self.first),
            "tool_choice": "none",
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        self.answer["messages"].extend(
            [
                {
                    "role": "assistant",
                    "reasoning_content": "Lookup",
                    "tool_calls": [call],
                },
                {"role": "tool", "tool_call_id": "t", "content": "8G"},
            ]
        )

    def test_recounts_the_final_template_before_sending(self):
        first, answer = copy.deepcopy((self.first, self.answer))
        expected = dict(
            self.answer,
            chat_template_kwargs={"enable_thinking": True},
            thinking_token_budget=0,
        )
        calls = []

        def measure(request):
            calls.append(request)
            return 68

        actual = final_value_request(self.first, self.answer, 100, measure)
        self.assertEqual(calls, [expected])
        self.assertEqual(actual, expected)
        self.assertEqual((self.first, self.answer), (first, answer))
        with self.assertRaises(ValueError):
            final_value_request(self.first, self.answer, 99, measure)

    def test_plain_line_adds_a_counted_instruction_after_the_exact_result(self):
        original = copy.deepcopy(self.answer)
        calls = []

        def measure(request):
            calls.append(copy.deepcopy(request))
            return 68

        result = final_value_request(
            self.first, self.answer, 100, measure, plain_line=True
        )
        self.assertEqual(calls, [result])
        self.assertEqual(self.answer, original)
        self.assertEqual(result["messages"][:-1], original["messages"])
        self.assertEqual(result["messages"][-1]["role"], "user")
        self.assertIn("one plain text line", result["messages"][-1]["content"])
        self.assertEqual(result["thinking_token_budget"], 0)
        with self.assertRaises(ValueError):
            final_value_request(self.first, self.answer, 99, measure, plain_line=True)

    def test_plain_line_requires_explicit_boolean(self):
        for value in (None, 0, 1, "false"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                final_value_request(
                    self.first, self.answer, 100, self.fail, plain_line=value
                )

    def test_rejects_changed_context_before_counting(self):
        for change in (
            {"model": "other"},
            {"tools": []},
            {"cache_salt": "b"},
            {"tool_choice": "auto"},
            {"parallel_tool_calls": True},
            {"messages": None},
            {"messages": self.answer["messages"][:-1]},
            {"thinking_token_budget": 10},
            {"thinking_token_budget": False},
            {"enable_thinking": False},
            {"reasoning_effort": "none"},
            {"chat_template_kwargs": {"enable_thinking": 0}},
            {"chat_template_kwargs": {"enable_thinking": False, "custom": 1}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                final_value_request(
                    self.first, dict(self.answer, **change), 100, self.fail
                )
        with self.assertRaises(ValueError):
            final_value_request(
                dict(self.first, chat_template_kwargs={}), self.answer, 100, self.fail
            )

    def test_rejects_mismatched_tool_results(self):
        for change in ("history", "role", "id", "extra", "missing", "unknown", "empty"):
            body = copy.deepcopy(self.answer)
            msg = body["messages"]
            calls = msg[-2]["tool_calls"]
            if change == "history":
                msg[0]["content"] = "A different question"
            elif change == "role":
                msg[-1]["role"] = "user"
            elif change == "id":
                msg[-1]["tool_call_id"] = "another"
            elif change == "extra":
                calls.append(calls[0])
            elif change == "missing":
                msg[-2]["tool_calls"] = []
            elif change == "unknown":
                calls[0]["function"]["name"] = "different"
            elif change == "empty":
                msg[-1]["tool_call_id"] = calls[0]["id"] = ""
            with self.subTest(change=change), self.assertRaises(ValueError):
                final_value_request(self.first, body, 100, self.fail)
