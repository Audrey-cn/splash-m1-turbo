"""Output capacity is checked on the prepared job, before engine submission."""

import unittest
from unittest.mock import patch

from dev.tests import server_fixtures as fixtures
from dev.tests.server_fixtures import FOREVER
from server.dialects import anthropic, responses
from server.errors import APIError, ContextLengthError


class FullOutputTests(unittest.TestCase):
    def setUp(self):
        self.app = fixtures.make_frontend(
            fixtures.FakeTokenizer(), None, "test-model", 128, 30, 2, vision=False
        )

    def chat(self, **fields):
        return self.app.prepare(fixtures.chat_body(**fields), deadline=FOREVER)

    def text(self, **fields):
        return self.app.prepare_completion(
            {"model": "test-model", "prompt": "hello", **fields}, deadline=FOREVER
        )

    def messages(self, **fields):
        chat, _ = anthropic.to_chat_body(
            fixtures.anthropic_body(**fields),
            thinking_resolver=fixtures.no_signed_thinking,
        )
        return self.app.prepare(chat, deadline=FOREVER, output_field="max_tokens")

    def responses(self, **fields):
        job, _ = responses.prepare(
            self.app,
            fixtures.responses_body(**fields),
            deadline=FOREVER,
            reserve_input=lambda n: None,
        )
        return job

    def routes(self):
        return [
            (self.chat, "max_tokens"),
            (self.chat, "max_completion_tokens"),
            (self.text, "max_tokens"),
            (self.messages, "max_tokens"),
            (self.responses, "max_output_tokens"),
        ]

    def test_full_budget_or_context_error_across_apis(self):
        for prepare, field in self.routes():
            with self.subTest(api=prepare.__name__, field=field):
                job = prepare(**{field: 126}, splash_require_full_output=True)
                self.assertEqual(job.max_new_tokens, 126)
                with self.assertRaises(ContextLengthError) as rejected:
                    prepare(**{field: 127}, splash_require_full_output=True)
                error = rejected.exception
                self.assertEqual(error.code, "context_length_exceeded")
                self.assertEqual(
                    (error.input_tokens, error.maximum_input_tokens), (2, 1)
                )
                self.assertIn("2 tokens > 1", error.anthropic_message())
                with self.assertRaises(ContextLengthError) as rejected:
                    prepare(**{field: 5000}, splash_require_full_output=True)
                self.assertEqual(rejected.exception.maximum_input_tokens, 0)

    def test_profile_reserves_explicit_output_with_request_override(self):
        with patch.dict("os.environ", SPLASH_REQUIRE_FULL_OUTPUT="1"):
            self.setUp()
        with self.assertRaises(ContextLengthError):
            self.chat(max_tokens=127)
        self.assertEqual(
            self.chat(max_tokens=127, splash_require_full_output=False).max_new_tokens,
            126,
        )
        self.assertEqual(self.chat().max_new_tokens, 126)

    def test_unchanged_defaults_and_no_leak_between_requests(self):
        for prepare, field in self.routes():
            with self.subTest(api=prepare.__name__, field=field):
                for fields in ({}, {"splash_require_full_output": False}):
                    job = prepare(**{field: 127}, **fields)
                    self.assertEqual(job.max_new_tokens, 126)
                bad = {field: 0, "splash_require_full_output": True}
                with self.assertRaisesRegex(APIError, field + " must be"):
                    prepare(**bad)
        self.assertEqual(self.text().max_new_tokens, 16)
        self.assertEqual(self.chat().max_new_tokens, 126)
        self.assertEqual(self.responses().max_new_tokens, 126)
        self.assertEqual(self.messages().max_new_tokens, 16)

    def test_strict_needs_a_real_boolean_and_explicit_limit(self):
        for prepare, field in self.routes():
            with self.subTest(api=prepare.__name__, field=field):
                for bad in ("false", 1, [], {}):
                    with self.assertRaisesRegex(APIError, "must be a boolean"):
                        prepare(**{field: 16}, splash_require_full_output=bad)
                with self.assertRaisesRegex(APIError, field + " must be"):
                    prepare(**{field: None}, splash_require_full_output=True)
        # Wrong endpoint aliases must not silently select a default budget.
        with self.assertRaisesRegex(APIError, "max_output_tokens"):
            self.responses(max_tokens=32, splash_require_full_output=True)
        with self.assertRaisesRegex(APIError, "max_tokens"):
            self.text(max_completion_tokens=32, splash_require_full_output=True)

    def test_responses_includes_stored_history_and_expanded_images(self):
        self.app = fixtures.make_frontend(
            fixtures.ImagePadTokenizer(), None, "test-model", 128, 30, 2, vision=True
        )
        history = fixtures.responses_body()["input"]
        history[0]["content"].append(
            {"type": "input_image", "image_url": fixtures.png_data_url()}
        )
        self.app.response_store.put({"id": "prior"}, history)
        fields = {"splash_require_full_output": True, "max_output_tokens": 63}
        self.responses(**fields)
        with self.assertRaises(ContextLengthError) as rejected:
            self.responses(**fields, previous_response_id="prior")
        self.assertEqual(rejected.exception.input_tokens, 66)
        self.assertEqual(rejected.exception.maximum_input_tokens, 65)
        job = self.responses(
            previous_response_id="prior",
            splash_require_full_output=True,
            max_output_tokens=62,
        )
        self.assertEqual(job.max_new_tokens, 62)

    def test_chat_alias_precedence_and_count_only(self):
        job = self.chat(
            max_tokens=999, max_completion_tokens=9, splash_require_full_output=True
        )
        self.assertEqual(job.max_new_tokens, 9)
        body = fixtures.chat_body(
            max_tokens=9, max_completion_tokens=999, splash_require_full_output=True
        )
        self.assertEqual(self.app.count_tokens(body, deadline=FOREVER), 2)
        with self.assertRaises(ContextLengthError):
            self.app.prepare(body, deadline=FOREVER)
