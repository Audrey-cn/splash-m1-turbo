# Planning output space for a tool loop

A tool result, its answer and a follow-up question all share one context
window. Use the served model's `context_length` from `GET /v1/models` and
budget for the largest path through the loop before inserting optional
project excerpts. The [client helper](../server/agent_budget.py) can run
from the source tree with the Python standard library. It neither sends
requests nor edits conversations.

## Count alternative paths

For each possible sequence of calls, assemble a list of Chat requests.
Keep fixed history, permissions, tools, template options and their ordering.
Leave out the optional document. Include representative assistant calls and
all tool results in the later requests. Measure the largest plausible results
and alternative tools, including mistaken selections. Parallel siblings have
separate paths unless a subsequent request puts their results together.
Include that joint history as one path when applicable.

The example assumes the client already has a `post(path, body)` function
that sends authenticated JSON to the selected Splash instance and returns
the parsed response. Use an independent salt for hypothetical histories.
Keep the agent's real salt for live requests.

```python
from uuid import uuid4

from server.agent_budget import Turn, ensure_fit, plan_context


def count(body):
    return post("/v1/chat/completions/count_tokens", body)["input_tokens"]


def size_document(paths, target, limit):
    salt = uuid4().hex

    def probe(body):
        return count({**body, "cache_salt": salt})

    measured = [[Turn.from_chat(body, probe) for body in path] for path in paths]
    return plan_context(target, limit, measured, margin=32, page_size=32)


def send_turn(body, limit):
    request = {**body, "splash_require_full_output": True}
    ensure_fit(request, limit, count)
    return post("/v1/chat/completions", request)
```

Each request needs its own positive `max_completion_tokens` or `max_tokens`.
Count probes use the Chat template without inference. The planner adds the
full allowances up to and including the measured step on each path. This
conservatively counts earlier assistant placeholders as well. The example
leaves 32 further tokens for a hint that the count probes omitted. Set
`margin` according to the actual additions in your client.

## Size only the optional document

`target` is the desired token count of the first path's first rendered
request including the document. `plan.context` caps this initial request.
`plan.extra_tokens` estimates how many tokens of optional document can be
added. Prompt boundaries change tokenization, so remeasure the rendered
request as you fit the excerpts. When shrinking the document, the planner
keeps the initial target's offset within a cache page where possible.
Use `page_size=1` to disable alignment. The planner raises `ValueError` if
the fixed input and reserved output cannot fit.

For example, these count probes give a three-step path and a sibling with
a different initial prompt.

```python
from server.agent_budget import Turn, plan_context

paths = [
    [Turn(1000, 64), Turn(1066, 64), Turn(1085, 64)],
    [Turn(1002, 64), Turn(1066, 64)],
]
plan = plan_context(130950, 131072, paths, margin=32)
assert plan.context == 130758
assert plan.extra_tokens == 129758
assert plan.reserve == 314
```

The extra 85 input tokens, three 64-token outputs, 32-token margin and
five tokens of alignment require 314 positions. A smaller initial target
can leave more free space than `plan.reserve`.

## Verify each live turn

Use `send_turn` on each actual request, including continuations after tool
results. A result can exceed its estimate or re-encode differently. On
`ValueError`, stop or revise the optional input before dispatch. Keep real
history, tool responses and output limits intact. The server also applies
the [full-output check](api.md#output-limits-and-streaming) after rendering.
A server without that feature may ignore the extra field. The explicit
client check still catches excess context on the measured request.
Neither check guarantees a particular response length or engine capacity.

## Direct answer after one tool call

When the result already contains the final value, a Chat client can opt in
to keeping the original thinking template and limiting **new** reasoning to
zero tokens. Changing the template itself can invalidate the shared prefix.
Use this only after the caller has checked permissions, validated the call
and verified the result. Leave requests that need more reasoning alone.

```python
from server.agent_budget import final_value_request

# first used chat_template_kwargs={"enable_thinking": True}.
# followup includes that history plus one assistant call and its tool result.
# The caller has chosen tool_choice="none" and enable_thinking=False.
direct = final_value_request(first, followup, limit, count)
answer = post("/v1/chat/completions", {**direct, "splash_require_full_output": True})
```

The helper accepts only the explicit template switch shown above. It
checks the declaration, call ID and history, preserves the output limit
and calls `count` on the transformed request. A mismatched request or
insufficient remaining space raises `ValueError`. The new dictionary shares
the nested messages and tools with the caller. Keep them unchanged between
counting and sending. The helper never executes tools or grants permission.

For an explicit request for one unformatted line (for example, the
added line of a patch), the client may pass `plain_line=True`. This appends
a user-role formatting reminder **after** the tool result and counts the
complete request again. The existing history and tool output are unchanged.
Reserve space for this reminder when planning the path. It is a hint,
so validate the actual answer. Keep the default for multiline, structured
or Markdown responses.
