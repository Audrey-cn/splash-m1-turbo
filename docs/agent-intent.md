# Selecting a tool for an explicit command

An agent using Chat Completions can opt in to
[`decide`](../server/agent_intent.py) on the first turn of a task. It
recognizes a narrow set of complete English and Chinese commands and returns
a value for `tool_choice`. It uses only the Python standard library. The
server does not run it on incoming messages.

## Using current permissions

Pass the raw user command separately from any history, retrieved code,
tool results or system instructions. Use the client's own trusted functions
and grants for this request. The example assumes the application has
authorized reading `src/tag.py` and exposes a call-site lookup tool.

```python
from server.agent_intent import Permissions, decide

tools = [
    {
        "type": "function",
        "function": {
            "name": "find_calls",
            "description": "Locate calls to a bare Python symbol in one file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "symbol": {"type": "string"},
                },
                "required": ["path", "symbol"],
                "additionalProperties": False,
            },
        },
    }
]
grants = Permissions(frozenset({"src/tag.py"}), frozenset())
question = "In src/tag.py, find all calls to parse."
request = {
    "messages": [{"role": "user", "content": question}],
    "tools": tools,
    "tool_choice": "auto",
}
if request["tool_choice"] == "auto":
    request["tool_choice"] = decide(question, grants, tools=request["tools"])
assert request["tool_choice"] == {"type": "function", "function": {"name": "find_calls"}}
```

Keep the same declarations and their order for both automatic and named
choices. A named choice preserves the client's order, even if the server
normally sorts tools. Supply a consistent order before issuing either
request and [recount the final body](agent-budget.md). Rebuild the grants
and tool list when permissions change. Leave any explicit choice and the
continuation after a tool result under client control.

## Supported commands

- `find_calls` takes `path` and `symbol`. For instance, “在 src/tag.py 中查找
  parse 的全部调用位置，仅输出行号。” requires the exact relative path in
  `Permissions.paths`.
- `replace_once` takes `path`, `old` and `new`. The function must implement
  the authorized single replacement and its approved test check. For the
  command “In src/tag.py, replace `a >= n` with `a > n` once, then run tests.”
  the path must be allowed and the exact tuple
  `("src/tag.py", "a >= n", "a > n")` must already be in
  `Permissions.approved_replacements`. Never construct grants from a prompt
  or a generated call.

Both sets are frozen snapshots. Only single-line commands of up to 1,024
characters can select a named function. The function must occur exactly once
without a name collision ignoring case. Use the closed object schema shown
above with precisely the required string fields for that function.

A recognized request with missing permissions, tools or a mismatched
declaration yields `"none"`, as do some incomplete edit requests. Ask the
user for clarification where necessary. Other phrasings retain `"auto"`.
This fallback can still generate a call. Even a named choice constrains only
the function name. Validate the generated arguments, requested operation,
path within the checkout and current authorization independently before
each execution.

## Additional read commands

For tools confined to the current authorized checkout, opt in on an automatic
first turn with the keyword-only flag `expanded_reads=True`. Omit it to keep
the original matching rules. This option does not expand edit permissions.

```python
choice = decide(
    "Which lines in src/tag.py directly invoke parse?",
    grants,
    tools,
    expanded_reads=True,
)
assert choice == {"type": "function", "function": {"name": "find_calls"}}
```

| Function | Required string fields | Example |
| --- | --- | --- |
| `find_calls` | `path`, `symbol` | 请在 src/tag.py 中，哪些行调用了 parse？ |
| `find_definition` | `symbol` | Where is parse defined? |
| `show_diff` | `path` | Show the unstaged diff for src/tag.py. |

The additional patterns accept single printable English or Chinese commands
of at most 384 characters. A named file must be an allowed relative Python
path. A definition lookup has no path argument. Only offer it if the executor
restricts its search **and results** to the current nonempty read scope.
Use the same closed schemas as above. For recognized reads, unavailable or
conflicting declarations or a missing grant produce `"none"`. Unmatched
wording, including compound actions, keeps the original policy. Check the
model's arguments independently, including whether they match the request.

## Clarifying a vague edit

Call `clarification_request` only when the system message already specifies
how to handle ambiguous edits. Use `status_only=True` only if the contract
requires one uppercase status word. For a conversational policy, omit it.
An ordinary automatic first turn can use the following sequence.

```python
from server.agent_budget import ensure_fit
from server.agent_intent import clarification_request, decide

# The system policy already specifies an uppercase clarification status.
# The user message is the raw command, optionally after context and a newline.
candidate = clarification_request(body, command, grants, status_only=True)
if candidate is None:
    candidate = dict(body, tool_choice=decide(command, grants, body["tools"]))
ensure_fit(candidate, limit, count_tokens)
```

The helper handles a limited set of English and Chinese requests for one
in-scope Python file with no approved replacement. An additional filename
with an extension, digits outside the path or common replacement phrases
leave routing to the caller. This heuristic can miss other specific edits.
It expects a system and a user message and an explicit thinking-enabled
template. On a match it appends
a reminder, keeps the template, disables tools and sets the new reasoning
budget to zero. It leaves the original request unchanged. Validate the reply
against your own protocol before asking the user for details. A miss leaves
the routing decision to the client. Neither path authorizes a file operation.
