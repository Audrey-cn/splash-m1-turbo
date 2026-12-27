# Cache reuse for branching agents

Both options are disabled by default. Set each environment variable to exactly
`1` **before starting** the corresponding process. Remove it to roll back at
the next start. Neither option migrates the cache or requires clearing it.

* **Native engine** · `SPLASH_ADAPTIVE_BRANCH_CACHE=1` keeps a restored rolling
  checkpoint when the first junction is at most four KV pages from the prompt
  end and its predecessor saves at least a draft window over the shared head.
  Look for `Adaptive branch cache enabled.` at startup. A retained checkpoint
  remains a reclaim candidate. The shared budget allows one restored-state
  equivalent per lane. Pressure or a waiting allocation prevents retention in
  RAM. If the entire state and its KV dependencies already reside on disk,
  a disposable disk copy may survive without an extra write. No guarantee of
  a hit after reclamation.
* **Python server** · `SPLASH_STABLE_TOOLS=1` enables a deterministic render
  order for eligible Qwen functions on the built-in template. Check
  `stable_tools: true` on `GET /status`. Each request still supplies all
  current functions and permissions. Strict declarations, named choices,
  system-declared tools, namespaces, custom templates and ambiguous names
  keep their order. Schema keyword and property maps can change order.
  Arrays and literal data retain their order. Changing order can change model
  choices. Test your workload first. Pass `"splash_stable_tools": false` in
  Chat, Messages or Responses to preserve client order for a request.
  Use the same option for token counts.

Keep the same tool set and order for a session where possible. Update it
immediately when a capability changes. For performance comparisons hold the
tools, history, selected calls and results fixed and compare newly processed
tokens, branch latency and exact answers alongside cold-start time.

For agents that select a named function for explicit user commands, see
[client-side tool choice](agent-intent.md). Keep declarations in the same
order for both automatic and named choices.
