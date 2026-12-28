# Long-context agent measurements · 长上下文 Agent 实测

[English home](../README.md) · [中文首页](../README.zh-CN.md) · [Cache runs](agent-cache-runs.csv) · [Tool results](agent-tool-results.csv)

These are paired feature experiments on one M1 Max (24 GPU cores, 64 GB), using a local Qwen4-35B-A3B-Uncen-MLX model and draft, NVFP4 KV, a 131,072-token limit and two request lanes. The 20 GiB budget includes an 8 GiB streamed expert allowance. We varied the features under test within each experiment. A direct comparison of two released binaries is still pending.

本页汇总单机、同模型的功能开关对照。缓存计时与开发任务完成率来自两套实验，收益不能叠加。尚未用两个完整发行包对跑。原始项目输入、模型和本机草稿未随数据公开，表格可供复算统计值。

## Time to finish a branching task

Both arms selected the same named read-only tools from 20 declarations. Each run read repository documentation, queried four configuration fields, returned the actual tool results and recalled the main answer. Two sibling requests could overlap. We timed each HTTP batch from first send to last response, counting concurrent time once. The nine requests include the cold prompt and exclude process startup, planning and the extra test that deliberately reversed tool order.

The baseline disabled adaptive branch retention and tool stabilization. The candidate enabled both. Named calls keep their declared order. The result measures this combination on a stable list, with no separate estimate for sorting. The two arms used identical inputs and matched outputs after normalizing tool call IDs.

| First prompt | Mean elapsed, off → on | Third branch, off → on | Tokens reused on that branch | First cold request, off → on |
| ---: | ---: | ---: | ---: | ---: |
| 65,543 | 457.90 → 257.87 s | 223.29 → 16.64 s | 1,216 → 61,440 | 212.14 → 218.95 s |
| 130,758 | 839.65 → 467.54 s | 428.16 → 12.60 s | 1,216 → 126,976 | 391.05 → 438.10 s |

The four pairs in [the run table](agent-cache-runs.csv) processed 797,154 → 425,186 input tokens. Sum the nine-request times for each arm before taking the ratio. The reduction was 1 − 1,450.840 / 2,595.105 = **44.09%**. Dividing the near-128K third-branch means gives **33.97×**. Three of four first requests got slower. With two repetitions per length, we make no claims about tail latency, general chat speed or sustained decode throughput.

两组都指定相同的只读工具，前九次请求包含冷读、分支、真实工具结果回填和主任务回忆。并发批次只计一次。计时不含进程启动、预算规划和故意倒排工具的附加测试。近 128K 第三个分支复用的输入从 1,216 增到 126,976 个 token。四对中有三对首次冷读变慢。分支倍率只适用于这一步。

## Can the agent finish the task?

A second experiment kept the tool inventory and rendered first prompt fixed. We compared the initial explicit-command policy with the [expanded read rules](agent-intent.md) for calls, definitions and unstaged diffs. The caller supplies current grants, validates arguments and executes authorized operations in an isolated project copy. A task passes only when the required action, arguments, execution and final answer match, including abstention where required.

| Context | Initial policy | Expanded policy |
| --- | ---: | ---: |
| 64K | 45/84 | 66/84 |
| Near 128K | 79/168 | 131/168 |
| Combined | 124/252 | 197/252 |

Fourteen questions per project across three codebases were repeated across cache configurations, including experimental variants. Of 252 paired attempts, 75 improved and two regressed. The held-out wording subset stayed at **6/36**. The gain of 29.0 percentage points is specific to covered commands. The [question breakdown](agent-tool-results.csv) separates original, rewritten and held-out (blind) requests.

三个真实代码项目各 14 题，按不同缓存配置重复，包含实验配置。两组首问输入逐 token 一致。工具、参数、授权执行、最终答案均须正确，需要放弃时也必须放弃。扩展策略多完成 75 次，另有两次回退，净增 73 次。未参与规则设计的改写题仍为 6/36，不能外推到任意指令。

## Trying the controls

Use a separate source build and a private cache. Start with one change at a time. Keep model, draft, permissions, tool results and prompt lengths fixed. Compare cold requests, branch reuse, actual input processing and correctness separately.

* [Branch retention and stable tool lists](agent-cache.md) explains the two opt-in switches and when order is preserved.
* [Output budgeting](agent-budget.md) reserves room for the full tool path. Recount each request with its actual history.
* [Tool selection](agent-intent.md) documents client integration and the permission boundary.
* [Compact warmup](compact-warmup.md) reduced mean process readiness from 9.20 to 7.19 seconds in six separate long-prompt pairs. First output on near-128K prompts took 2.34% longer on average.

建议在独立源码构建和私有缓存中逐项验证。紧凑预热另测六对进程，平均就绪时间从 9.20 秒降到 7.19 秒，近 128K 从启动到首个输出平均慢了 2.34%。请分别记录启动耗时、冷读、分支复用和正确性。
