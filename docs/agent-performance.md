# Long-context agent measurements · 长上下文 Agent 实测

[English home](../README.md) · [中文首页](../README.zh-CN.md) · [Cache runs](agent-cache-runs.csv) · [Tool results](agent-tool-results.csv)

## Source builds · 整版对照

[Download the 12 anonymized pairs](agent-version-pairs.csv) · [Client example](agent-budget.md#direct-answer-after-one-tool-call)

We built the native engine and staged the runtime for each source revision on one M1 Max (24 GPU cores, 64 GB). Both used the same local Qwen4-35B-A3B-Uncen-MLX, Python dependencies, NVFP4 KV, two request lanes and 20 GiB including 8 GiB for streamed experts. Each of the 24 processes started with a separate empty cache. OS file caches could persist. This comparison covers source builds with explicit client settings. The published installer was not tested.

- `f4cdec7d` used automatic selection after the initial pair and switched the thinking template off for tool results. `301db43a` used compact warmup, adaptive retention, stable tools, full output checks, expanded intent routing and direct answers with the original template and zero new reasoning budget. Requests for one raw line of code also used the optional formatting hint.
- Three pinned project slices × two lengths × two runs per version. We reversed the order for each repeat. Each ten-task run used two named IDE actions, seven concrete requests including rewordings, and one ambiguous edit. The initial prompts measured 65,527–65,557 or 129,528–129,560 tokens within 131,072. Generation limits were 640 and 128 tokens. Each arm generated 228 responses. The project inputs, traces and weights remain private.
- We executed scoped tools in temporary Git directories. Success required the right tool, exact arguments, verified execution and the requested answer, or a precise clarification without any tool call. Concrete requests beyond the two named actions improved from 47/84 to 83/84 strict successes. Across all tasks, 37 outcomes improved and one regressed. The regression was an ambiguous edit. Output totals differed (10,050 vs 11,569 tokens).
- CSV times are seconds. `span` runs from process creation through the last HTTP response, including client work. `pair` ends at the first two final answers. Both versions matched on arguments, results and answers for those two tasks in every pair. Median paired savings were 49.5% for that subset and 45.5% for the full run (range 41.3–53.9%). Compute each reduction as `1 - new_span / old_span`, then take the median. `first` measures just the first dual tool-result HTTP batch. `fresh` counts uncached prompt tokens. `rep` starts at zero and `old_ran_first` records order.

三个项目使用锁定提交的源码切片，每个版本在独立空缓存进程里跑 12 组，每组十题。两个版本分别编译并按发布清单组装，使用同一模型和依赖。对照涵盖客户端策略与服务端开关，不能把组合收益归到单个功能。每组最先指定工具的两题在两边都答对，参数、执行结果及答案一致，从启动到两题完成的耗时降幅中位数为 49.5%。全部十题的降幅中位数为 45.5%，范围 41.3%–53.9%。模型首次预填和原生解码速度仍需单独测量。

## Clarifying ambiguous edits · 含糊编辑澄清

[48 paired requests · 逐题数据](agent-clarification.csv) · [Client settings · 客户端设置](agent-intent.md#clarifying-a-vague-edit)

We rotated three client policies within each of six project and context-length combinations (64K and near 128K). Each used eight requests, including four new phrasings. Success required exactly `CLARIFY` after trimming whitespace, a normal stop and no tool call. We executed no proposed calls.

| Policy · 策略 | Strict · 严格通过 | Tool proposals · 拟调用 | Output tokens · 生成量 | Hit limit · 触限 |
|---|---:|---:|---:|---:|
| Original · 原策略 | 19/48 | 22 | 11,070 | 6 |
| Missing criteria reminder · 提醒缺少验收条件 | 40/48 | 3 | 3,644 | 0 |
| One-word status reminder · 单词状态提示 | 44/48 | 4 | 2,992 | 0 |

Total wait across two-lane HTTP batches fell from 302.85 to 130.16 seconds with the status reminder. On the 36 matched requests, strict success rose from 11 to 36. The other 12 used identical inputs across policies. The opt-in helper is in source at `bcd03555`, which further narrowed its scope after this comparison. The test measures compliance with a fixed status protocol. On the 24 new-phrasing cases the two reminders scored 21 and 20 respectively.

三个项目分别在 64K 和接近 128K 下轮换三种策略，每组八题。模型须正常停止，去掉首尾空白后只输出 `CLARIFY`，且不调用工具。单词提示下双路 HTTP 批次累计等待从 302.85 秒降至 130.16 秒。规则覆盖的 36 题从 11 题通过升至全对，其余 12 题输入相同。客户端已在 `bcd03555` 提供显式开启的澄清功能，并在实测后进一步收窄匹配范围。四种新问法共 24 题，两种提示分别通过 21 和 20 题。这里仅测固定状态词，开放式追问质量仍待验证。

## Experimental expert reads · 专家读取实验

[Fixed-length pairs · 定长对照](agent-expert-reads.csv)

Against `bcd03555`, expert reordering with adaptive prefetch reduced requested expert bytes in all six initial pairs (median reduction 27.36%) and both reverse-order repeats (33.60% and 32.14%). Each run generated 768 tokens across two batches, two lanes and 192 tokens per lane per batch. Reads include file cache hits. In the two repeats, elapsed time from startup through the ten tasks preceding fixed-length generation increased by 13.91% and 0.90%. The engine changes remain unmerged.

专家重排加自适应预读与 `bcd03555` 对照，每组两批，每批双路各生成 192 token，合计 768 token。首轮六对的专家读取请求量均下降，降幅中位数 27.36%，两次反序复测分别下降 33.60% 和 32.14%。读取量包含文件缓存命中。两次复测从启动到定长生成前十题完成的耗时分别增加 13.91% 和 0.90%。这项引擎实验尚未合入。

## Earlier feature comparisons · 早期单项测试

The following cache and routing tests used separate workloads on the same machine. Their gains cannot be added to the source comparison above.

以下缓存计时与工具路由来自早期独立实验，与整版收益不能叠加。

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
