# SchedUM：赛题真实压力实验

## 目的与机制

验证 SchedUM 在 `benchmarks/realtime_inference_latency.py` 的赛题模型上，能否在不修改模型代码、也不额外注入 managed-memory 压力的前提下改善前台推理的延迟。

本版本让 SchedUM 透明管理 PyTorch 默认的大块 CUDA device allocation：低优先级训练进程仍调用普通 PyTorch/CUDA 分配，CUDA shim 将大于等于 256 MiB 的分配转换为可迁移区域，并登记给 SchedUM。前台推理仍使用普通 device allocation，以避免前台自身发生迁移。启用 SchedUM 后，内存水位超过阈值时，会从低优先级训练任务回收这些区域的 GPU 驻留；前台任务继续使用 GPU 显存。

## 压力场景与参数

全部压力来自原赛题中的真实 PyTorch 训练与推理工作负载：一个前台 ResNet50 推理进程，与三个后台 MobileNetV2 持续训练进程并发运行。运行时显存自然达到约 40 GiB / 40 GiB。

| 参数 | 设置 |
| --- | --- |
| 前台模型/任务 | ResNet50 inference |
| 后台模型/任务 | MobileNetV2 continuous training |
| 后台并发数 | 3 |
| 前台 batch size | 512 |
| 后台训练 batch size | 160 |
| 前台测量请求数 | 60 |
| 前台 warmup | 3 batches |
| 后台启动后前台延迟 | 15 s |
| XQueue level | 1 |
| XQueue threshold | 16 |
| XQueue batch commands | 8 |
| 可迁移分配门槛 | 256 MiB（仅低优先级后台进程） |

对照组和 SchedUM 组都使用相同的透明可迁移分配转换；唯一差别是 SchedUM 组设置 `XSCHED_CUDA_MEM_OVERSUB=1`，允许其执行内存压力回收。

## 结果

| 指标 | 仅透明可迁移分配（不启用 SchedUM） | 启用 SchedUM | 变化 |
| --- | ---: | ---: | ---: |
| 平均延迟 | 346.201 ms | 378.296 ms | +9.27% |
| p50 | 202.461 ms | 429.371 ms | +112.08% |
| p95 | 800.216 ms | 676.467 ms | -15.46% |
| p99 | 950.977 ms | 682.282 ms | -28.25% |
| 最大值 | 965.102 ms | 684.510 ms | -29.07% |

SchedUM 实际触发了 6 次自然内存压力回收，每次回收约 1.3--4.8 GiB 的低优先级训练区域。

结论：SchedUM 明显降低了尾延迟（p99 降低 28.25%，最大延迟降低 29.07%），证明其能够在赛题原始 PyTorch 分配路径上发挥显存管理作用。当前策略仍使 p50 和平均延迟上升，主要是后台任务恢复后的按需缺页带来的调度竞争；后续优化应聚焦低优先级恢复时的预取/驻留策略。

## 原始结果

- 非 SchedUM 对照：`benchmark_results/schedum_default_alloc_ab_20260727_v5/xsched_managed/comparison.json`
- SchedUM 结果：`benchmark_results/schedum_default_alloc_ab_20260727_v5/xsched_schedum/comparison.json`
- SchedUM 回收日志示例：`benchmark_results/schedum_default_alloc_ab_20260727_v5/xsched_schedum/xsched_schedum/xsched_schedum_background_0.log`

核心实现位于 `platforms/cuda/shim/src/shim.cpp` 和 `preempt/src/memory/admission.cpp`。

## 两路前台并发压力实验

脚本新增 `--foreground-workers`，可同时启动多个同优先级的 ResNet50 前台进程，并汇总所有前台进程的每 batch 延迟。为了让两条前台都能在三路后台训练下完成，选择了以下自然压力参数：

| 参数 | 设置 |
| --- | --- |
| 前台并发数 | 2 |
| 前台 batch size | 448 |
| 后台并发数 | 3 |
| 后台训练 batch size | 160 |
| 每条前台测量请求数 | 60 |
| 总前台样本数 | 120 |
| warmup | 每条前台 3 batches |
| 后台启动后前台延迟 | 15 s |
| XQueue level / threshold / batch commands | 1 / 16 / 8 |
| 可迁移分配门槛 | 256 MiB（仅低优先级后台） |

显存同样自然达到约 40 GiB / 40 GiB。两组的两条前台均以返回码 0 完成；后台进程均在前台测量结束后由控制器终止。

| 指标 | 仅透明可迁移分配（不启用 SchedUM） | 启用 SchedUM | 变化 |
| --- | ---: | ---: | ---: |
| 平均延迟 | 363.207 ms | 388.897 ms | +7.07% |
| p50 | 356.915 ms | 375.955 ms | +5.33% |
| p95 | 391.236 ms | 588.411 ms | +50.40% |
| p99 | 463.172 ms | 705.497 ms | +52.32% |
| 最大值 | 481.708 ms | 1023.877 ms | +112.55% |

SchedUM 组记录到 9 次自然压力回收，并登记了 182 个低优先级可迁移区域。该并发前台场景下，当前按需恢复策略会与两个前台竞争，导致尾延迟恶化；因此该组结果证明机制被触发，但尚未在多前台负载下带来性能收益。

原始结果：

- 非 SchedUM 对照：`benchmark_results/schedum_foreground2_ab_20260727_v6/xsched_managed/comparison.json`
- SchedUM 结果：`benchmark_results/schedum_foreground2_ab_20260727_v6/xsched_schedum/comparison.json`

### 间隙恢复与分段预取策略

为减少多前台场景中的恢复干扰，`MemoryAdmissionManager::BeforeQueueResume` 调整为：低优先级后台只有在没有更高优先级队列处于活动状态且显存不高于高水位，或者显存已经低于低水位时，才允许主动恢复；同时把默认恢复上限由 1 GiB 改为 256 MiB。内存区域以已恢复字节数跟踪，因此一个数 GiB 的区域会在多个允许恢复的间隙中逐段预取，而不是一次性迁回。

在同一双前台压力参数下重新运行（两条前台、batch=448；三条后台、batch=160；120 个前台样本）：

| 指标 | 不启用 SchedUM | 新恢复策略的 SchedUM | 变化 |
| --- | ---: | ---: | ---: |
| 平均延迟 | 341.454 ms | 349.953 ms | +2.49% |
| p50 | 352.381 ms | 355.081 ms | +0.77% |
| p95 | 361.406 ms | 367.247 ms | +1.62% |
| p99 | 403.296 ms | 500.412 ms | +24.08% |
| 最大值 | 439.024 ms | 538.612 ms | +22.68% |

该轮 SchedUM 共回收 9 次，并在允许窗口中完成 3 次、每次 256 MiB 的分段预取。相对旧恢复策略的 p99=705.497 ms，新策略将 p99 降至 500.412 ms；但与不启用 SchedUM 的同轮基线相比，尾延迟仍偏高，后续需要将“前台活动”从队列状态进一步细化到请求级别。

- 同轮非 SchedUM 对照：`benchmark_results/schedum_foreground2_ab_20260727_v7/xsched_managed/comparison.json`
- 新恢复策略 SchedUM：`benchmark_results/schedum_foreground2_ab_20260727_v7/xsched_schedum/comparison.json`

### 10 ms 前台连续空闲保护

这一轮最初将连续空闲判断写在 HPF 中，因此指标同时包含了 policy 改动，不能作为最终的解耦结果。后续实现已将该逻辑移出 HPF，见下一节。

最终稳态实验使用脚本原默认的 10 个 warmup batch，避免将首次回收后的启动收敛计入测量：

| 参数 | 设置 |
| --- | --- |
| 前台 | 2 个 ResNet50，batch=448 |
| 后台 | 3 个 MobileNetV2，batch=160 |
| 前台测量 | 每进程 60 个请求，共 120 个样本 |
| 前台 warmup | 每进程 10 batches |
| 后台预运行 | 15 s |
| 连续空闲保护 | 10 ms，仅 SchedUM 组 |
| XQueue level / threshold / batch commands | 1 / 16 / 8 |

| 指标 | 不启用 SchedUM | 启用 SchedUM + 10 ms 保护 | 变化 |
| --- | ---: | ---: | ---: |
| 平均延迟 | 369.930 ms | 343.476 ms | -7.15% |
| p50 | 370.218 ms | 351.111 ms | -5.16% |
| p95 | 376.238 ms | 353.037 ms | -6.17% |
| p99 | 377.341 ms | 354.271 ms | -6.11% |
| 最大值 | 620.942 ms | 354.573 ms | -42.90% |

两组的两个前台进程均以返回码 0 完成。SchedUM 组触发 6 次自然压力回收，并仅在允许窗口发生 3 次分段预取。结果表明连续空闲保护避免了后台在连续前台请求之间的短缝隙中恢复，使双前台场景下的平均和尾延迟均优于同轮基线。代价是当前实验没有统计后台吞吐；前台持续繁忙时，后台会被更长时间挂起。

- 同轮非 SchedUM 对照：`benchmark_results/schedum_foreground2_idle10_warmup10_ab_20260729/xsched_managed/comparison.json`
- SchedUM + 10 ms 保护：`benchmark_results/schedum_foreground2_idle10_warmup10_ab_20260729/xsched_schedum/comparison.json`

### 与 policy 解耦后的最终结果

连续空闲保护已从 `sched/src/policy/hpf.cpp` 完整移除，并迁移到独立的 `sched/schedum/admission` 层。现在执行顺序为：

1. HPF 或其他 policy 独立产生运行/挂起决定；
2. SchedUM 准入器通过通用 priority hint 识别前后台；
3. SchedUM 开启时，在调度操作下发前延迟不满足连续空闲条件的低优先级恢复；
4. policy 不引用 SchedUM，也不保存 SchedUM 状态。

由于 batch=448 位于两前台分配的 OOM 边缘，解耦版最终采用能稳定完成且仍触发高水位回收的前台 batch=416。其他参数保持不变：

| 参数 | 设置 |
| --- | --- |
| policy | HPF，两组完全相同 |
| 前台 | 2 个 ResNet50，batch=416，priority=1 |
| 后台 | 3 个 MobileNetV2，batch=160，priority=0 |
| 前台测量 | 每进程 60 个请求，共 120 个样本 |
| warmup / 后台预运行 | 10 batches / 15 s |
| SchedUM 连续空闲保护 | 开启组 10 ms，属于 SchedUM 内部恢复准入 |

| 指标 | 不启用 SchedUM | 启用解耦 SchedUM | 变化 |
| --- | ---: | ---: | ---: |
| 平均延迟 | 325.262 ms | 326.307 ms | +0.32% |
| p50 | 325.371 ms | 328.361 ms | +0.92% |
| p95 | 339.323 ms | 331.747 ms | -2.23% |
| p99 | 357.175 ms | 332.913 ms | -6.79% |
| 最大值 | 379.793 ms | 333.466 ms | -12.20% |

两组的两个前台均正常完成。SchedUM 触发 6 次自然压力回收；连续前台满载期间没有主动预取。结果表明，解耦后的 SchedUM 在平均和 p50 基本持平的情况下改善了 p95、p99 和最大延迟。

- 解耦非 SchedUM 基线：`benchmark_results/schedum_decoupled_idle10_batch416_ab_20260729/xsched_managed/comparison.json`
- 解耦 SchedUM：`benchmark_results/schedum_decoupled_idle10_batch416_ab_20260729/xsched_schedum/comparison.json`
