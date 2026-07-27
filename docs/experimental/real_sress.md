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
