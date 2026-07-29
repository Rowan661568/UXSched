# SchedUM：双模型、多前台自然压力矩阵

## 实验目标

在赛题用例 `benchmarks/realtime_inference_latency.py` 上分别使用 ResNet50 和
Transformer 作为前台推理任务，将前台并发数从 1 增加到 3，比较 HPF 下关闭和
启用 SchedUM 时的延迟。后台固定为 3 个 MobileNetV2 训练进程。压力完全来自
原 PyTorch 模型的普通 CUDA allocation，没有人为分配额外的 managed memory。

本轮六组的 SchedUM p99 均低于对应基线。单前台和 Transformer 双前台的改善
明显；Transformer 三前台只降低 0.10%，小于通常的运行间波动，应该理解为
“基本持平且本轮略优”，不能据此声称三前台下有显著收益。

## 对照条件

两侧均使用 HPF、相同模型、batch、并发数、优先级和 XQueue 参数。两侧的三个
低优先级训练进程仍调用普通 PyTorch/CUDA 分配，shim 都会把不小于 256 MiB
的大块 device allocation 透明转换为可迁移区域；前台仍使用普通 device
allocation。

- 关闭 SchedUM：场景名 `xsched_managed`，只有透明可迁移分配，不执行主动
  水位回收。
- 启用 SchedUM：场景名 `xsched_schedum`，设置
  `XSCHED_CUDA_MEM_OVERSUB=1`，执行主动水位回收，并启用 SchedUM 层的
  10 ms 前台连续空闲保护。
- 10 ms 保护位于独立的 `sched/schedum/admission` 层，不在 `hpf.cpp` 中；
  它属于 SchedUM 的后台恢复准入机制，不改变 HPF 的优先级选择。

共同参数如下。

| 参数 | 设置 |
| --- | --- |
| GPU | NVIDIA A100 40 GB |
| policy | HPF |
| 前台 / 后台优先级 | 1 / 0 |
| 后台任务 | 3 个 MobileNetV2 continuous training |
| 后台 batch size | 160 |
| 每个前台 measured requests / warmup | 60 / 10 |
| 后台预运行时间 | 15 s |
| XQueue level / threshold / batch commands | 1 / 16 / 8 |
| Transformer | 6 层，`d_model=768`，12 heads，FFN=3072，sequence length=128 |
| 可迁移分配门槛 | 256 MiB，仅低优先级后台 |
| SchedUM 前台连续空闲保护 | 10 ms，仅启用组 |

不同并发数使用能让前后台全部建立、前台稳定完成且显存自然达到高水位的 batch：

| 前台模型 | 前台并发 | 前台 batch | 前台样本数 |
| --- | ---: | ---: | ---: |
| ResNet50 | 1 | 512 | 60 |
| ResNet50 | 2 | 416 | 120 |
| ResNet50 | 3 | 256 | 180 |
| Transformer | 1 | 256 | 60 |
| Transformer | 2 | 192 | 120 |
| Transformer | 3 | 176 | 180 |

## 结果

表内每个单元格为“关闭 SchedUM → 启用 SchedUM（变化）”；负数表示延迟降低。

### ResNet50

| 前台并发 | 平均延迟 | p50 | p95 | p99 | 最大值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 304.505 → 181.909 ms（-40.26%） | 193.120 → 181.911 ms（-5.80%） | 679.253 → 182.686 ms（-73.11%） | **691.436 → 182.775 ms（-73.57%）** | 701.868 → 182.786 ms（-73.96%） |
| 2 | 322.153 → 323.010 ms（+0.27%） | 329.451 → 333.229 ms（+1.15%） | 346.932 → 338.167 ms（-2.53%） | **347.472 → 339.122 ms（-2.40%）** | 362.836 → 339.683 ms（-6.38%） |
| 3 | 317.141 → 296.848 ms（-6.40%） | 322.712 → 308.434 ms（-4.42%） | 335.896 → 323.609 ms（-3.66%） | **336.539 → 328.328 ms（-2.44%）** | 497.172 → 329.530 ms（-33.72%） |

### Transformer

| 前台并发 | 平均延迟 | p50 | p95 | p99 | 最大值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 245.553 → 179.946 ms（-26.72%） | 184.506 → 179.842 ms（-2.53%） | 528.573 → 180.861 ms（-65.78%） | **772.474 → 181.333 ms（-76.53%）** | 796.551 → 181.454 ms（-77.22%） |
| 2 | 329.555 → 301.751 ms（-8.44%） | 300.728 → 301.702 ms（+0.32%） | 470.065 → 305.222 ms（-35.07%） | **615.184 → 305.498 ms（-50.34%）** | 624.939 → 305.712 ms（-51.08%） |
| 3 | 408.013 → 410.688 ms（+0.66%） | 408.166 → 412.783 ms（+1.13%） | 413.894 → 414.129 ms（+0.06%） | **415.256 → 414.854 ms（-0.10%）** | 415.488 → 415.574 ms（+0.02%） |

六个启用组均触发了 6 次自然显存压力回收，driver 记录的显存使用峰值均为
39.49/39.49 GiB；单次回收约 0.99--4.70 GiB。ResNet50 并发 2 和 3 的启用组
各发生 3 次 256 MiB 分段预取，其余组在前台持续繁忙期间没有主动预取。

所有前台进程均返回 0，并分别产生了 60、120 或 180 个完整样本。后台返回
`-2` 是因为基准控制器在所有前台测量结束后向持续训练进程发送 SIGINT，不是
训练进程崩溃或 OOM。

## 结论

1. SchedUM 的主要价值体现在避免高水位下的长尾尖峰。六组 p99 都低于同参数
   基线，其中 ResNet50 单前台、Transformer 单前台和双前台分别降低 73.57%、
   76.53% 和 50.34%。
2. 前台并发越高，HPF 本身越容易让前台持续占满 GPU，后台可运行窗口和
   SchedUM 可消除的迁移尖峰都变少，因此收益收窄。Transformer 三前台的
   -0.10% 仅能说明没有观察到尾延迟退化，仍需要多轮重复实验建立置信区间。
3. SchedUM 不保证所有分位数同时改善。ResNet50 双前台以及 Transformer
   双/三前台的 p50 或平均值有轻微上升；当前结果支持“改善尾延迟”的目标，
   但还不能支持“全面提高前台性能”。
4. 本实验没有统计后台吞吐。10 ms 恢复保护会延长后台挂起时间，后续应把
   后台吞吐和多轮 p99 方差一并纳入评价。

## 原始结果

| 组别 | 关闭 SchedUM | 启用 SchedUM |
| --- | --- | --- |
| ResNet50 ×1 | `benchmark_results/schedum_matrix_20260729/resnet_c1/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/resnet_c1/on/comparison.json` |
| ResNet50 ×2 | `benchmark_results/schedum_matrix_20260729/resnet_c2/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/resnet_c2/on/comparison.json` |
| ResNet50 ×3 | `benchmark_results/schedum_matrix_20260729/resnet_c3/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/resnet_c3/on/comparison.json` |
| Transformer ×1 | `benchmark_results/schedum_matrix_20260729/transformer_c1/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/transformer_c1/on/comparison.json` |
| Transformer ×2 | `benchmark_results/schedum_matrix_20260729/transformer_c2_b192/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/transformer_c2_b192/on/comparison.json` |
| Transformer ×3 | `benchmark_results/schedum_matrix_20260729/transformer_c3_b176/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/transformer_c3_b176/on/comparison.json` |

每个 `comparison.json` 的同级目录保存完整 `config.json`；场景子目录保存每个
前后台进程的日志和 `xserver.log`。核心实现改动位于
`preempt/src/memory/admission.cpp`，赛题模型与并发入口位于
`benchmarks/realtime_inference_latency.py`。
