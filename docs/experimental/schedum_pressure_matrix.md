# SchedUM 自然显存压力实验报告

实验日期：2026-07-27 至 2026-07-30

基准入口：`benchmarks/realtime_inference_latency.py`

## 1. 实验摘要

本文使用赛题基准 `benchmarks/realtime_inference_latency.py`，评估 SchedUM 在
PyTorch 模型自然显存压力下的作用，并比较 HPF 与 SLO 调度策略。

实验遵循以下原则：

- 不人为申请额外 managed memory；
- 低优先级 MobileNetV2 训练进程仍调用普通 PyTorch/CUDA device allocation；
- CUDA shim 仅将后台进程中不小于 256 MiB 的大块分配透明转换为可迁移区域；
- 前台 ResNet50 和 Transformer 始终使用普通 device allocation；
- 比较 SchedUM 时保持 policy、模型、batch、并发数和 XQueue 参数不变；
- 比较 policy 时保持 SchedUM 状态和其他参数不变。

主要结果如下。

1. 在 HPF 并发矩阵的 6 组实验中，启用 SchedUM 后 p99 均未高于对应关闭组。
   ResNet50 单前台、Transformer 单前台和 Transformer 双前台的 p99 分别降低
   73.57%、76.53% 和 50.34%。
2. 在 ResNet50 ×1 与 Transformer ×1 的混合前台实验中，SchedUM 将总体 p99
   从 685.023 ms 降至 324.674 ms，降低 52.60%。
3. 在最终 HPF/SLO 压力矩阵的 7 组实验中，SLO 有 5 组 p99 更低、6 组共同
   窗口吞吐更高。其中 ResNet50 ×2 的 p99 降低 48.69%、吞吐提高 19.70%，
   混合前台的 p99 降低 26.16%、吞吐提高 13.74%。
4. SLO 并非所有组均优于 HPF：Transformer ×1 基本持平但略差；Transformer
   ×3 吞吐提高 9.79%，但两轮出现少量切换尖峰，三轮 p99 中位数高 3.39%。
5. 7 组、2 种 policy、每种 3 轮，共 42 轮最终 policy 实验均产生完整样本，
   所有前台返回 0。

## 2. SchedUM 工作方式与对照定义

SchedUM 与调度 policy 相互独立。HPF 或 SLO 决定哪些 XQueue 可以运行，
SchedUM 则负责显存压力回收和后台恢复准入。

本报告使用两个主要场景：

| 场景 | 透明可迁移分配 | 主动压力回收 | 10 ms 后台恢复保护 |
| --- | --- | --- | --- |
| `xsched_managed` | 开启 | 关闭 | 关闭 |
| `xsched_schedum` | 开启 | 开启 | 开启 |

`xsched_schedum` 设置 `XSCHED_CUDA_MEM_OVERSUB=1`。10 ms 保护位于独立的
`sched/schedum/admission` 层，属于 SchedUM 的后台恢复准入机制，不位于
`hpf.cpp` 或 `slo.cpp`，也不改变 policy 的优先级或 deadline 选择。

显存处理流程如下：

1. 后台进程通过普通 PyTorch/CUDA 接口申请显存；
2. shim 将满足门槛的大块后台分配转换为可迁移区域，并登记给 SchedUM；
3. 显存达到高水位时，SchedUM 优先回收低优先级、非活跃后台区域；
4. 前台运行期间禁止后台立即恢复；
5. 前台连续空闲达到 10 ms 且显存水位允许时，后台才可逐步恢复。

## 3. 实验环境与统计口径

### 3.1 公共参数

| 参数 | 设置 |
| --- | --- |
| GPU | NVIDIA A100 PCIe 40 GB |
| 前台 / 后台优先级 | 1 / 0 |
| 后台任务 | 3 个 MobileNetV2 continuous training |
| 后台 batch size | 160 |
| measured requests / warmup | 每个前台 60 / 10 |
| 后台预运行时间 | 15 s |
| XQueue level / threshold / batch commands | 1 / 16 / 8 |
| Transformer | 6 层，`d_model=768`，12 heads，FFN=3072 |
| Transformer sequence length | 128 |
| 可迁移分配门槛 | 256 MiB，仅低优先级后台 |
| SchedUM 前台连续空闲保护 | 10 ms |

### 3.2 指标

- 延迟指标均以一次前台 batch 请求为单位；
- 单前台吞吐可根据平均请求延迟计算：

```text
requests/s = 1000 / 平均请求延迟(ms)
samples/s  = batch × requests/s
```

- 多前台正式比较在全部 worker 完成 warmup 后通过文件屏障统一开始计时；
- 多前台吞吐使用所有 worker 从最早计时请求开始到最晚计时请求结束的共同
  wall-clock 窗口计算，避免不同 worker 错峰运行导致吞吐虚高；
- 混合前台的“总体延迟”将两种模型的请求合并统计，只用于观察系统级长尾；
  模型间计算量不同，因此模型级指标更适合解释各自性能；
- 后台训练为持续任务，本报告尚未统计后台吞吐；
- 后台返回 `-2` 或 `-15` 表示前台测量结束后由控制器发送 SIGINT/SIGTERM，
  不表示 OOM 或崩溃。

### 3.3 重复性说明

并发矩阵和混合前台 SchedUM A/B 为单轮完整实验。最终 HPF/SLO 比较对 7 种
前台组合、每种 policy 完整运行 3 轮，并对每项指标分别取中位数。第一、三轮
按 HPF→SLO 执行，第二轮按 SLO→HPF 反序执行，以减小运行顺序影响。

该 A100 未固定 application clock，且 persistence mode 关闭。诊断中观察到
ResNet50 单轮吞吐波动超过 5%。因此：

- 三轮中位数作为最终 policy 比较结论；
- 单轮中小于约 1% 的变化只描述为“基本持平”；
- 不将跨版本、跨时段的单轮结果直接解释为 policy 的因果收益。

## 4. 实验一：HPF 下的 SchedUM 并发矩阵

### 4.1 前台压力参数

不同并发数选择能够让全部进程建立、前台稳定完成，并使显存自然达到高水位的
batch size。

| 前台模型 | 前台并发 | 前台 batch | 总样本数 |
| --- | ---: | ---: | ---: |
| ResNet50 | 1 | 512 | 60 |
| ResNet50 | 2 | 416 | 120 |
| ResNet50 | 3 | 256 | 180 |
| Transformer | 1 | 256 | 60 |
| Transformer | 2 | 192 | 120 |
| Transformer | 3 | 176 | 180 |

两侧均使用 HPF。表内格式为“关闭 SchedUM → 启用 SchedUM（变化）”，负数
表示延迟降低。

### 4.2 ResNet50

| 并发 | 平均延迟 | p50 | p95 | p99 | 最大值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 304.505 → 181.909 ms（-40.26%） | 193.120 → 181.911 ms（-5.80%） | 679.253 → 182.686 ms（-73.11%） | **691.436 → 182.775 ms（-73.57%）** | 701.868 → 182.786 ms（-73.96%） |
| 2 | 322.153 → 323.010 ms（+0.27%） | 329.451 → 333.229 ms（+1.15%） | 346.932 → 338.167 ms（-2.53%） | **347.472 → 339.122 ms（-2.40%）** | 362.836 → 339.683 ms（-6.38%） |
| 3 | 317.141 → 296.848 ms（-6.40%） | 322.712 → 308.434 ms（-4.42%） | 335.896 → 323.609 ms（-3.66%） | **336.539 → 328.328 ms（-2.44%）** | 497.172 → 329.530 ms（-33.72%） |

### 4.3 Transformer

| 并发 | 平均延迟 | p50 | p95 | p99 | 最大值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 245.553 → 179.946 ms（-26.72%） | 184.506 → 179.842 ms（-2.53%） | 528.573 → 180.861 ms（-65.78%） | **772.474 → 181.333 ms（-76.53%）** | 796.551 → 181.454 ms（-77.22%） |
| 2 | 329.555 → 301.751 ms（-8.44%） | 300.728 → 301.702 ms（+0.32%） | 470.065 → 305.222 ms（-35.07%） | **615.184 → 305.498 ms（-50.34%）** | 624.939 → 305.712 ms（-51.08%） |
| 3 | 408.013 → 410.688 ms（+0.66%） | 408.166 → 412.783 ms（+1.13%） | 413.894 → 414.129 ms（+0.06%） | **415.256 → 414.854 ms（-0.10%）** | 415.488 → 415.574 ms（+0.02%） |

### 4.4 显存行为与结论

- 6 个启用组均发生 6 次自然显存压力回收；
- driver 记录的显存使用峰值均为 39.49/39.49 GiB；
- 单次回收约 0.99–4.70 GiB；
- ResNet50 并发 2 和 3 的启用组各发生 3 次 256 MiB 分段预取；
- 其余启用组在前台持续繁忙期间没有主动预取；
- 所有前台均返回 0，并产生完整样本。

SchedUM 的主要收益是消除高水位下的长尾尖峰，而不是保证所有分位数都改善。
ResNet50 双前台以及 Transformer 双/三前台的 p50 或平均值略有上升。
Transformer 三前台 p99 的 -0.10% 小于单轮运行波动，应视为基本持平。

## 5. 实验二：HPF 混合前台 SchedUM A/B

前台为 ResNet50 ×1 和 Transformer ×1，后台仍为 MobileNetV2 ×3。

```bash
--resnet-workers 1 \
--transformer-workers 1 \
--mobilenet-workers 3 \
--resnet-batch-size 416 \
--transformer-batch-size 192 \
--train-batch-size 160 \
--sequence-length 128 \
--requests 60 \
--warmup 10 \
--hp-delay 15 \
--xqueue-level 1 \
--threshold 16 \
--batch-commands 8 \
--foreground-idle-ms 10 \
--policy HPF
```

关闭组使用 `--scenario xsched_managed`，启用组使用
`--scenario xsched_schedum`，其余参数相同。

| 统计范围 | 指标 | 关闭 SchedUM | 启用 SchedUM | 变化 |
| --- | --- | ---: | ---: | ---: |
| 混合总体 | 平均 | 283.853 ms | 219.592 ms | -22.64% |
| 混合总体 | p50 | 294.015 ms | 205.233 ms | -30.20% |
| 混合总体 | p95 | 552.796 ms | 323.282 ms | -41.52% |
| 混合总体 | p99 | 685.023 ms | 324.674 ms | **-52.60%** |
| 混合总体 | 最大值 | 717.326 ms | 325.589 ms | -54.61% |
| ResNet50 | 平均 | 276.324 ms | 185.602 ms | -32.83% |
| ResNet50 | p99 | 681.884 ms | 325.052 ms | **-52.33%** |
| Transformer | 平均 | 291.382 ms | 253.581 ms | -12.97% |
| Transformer | p99 | 674.013 ms | 301.494 ms | **-55.27%** |

启用组显存自然达到 39.49/39.49 GiB，共发生 6 次压力回收，单次回收
1.71–4.15 GiB；前台持续运行期间没有后台主动预取。两个前台在两侧均返回 0。

## 6. 实验三：最终 SLO 与 HPF 压力矩阵

### 6.1 Deadline 与压力参数

在无后台的 `alone` 场景分别运行 10 个 warmup 和 60 个 measured requests，
以对应 batch 的独占平均延迟的 1.25 倍作为模型 deadline。

| 模型 | batch | 独占平均 | 独占 p99 | SLO deadline |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 | 512 | 170.509 ms | 170.991 ms | 213.136 ms |
| ResNet50 | 416 | 138.335 ms | 138.866 ms | 172.919 ms |
| ResNet50 | 256 | 86.082 ms | 86.372 ms | 107.602 ms |
| Transformer | 256 | 177.934 ms | 179.240 ms | 222.418 ms |
| Transformer | 192 | 134.587 ms | 135.746 ms | 168.234 ms |
| Transformer | 176 | 122.729 ms | 123.624 ms | 153.411 ms |

基准通过 `--resnet-exclusive-latency-ms`、
`--transformer-exclusive-latency-ms` 和默认值为 1.25 的
`--slo-latency-factor` 计算 deadline，并自动向前台 XQueue 注入 hint。

两种 policy 均启用 SchedUM。所有组均使用 MobileNetV2 ×3、训练 batch=160、
10 个 warmup、每个前台 60 个 measured requests、后台预运行 15 s 和 10 ms
前台保护。多前台在 warmup 后统一通过屏障开始计时。

### 6.2 SLO 实现调整

PyTorch 的一次请求包含多条存在依赖关系的 CUDA XQueue。SLO 因此以最紧急
XQueue 选择进程，再恢复该进程在设备上的全部 ready XQueue，避免只恢复单条
XQueue 导致请求无法推进。

为消除单前台下无意义的控制开销，最终 SLO 还包含以下轻量优化：

1. 只有两个及以上 latency-sensitive PID 在同一设备竞争时才启动 5 ms timer；
2. 没有 latency-sensitive 任务 ready 时，允许同类 batch PID 共同运行；
3. 唯一 latency-sensitive PID 直接进入快速路径，不更新 vruntime，也不执行
   全量 slack 最优队列搜索。

这些逻辑属于 SLO policy，不改变 SchedUM 的回收或恢复规则。

### 6.3 三轮中位数

吞吐均为共同 wall-clock 测量窗口内的前台样本吞吐。变化以 SLO 相对 HPF
计算，延迟负数、吞吐正数表示改善。

| 前台组合 | HPF 平均延迟 | SLO 平均延迟 | 平均延迟变化 |
| --- | ---: | ---: | ---: |
| ResNet50 ×1 | 173.344 ms | **171.408 ms** | **-1.12%** |
| ResNet50 ×2 | 339.876 ms | **284.570 ms** | **-16.27%** |
| ResNet50 ×3 | 311.667 ms | **270.103 ms** | **-13.34%** |
| Transformer ×1 | **180.317 ms** | 180.640 ms | +0.18% |
| Transformer ×2 | 303.025 ms | **273.619 ms** | **-9.70%** |
| Transformer ×3 | 411.983 ms | **372.392 ms** | **-9.61%** |
| ResNet50 ×1 + Transformer ×1 | 308.985 ms | **277.846 ms** | **-10.08%** |

| 前台组合 | HPF p99 | SLO p99 | p99 变化 | HPF 吞吐 | SLO 吞吐 | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 ×1，batch=512 | 174.086 ms | **171.954 ms** | **-1.22%** | 2952.663 images/s | **2986.180 images/s** | **+1.14%** |
| ResNet50 ×2，batch=416 | 571.208 ms | **293.070 ms** | **-48.69%** | 2431.549 images/s | **2910.577 images/s** | **+19.70%** |
| ResNet50 ×3，batch=256 | 331.480 ms | **279.515 ms** | **-15.68%** | 2440.902 images/s | **2822.146 images/s** | **+15.62%** |
| Transformer ×1，batch=256 | **181.652 ms** | 182.199 ms | +0.30% | **1419.418 seq/s** | 1416.839 seq/s | -0.18% |
| Transformer ×2，batch=192 | 363.321 ms | **292.942 ms** | **-19.37%** | 1266.361 seq/s | **1397.394 seq/s** | **+10.35%** |
| Transformer ×3，batch=176 | **415.981 ms** | 430.066 ms | +3.39% | 1280.767 seq/s | **1406.218 seq/s** | **+9.79%** |
| ResNet50 ×1 + Transformer ×1 | 384.490 ms | **283.905 ms** | **-26.16%** | 1915.438 samples/s | **2178.592 samples/s** | **+13.74%** |

总体结果：

- SLO 在 7 组中有 5 组 p99 更低，6 组吞吐更高；
- ResNet50 ×2 的收益最大，p99 降低 48.69%、吞吐提高 19.70%；
- 混合组不再错峰执行，SLO 仍将 p99 降低 26.16%、吞吐提高 13.74%；
- Transformer ×1 的差异小于 1%，应解释为基本持平，不能声称 SLO 获胜；
- Transformer ×3 的平均服务效率更高，因此吞吐提高 9.79%，但第一、三轮各有
  少量约 430–502 ms 的调度切换尖峰，导致 p99 中位数比 HPF 高 3.39%。

### 6.4 Deadline 达标率与有效性

| 前台组合 | HPF deadline 达标率 | SLO deadline 达标率 |
| --- | ---: | ---: |
| ResNet50 ×1 | 100.00% | 100.00% |
| ResNet50 ×2 | 0.00% | 0.83% |
| ResNet50 ×3 | 1.11% | 0.56% |
| Transformer ×1 | 100.00% | 100.00% |
| Transformer ×2 | 0.00% | 0.83% |
| Transformer ×3 | 0.00% | 1.11% |
| 混合 ×1+×1 | 5.83% | 0.83% |

单前台均 100% 达标。并发组的 deadline 是单任务独占延迟的 1.25 倍，但两到
三个持续满载前台的总需求已经超过设备容量，因此该 deadline 集合在物理上
不可满足。此时 SLO 的有效收益体现为过载下的 p99 和系统吞吐改善，而不能
解释为满足了不可行的 deadline。

42 轮最终 policy 实验均满足前台返回 0、每个 worker 产生 60 个完整样本，
并记录 6 次自然压力回收；所有轮次主动预取次数均为 0。

## 7. 历史结果与有效性说明

### 7.1 优化前单前台 SLO

优化前 SLO 每 5 ms 重发完整调度状态，并在无前台 ready 时轮转三个后台 PID。
这造成了不必要的控制面开销和恢复流量：

| 前台 | 优化前回收次数 | 优化前预取次数 | 最终 SLO 回收/预取 |
| --- | ---: | ---: | ---: |
| ResNet50 | 26 | 139 | 6 / 0 |
| Transformer | 8 | 17 | 6 / 0 |

优化前的大量迁移主要发生在正式计时窗口之外，因此不能简单解释为“测量请求
执行期间的缺页开销”。这些数据只用于说明实现迭代，不作为最终 policy 结论。

### 7.2 旧混合前台 SLO

早期混合 SLO 使用 XQueue 级选择和 vruntime tie-break。该版本在不启用
SchedUM 时总体 p99 比 HPF 低 22.16%，启用 SchedUM 时总体 p99 比 HPF 高
4.50%。随后发现 PyTorch 内部 XQueue 依赖，当前实现已改为进程级选择。

因此以下目录仅作为历史记录，不能代表当前 SLO 的混合前台性能：

`benchmark_results/schedum_mixed_policy_20260729/slo_fair/`

当前进程级 SLO 已使用 warmup 后统一起跑屏障完成三轮正式混合实验，最终结果
见 6.3 节。

## 8. 基准入口

基准支持在同一次运行中独立设置三类任务：

- `--resnet-workers`：ResNet50 前台进程数；
- `--transformer-workers`：Transformer 前台进程数；
- `--mobilenet-workers`：MobileNetV2 后台训练进程数；
- `--resnet-batch-size`、`--transformer-batch-size`、
  `--train-batch-size`：三类任务各自的 batch；
- `--policy`：传给 xserver 的 policy，例如 `HPF` 或 `SLO`；
- `--scenario`：选择 `xsched_managed` 或 `xsched_schedum`。

当一次运行包含多个前台 worker 时，基准会在所有 worker 完成 warmup 后自动
统一释放计时屏障，并在 `comparison.json` 中写入
`foreground_measurement_window_s`、
`foreground_wall_request_throughput_per_s` 和
`foreground_wall_sample_throughput_per_s`。

旧参数 `--foreground-model`、`--foreground-workers`、
`--background-workers` 和 `--batch-size` 仍可用于单模型前台。使用任一新的
模型级并发参数时，未指定的另一前台模型并发数按 0 处理。

## 9. 原始结果索引

### 9.1 HPF SchedUM 并发矩阵

| 组别 | 关闭 SchedUM | 启用 SchedUM |
| --- | --- | --- |
| ResNet50 ×1 | `benchmark_results/schedum_matrix_20260729/resnet_c1/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/resnet_c1/on/comparison.json` |
| ResNet50 ×2 | `benchmark_results/schedum_matrix_20260729/resnet_c2/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/resnet_c2/on/comparison.json` |
| ResNet50 ×3 | `benchmark_results/schedum_matrix_20260729/resnet_c3/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/resnet_c3/on/comparison.json` |
| Transformer ×1 | `benchmark_results/schedum_matrix_20260729/transformer_c1/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/transformer_c1/on/comparison.json` |
| Transformer ×2 | `benchmark_results/schedum_matrix_20260729/transformer_c2_b192/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/transformer_c2_b192/on/comparison.json` |
| Transformer ×3 | `benchmark_results/schedum_matrix_20260729/transformer_c3_b176/off/comparison.json` | `benchmark_results/schedum_matrix_20260729/transformer_c3_b176/on/comparison.json` |

### 9.2 HPF 混合前台 SchedUM A/B

- 关闭：
  `benchmark_results/schedum_mixed_20260729/r1_t1_m3_r416_t192_b160/off/comparison.json`
- 启用：
  `benchmark_results/schedum_mixed_20260729/r1_t1_m3_r416_t192_b160/on/comparison.json`

### 9.3 单前台独占延迟

- ResNet50：
  `benchmark_results/schedum_slo_single_20260729/exclusive/resnet_b512/comparison.json`
- Transformer：
  `benchmark_results/schedum_slo_single_20260729/exclusive/transformer_b256/comparison.json`

### 9.4 最终 HPF/SLO 三轮压力矩阵

- 单前台：
  `benchmark_results/schedum_policy_matrix_final_20260729/pressure/`
- warmup 同步后的多前台：
  `benchmark_results/schedum_policy_matrix_final_20260729/pressure_barrier/`
- 多前台目录包含 `resnet_c2`、`resnet_c3`、`transformer_c2`、
  `transformer_c3` 和 `mixed_r1_t1`；每个场景下均包含 `hpf_r1` 至
  `hpf_r3`、`slo_r1` 至 `slo_r3`。
- 对应独占延迟：
  `benchmark_results/schedum_policy_matrix_final_20260729/exclusive/`

### 9.5 历史与诊断结果

- 优化前单前台 SLO：
  `benchmark_results/schedum_slo_single_20260729/`
- SLO/HPF 顺序与反序诊断：
  `benchmark_results/schedum_policy_diagnosis_20260729/`
- 旧 XQueue 级混合前台 SLO：
  `benchmark_results/schedum_mixed_policy_20260729/slo_fair/`

每个 `comparison.json` 的同级目录包含 `config.json`；场景子目录包含
`latency.csv`、前后台日志、`summary.json` 和 `xserver.log`。

## 10. 相关实现

| 功能 | 文件 |
| --- | --- |
| 赛题模型、混合并发、warmup 屏障、deadline 和共同窗口吞吐 | `benchmarks/realtime_inference_latency.py` |
| SLO deadline、进程级选择和单前台快速路径 | `sched/src/policy/slo.cpp` |
| SchedUM 10 ms 后台恢复准入 | `sched/src/schedum/admission.cpp` |
| 透明大块 device allocation 转换 | `platforms/cuda/shim/src/shim.cpp` |
| 显存回收、预取和水位控制 | `preempt/src/memory/admission.cpp` |
