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

## ResNet50 + Transformer 混合前台

### 可配置测试入口

基准现在可以在同一次运行中分别指定三种任务的并发数：

- `--resnet-workers`：ResNet50 前台进程数；
- `--transformer-workers`：Transformer 前台进程数；
- `--mobilenet-workers`：MobileNetV2 后台训练进程数；
- `--resnet-batch-size`、`--transformer-batch-size` 和
  `--train-batch-size`：三种任务各自的 batch；
- `--policy`：传给 xserver 的调度策略，例如 `HPF`、`HHPF`、`UP`、`PUP`、
  `KEDF`、`LAX`、`AWF`、`CHPF`、`CFS`、`MLFQ` 或 `SLO`。

原来的 `--foreground-model`、`--foreground-workers`、`--background-workers`
和 `--batch-size` 仍可用于单一前台模型，已有命令不需要修改。使用新的任一
前台并发参数时，未指定的另一种前台并发数按 0 处理。

本轮混合 HPF 压力实验的共同参数为：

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
`--scenario xsched_schedum`，除此之外参数相同。两种前台各产生 60 个样本；
由于 ResNet50 和 Transformer 的单请求计算量不同，分模型指标比混合总体指标
更适合解释模型自身的改善。

| 统计范围 | 指标 | 关闭 SchedUM | 启用 SchedUM | 变化 |
| --- | --- | ---: | ---: | ---: |
| 混合总体 | 平均 | 283.853 ms | 219.592 ms | -22.64% |
| 混合总体 | p50 | 294.015 ms | 205.233 ms | -30.20% |
| 混合总体 | p95 | 552.796 ms | 323.282 ms | -41.52% |
| 混合总体 | p99 | 685.023 ms | 324.674 ms | **-52.60%** |
| 混合总体 | 最大值 | 717.326 ms | 325.589 ms | -54.61% |
| ResNet50 | 平均 | 276.324 ms | 185.602 ms | -32.83% |
| ResNet50 | p50 | 288.959 ms | 143.504 ms | -50.34% |
| ResNet50 | p95 | 547.925 ms | 324.053 ms | -40.86% |
| ResNet50 | p99 | 681.884 ms | 325.052 ms | **-52.33%** |
| ResNet50 | 最大值 | 717.326 ms | 325.589 ms | -54.61% |
| Transformer | 平均 | 291.382 ms | 253.581 ms | -12.97% |
| Transformer | p50 | 294.015 ms | 280.801 ms | -4.49% |
| Transformer | p95 | 554.203 ms | 301.093 ms | -45.67% |
| Transformer | p99 | 674.013 ms | 301.494 ms | **-55.27%** |
| Transformer | 最大值 | 690.253 ms | 301.615 ms | -56.30% |

两个前台在两侧均返回 0，三个后台在前台结束后由控制器正常发送 SIGINT。启用
SchedUM 时显存自然达到 39.49/39.49 GiB，共触发 6 次压力回收，单次回收
1.71--4.15 GiB；前台持续运行期间没有后台主动预取。结果表明 SchedUM 不仅
能改善同构前台，在两个模型竞争 GPU 的混合前台场景中也消除了基线中的长尾
尖峰。

- 关闭 SchedUM：
  `benchmark_results/schedum_mixed_20260729/r1_t1_m3_r416_t192_b160/off/comparison.json`
- 启用 SchedUM：
  `benchmark_results/schedum_mixed_20260729/r1_t1_m3_r416_t192_b160/on/comparison.json`

## 混合前台下 SLO 与 HPF 对比

保持上一节的 ResNet50 ×1、Transformer ×1、MobileNetV2 ×3、三个 batch 和
全部 XQueue 参数不变，只把 `--policy` 在 `HPF` 与 `SLO` 之间切换。为避免把
显存机制和调度策略混在一起，分别比较关闭和启用 SchedUM 两种状态。

### SLO 同级公平性修正

原始 SLO 在该用例中无法完成：两个前台都通过自动 priority hint 设置为
priority=1，且没有 deadline；原实现遇到相同 priority 和无限 slack 时总是
选择遍历到的第一条 latency-sensitive queue，导致 Transformer 完成 60 个请求
后 ResNet50 仍长期饥饿。

修正只影响完全相同 priority 和 slack 的 tie-break：使用 SLO 已经维护的
`vruntime` 选择运行时间较少的 queue。紧急 deadline、不同 slack 和不同
priority 的原有选择顺序不变。修正后两个模型均能完成。

### 不启用 SchedUM

| 统计范围 | 指标 | HPF | SLO | SLO 相对 HPF |
| --- | --- | ---: | ---: | ---: |
| 混合总体 | 平均 | 283.853 ms | 264.455 ms | -6.83% |
| 混合总体 | p50 | 294.015 ms | 294.037 ms | +0.01% |
| 混合总体 | p95 | 552.796 ms | 348.314 ms | -36.99% |
| 混合总体 | p99 | 685.023 ms | 533.217 ms | **-22.16%** |
| 混合总体 | 最大值 | 717.326 ms | 633.409 ms | -11.70% |
| ResNet50 | p99 | 681.884 ms | 425.031 ms | **-37.67%** |
| Transformer | p99 | 674.013 ms | 579.090 ms | **-14.08%** |

不启用 SchedUM 时，修正后的 SLO 明显优于 HPF：总体 p99 降低 22.16%，主要
来自 SLO 在两个同优先级异构前台之间进行时间公平仲裁，避免单个模型形成很长
的连续等待。

### 启用 SchedUM

| 统计范围 | 指标 | HPF + SchedUM | SLO + SchedUM | SLO 相对 HPF |
| --- | --- | ---: | ---: | ---: |
| 混合总体 | 平均 | 219.592 ms | 233.924 ms | +6.53% |
| 混合总体 | p50 | 205.233 ms | 226.666 ms | +10.44% |
| 混合总体 | p95 | 323.282 ms | 337.837 ms | +4.50% |
| 混合总体 | p99 | 324.674 ms | 339.291 ms | **+4.50%** |
| 混合总体 | 最大值 | 325.589 ms | 339.740 ms | +4.35% |
| ResNet50 | p99 | 325.052 ms | 339.500 ms | +4.44% |
| Transformer | p99 | 301.494 ms | 300.384 ms | -0.37% |

启用 SchedUM 后，HPF 的混合总体效果更好，p99 比 SLO 低 4.50%。Transformer
单独看 SLO p99 略低 0.37%，但不足以抵消 ResNet50 的退化。

压力行为也不同：HPF + SchedUM 触发 6 次回收、没有主动预取；SLO +
SchedUM 触发 20 次回收和 118 次分段预取。SLO 的短时间片公平轮转制造了更多
后台可恢复窗口，使内存迁移与两个前台发生更频繁的交互。因此 SLO 单独使用时
能改善公平性，但当前 SchedUM 恢复策略与 HPF 的连续前台执行方式配合得更好。

四种组合按混合总体 p99 从低到高排列：

1. HPF + SchedUM：324.674 ms；
2. SLO + SchedUM：339.291 ms；
3. SLO，不启用 SchedUM：533.217 ms；
4. HPF，不启用 SchedUM：685.023 ms。

最终结论：如果本系统启用 SchedUM，当前应选择 HPF；如果不启用 SchedUM，
修正后的 SLO 比 HPF 更能控制该混合场景的尾延迟。

有效 SLO 原始结果：

- SLO、不启用 SchedUM：
  `benchmark_results/schedum_mixed_policy_20260729/slo_fair/r1_t1_m3_r416_t192_b160/off_v2/comparison.json`
- SLO + SchedUM：
  `benchmark_results/schedum_mixed_policy_20260729/slo_fair/r1_t1_m3_r416_t192_b160/on/comparison.json`

SLO 关闭组的第一次公平修正后运行虽然采集了完整样本，但两个前台在退出阶段
返回 `-11`，因此没有选作正式结果；同参数复跑的上述 `off_v2` 两个前台均返回
0。这说明 SLO 高频切换路径仍有偶发退出稳定性风险，后续应单独做重复性和退出
竞态测试。

注意：上述混合 SLO 结果使用的是 XQueue 级选择版本。下面的单前台 deadline
实验发现 PyTorch 内部 XQueue 之间存在依赖，因此当前 SLO 已改为“由最紧急
XQueue 选择进程，再恢复该进程的全部 ready XQueue”。这会改变混合场景行为，
所以上述混合 SLO 数据作为历史结果保留，不能代表进程级版本的最终性能。

## 单一前台 SLO：1.25 倍独占延迟

### 独占基准与 deadline

分别在无后台的 `alone` 场景运行 10 个 warmup 和 60 个 measured requests，
用独占平均每请求延迟乘以 1.25 生成模型专属 deadline：

| 模型 | batch | 独占平均 | 独占 p99 | SLO deadline |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 | 512 | 170.509 ms | 170.991 ms | 213.136 ms |
| Transformer | 256 | 177.934 ms | 179.240 ms | 222.418 ms |

基准新增 `--resnet-exclusive-latency-ms`、
`--transformer-exclusive-latency-ms` 和默认值为 1.25 的
`--slo-latency-factor`。当 policy 为 SLO 时，脚本按模型计算 deadline，并
通过自动 XQueue deadline hint 注入。

第一次直接把 deadline 设置到每条 PyTorch XQueue 后，ResNet50 warmup 无法
推进。原因是原 SLO 每个设备只恢复一条 queue，而一次 PyTorch 请求内部存在
多条相互依赖的 queue。因此当前 SLO 在保持进程间 deadline 选择的同时，以
被选中 queue 的 PID 为执行单元，恢复该进程在设备上的全部 ready queue。

### 与 HPF 对比

压力参数与单前台 HPF 矩阵完全相同：3 个 MobileNetV2 后台、训练 batch=160、
60 个请求、10 个 warmup、后台预运行 15 s。吞吐量按无请求间隔的顺序执行
计算：

```text
requests/s = 1000 / 平均每请求延迟(ms)
samples/s  = batch × requests/s
```

#### ResNet50，batch=512

| SchedUM | Policy | p99 | requests/s | images/s |
| --- | --- | ---: | ---: | ---: |
| 关闭 | HPF | 691.436 ms | 3.284 | 1681.417 |
| 关闭 | SLO | 593.312 ms | 4.419 | 2262.483 |
| 启用 | HPF | **182.775 ms** | **5.497** | **2814.594** |
| 启用 | SLO | 191.669 ms | 5.245 | 2685.225 |

不启用 SchedUM 时，SLO 相对 HPF 将 p99 降低 14.19%，吞吐提高 34.56%。
启用 SchedUM 时，SLO 的 p99 反而高 4.87%，吞吐低 4.60%；HPF + SchedUM
是该模型的最佳组合。

#### Transformer，batch=256，sequence length=128

| SchedUM | Policy | p99 | requests/s | sequences/s |
| --- | --- | ---: | ---: | ---: |
| 关闭 | HPF | 772.474 ms | 4.072 | 1042.545 |
| 关闭 | SLO | 417.328 ms | 4.460 | 1141.710 |
| 启用 | HPF | 181.333 ms | 5.557 | 1422.649 |
| 启用 | SLO | **180.343 ms** | **5.565** | **1424.660** |

不启用 SchedUM 时，SLO 相对 HPF 将 p99 降低 45.98%，吞吐提高 9.51%。
启用 SchedUM 后两种 policy 基本持平：SLO p99 低 0.55%，吞吐高 0.14%。

### Deadline 达标率与内存行为

启用 SchedUM 后，两种 SLO 单前台的 60 个请求都满足各自的 1.25 倍 deadline，
达标率为 100%。关闭 SchedUM 时，ResNet50 达标率为 85.00%，Transformer 为
73.33%。

SLO + SchedUM 的迁移频率仍明显高于 HPF：ResNet50 触发 26 次回收和 139 次
预取，Transformer 触发 8 次回收和 17 次预取；对应 HPF 单前台均为 6 次回收、
0 次主动预取。这解释了为什么 ResNet50 上 SLO 的 deadline 调度收益被显存
迁移开销抵消，而 Transformer 最终只表现为与 HPF 持平。

四个 SLO 正式压力组的前台都产生 60 个样本并返回 0。

原始结果：

- ResNet50 独占：
  `benchmark_results/schedum_slo_single_20260729/exclusive/resnet_b512/comparison.json`
- Transformer 独占：
  `benchmark_results/schedum_slo_single_20260729/exclusive/transformer_b256/comparison.json`
- ResNet50 SLO、不启用 SchedUM：
  `benchmark_results/schedum_slo_single_20260729/resnet_b512/off_v2/comparison.json`
- ResNet50 SLO + SchedUM：
  `benchmark_results/schedum_slo_single_20260729/resnet_b512/on/comparison.json`
- Transformer SLO、不启用 SchedUM：
  `benchmark_results/schedum_slo_single_20260729/transformer_b256/off/comparison.json`
- Transformer SLO + SchedUM：
  `benchmark_results/schedum_slo_single_20260729/transformer_b256/on/comparison.json`
