# 开源之夏 2026：面向 RISC-V 的 llama.cpp RVV 算子优化

## 1. 项目信息

- 项目编号：`26a190058`
- 学生：gitGurugu
- 导师：杨旺
- 开源组织：EulixOS
- 上游项目：<https://github.com/ggml-org/llama.cpp>
- 项目代码仓库：<https://gitee.com/eulixos/llama.cpp>

本项目围绕 llama.cpp / GGML 的 SpacemiT（RVV，VLEN=1024）后端完成三项算子覆盖与加速，分别覆盖 MXFP4 dense repack、Q4_1 32x256 列交错，以及 GATED_DELTA_NET 的 RVV 路由。三项成果均已合入 llama.cpp 上游。

| 算子与成果 | 上游 PR | 合入状态 |
| --- | --- | --- |
| MXFP4 dense repack + IME2 M1/M4 | [#31776](https://github.com/ggml-org/llama.cpp/pull/31776) | 2026-11-08 合入 |
| Q4_1 32x256 HP 分发 | [#31929](https://github.com/ggml-org/llama.cpp/pull/31929) | 2026-11-12 合入 |
| GATED_DELTA_NET SpacemiT RVV 路由 | [#31897](https://github.com/ggml-org/llama.cpp/pull/31897) | 2026-11-12 合入 |

## 2. 文件结构

```text
summer_ospp_2026/
├── llama.cpp-a8575a3ef4e2631d0540b2879fff86ad8411dbf6.zip
├── patches/
│   ├── 31776-ggml-enable-MXFP4-dense-repack-and-IME2-acceleration-for-SpacemiT-CPU-backend.patch
│   ├── 31897-ggml-route-GATED_DELTA_NET-to-the-SpacemiT-RVV-kernel.patch
│   └── 31929-ggml-dispatch-SpacemiT-Q4_1-32x256.patch
├── setup.sh
└── readme.md
```

源码压缩包固定在上游提交 `a8575a3ef4e2631d0540b2879fff86ad8411dbf6`，即三个 PR 均已合入后的版本。`patches/` 保存各 PR 的完整邮件格式补丁，供独立审查和追溯；每个补丁文件对应一个上游合入提交。源码压缩包已经包含这些修改，执行 `setup.sh` 时不要再次应用补丁。

本目录提供源码压缩包、三个 PR 的补丁和构建脚本，不单独附带验证脚本、补充测试材料或校验清单。测试配置及结果可参阅各 PR 的说明。

## 3. 核心实现

### 3.1 MXFP4 dense repack 与 IME2 加速

打开 SpacemiT 后端中已有但被禁用的 MXFP4 dense `MUL_MAT` 选择器，将满足对齐条件的二维权重接到 IME2 路径，并接通已有的 M1/M4 汇编内核。修正剩余行断言与缺失的向量寄存器 clobber，并拒绝非连续 RHS，避免错误结果。

### 3.2 Q4_1 32x256 HP 分发

Q4_0 的 32x256 路径已经在用。本项打开 Q4_1 在 `ne[1] % 32 == 0` 且 `ne[0] % 256 == 0` 时的 `q4_1_32x256_q8_0` 选择器，补全 `gemm_kernel_i8i4_hp_m1` 对独立 uint8 zero-point 数组的分支，并复用既有 M4/HP 量化与调度。其余形状仍走 32x32。

### 3.3 GATED_DELTA_NET RVV 路由

原先 `GATED_DELTA_NET` 的 SpacemiT compute case 被注释，算子落在普通 CPU 标量路径。本项增加 `forward_gated_delta_net_f32`，在 `ime.cpp` 中按与 `NORM` / `RMS_NORM` 相同的方式做类型分发，并在 `params->use_ref` 时回退通用实现，保证 `test-backend-ops` 的参考路径与被测路径独立。

## 4. 构建

环境要求：Linux、CMake、支持 RV64 的 GCC/Clang 工具链，以及支持 RVV 的目标机（本项目在 SpacemiT K3 A100，VLEN=1024 上验证）。

在本目录执行原生 RV64 构建：

```bash
bash setup.sh
```

默认最多使用 6 个并行编译任务。可通过环境变量调整输出目录和并行度：

```bash
LLAMA_BUILD_DIR=/path/to/build LLAMA_BUILD_JOBS=6 bash setup.sh
```

交叉编译时设置工具链文件：

```bash
CMAKE_TOOLCHAIN_FILE=/path/to/riscv64-toolchain.cmake \
LLAMA_BUILD_DIR=/path/to/build \
bash setup.sh
```

## 5. 正确性验证摘要

验证平台为 SpacemiT K3。MXFP4 与 Q4_1 使用专用 buffer 路径与独立对照；GATED_DELTA_NET 使用 `test-backend-ops`，并在 `use_ref` 打开后与通用 CPU 对照。三项上游 PR 对应测试均通过，未观察到 NaN/Inf。细节见各 PR 说明。

## 6. 性能结果摘要

测试在 SpacemiT K3 A100（CPU8-15，VLEN=1024）上进行。MXFP4 与 Q4_1 的主指标为 `llama-bench` 的 token/s；GATED_DELTA_NET 的主指标为 micro ms/run（或 us/run）几何平均。

| 工作负载 | 平台 | 指标 | 加速比 |
| --- | --- | --- | ---: |
| MXFP4 mixed Mamba-130M，`--repack 1` | K3 A100 | pp128 / tg128 | 5.35x / 2.72x |
| Qwen2.5-1.5B Q4_1，`--repack 1`，相对 32x32 | K3 A100 | pp128 / tg128 | 1.302x / 1.089x |
| GATED_DELTA_NET micro，12 shapes | K3 A100 | geomean us/run | ~1.61x |

更完整的命令行、路由计数与 X100 回退检查见各上游 PR。
