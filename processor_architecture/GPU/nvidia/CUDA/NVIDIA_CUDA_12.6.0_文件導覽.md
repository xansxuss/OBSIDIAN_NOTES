---
title: NVIDIA CUDA 12.6.0 文件導覽（CUDA / PTX / cuDNN / Codec）
source: https://docs.nvidia.com/cuda/archive/12.6.0/
author:
published:
created: 2026-11-07
description: CUDA 12.6.0 官方文件頁面過濾整理，聚焦 CUDA 程式撰寫、PTX、cuDNN、Video Codec 相關文件連結
categorization: processor_architecture/GPU/nvidia
tags:
  - CUDA
  - PTX
  - cuDNN
  - VideoCodec
  - NVIDIA
  - 文件索引
---

## CUDA 程式撰寫

相關既有筆記：[[CUDA_roadmap]] · [[CUDA_kernel_roadmap]] · [[cuda_reference]] · [[Understanding_CUDA_for_GPU_computing]]

| 文件                          | 說明                                                                                                                        | 連結                                                                                       |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| CUDA C Programming Guide    | 核心指南（kernel、memory model、同步）→ 見 [[CUDA-Programming-Guide-01-Introduction]] [[CUDA-Programming-Guide-02-ProgrammingModel]] | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html)    |
| CUDA C Best Practices Guide | 效能最佳化建議 → 見 [[Optimization_Techniques]]                                                                                   | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html) |
| CUDA Runtime API            | Runtime 層 API（`cudaMalloc`、`cudaMemcpy`、[[cudaStream_t]]、[[cudaStreamCreateWithFlags]]）                                   | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/index.html)            |
| CUDA Driver API             | Driver 層低階 API → 見 [[CUresult]]                                                                                           | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/index.html)             |
| CUDA Math API               | 數學函式（`__sinf`、`__expf`）→ 見 [[cuda_fmaf]]                                                                                  | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/index.html)               |
| NVCC Compiler Driver        | 編譯器用法與選項 → 見 [[cuda_compiled]]                                                                                            | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html)   |
| NVRTC (Runtime Compilation) | 執行期動態編譯 CUDA kernel                                                                                                       | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html)                       |
| CUDA Binary Utilities       | `cuobjdump`、`nvdisasm` → 見 [[Tool_usage]]                                                                                 | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-binary-utilities/index.html)       |
| CUDA on WSL                 | Windows Subsystem for Linux 上的 CUDA                                                                                       | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/wsl-user-guide/index.html)              |
| CUDA for Tegra              | Jetson / Tegra 嵌入式平台注意事項                                                                                                  | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-for-tegra-appnote/index.html)      |

## PTX（Parallel Thread Execution）

相關既有筆記：[[nvidia_gpu_SIMD_SIMT]] · [[CUDA_SIMT_執行模型與Coalesced_Memory_Access]] · [[loop_unrolling_CUDA]]

| 文件 | 說明 | 連結 |
|------|------|------|
| PTX ISA Reference | PTX 組合語言完整指令集規格 | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html) |
| Inline PTX Assembly | 在 CUDA C++ 內嵌寫 PTX | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/inline-ptx-assembly/index.html) |
| PTX Compiler APIs | 程式化呼叫 PTX 編譯器（libptxcompiler） | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/ptx-compiler-api/index.html) |
| PTX Writer's Guide to Interoperability | PTX 與其他語言/框架的互操作性 | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/ptx-writers-guide-to-interoperability/index.html) |
| NVVM IR Specification | LLVM-based NVVM IR（PTX 的中間表示）→ 見 [[NVIDIA_CuTe_DSL_使用教學]] | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/nvvm-ir-spec/index.html) |
| libNVVM API | 呼叫 NVVM 編譯器的 C API | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/libnvvm-api/index.html) |
| libdevice User's Guide | PTX 可用的內建數學裝置函式庫 | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/libdevice-users-guide/index.html) |
| nvJitLink | 執行期 JIT linking（整合多架構 PTX / cubin） | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/nvjitlink/index.html) |
| nvFatbin | Fatbin 格式封裝多架構 cubin/PTX | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/nvfatbin/index.html) |

## cuDNN

> ⚠️ cuDNN 為獨立套件，未包含在 CUDA 12.6.0 文件目錄中。
> 相關範例程式碼目錄：`processor_architecture/GPU/nvidia/Sample_code/CUDNN`

| 文件 | 連結 |
|------|------|
| cuDNN Developer Guide（最新） | [🔗](https://docs.nvidia.com/deeplearning/cudnn/latest/) |
| cuDNN API Reference | [🔗](https://docs.nvidia.com/deeplearning/cudnn/api/overview.html) |

## Video Codec（影像編解碼）

相關既有筆記：[[NVIDIA硬體解編碼器架構]] · [[x86_NVIDIA_dGPU_硬體解編碼研究筆記]] · [[NvDecoder類別解析]] · [[cuviddec_h標頭檔解析]] · [[nvcuvid_h標頭檔解析]] · [[ffmpeg_nvidia硬體解碼器系列]]

| 文件 | 說明 | 連結 |
|------|------|------|
| NVIDIA Video Codec SDK | NVENC / NVDEC 硬體編解碼主文件 | [🔗](https://developer.nvidia.com/nvidia-video-codec-sdk) |
| nvJPEG | GPU 加速 JPEG 編解碼（含於 CUDA 12.6） | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/nvjpeg/index.html) |
| NPP（影像處理函式庫） | NVIDIA Performance Primitives → 見 [[NPP->npp8u]] | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/npp/index.html) |

## GPUDirect Storage（cuFile）

相關既有筆記：[[cuFile_GDS環境驗證與compat_mode]] · [[cuFile詳細介紹]]

| 文件 | 說明 | 連結 |
|------|------|------|
| cuFile API Reference Guide | GPUDirect Storage cuFile API | [🔗](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/index.html) |
| GPUDirect RDMA | GPU 與 RDMA 裝置直接傳輸 | [🔗](https://docs.nvidia.com/cuda/archive/12.6.0/gpudirect-rdma/index.html) |

## 備註

- **cuDNN** 與 **Video Codec SDK** 均為獨立套件，版本號與 CUDA Toolkit 分開管理
- PTX ISA 是撰寫低階 CUDA kernel 或實作編譯器後端時的核心規格文件
- nvJitLink / nvFatbin 適合需要動態組裝多架構 kernel 的進階場景（如推論引擎）
- 完整 CUDA 學習路線見 [[CUDA_roadmap]] 與 [[CUDA_kernel_roadmap]]