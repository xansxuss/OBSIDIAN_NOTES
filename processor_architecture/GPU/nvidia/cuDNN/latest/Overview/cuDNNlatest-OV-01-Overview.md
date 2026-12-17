---
title: cuDNN Latest Overview 01 - NVIDIA cuDNN
source: https://docs.nvidia.com/cudnn/overview
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「NVIDIA cuDNN」（Overview）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Overview
tags:
  - cuDNN
  - nvidia
  - GPU
  - Overview
  - latest
---

# 1. NVIDIA cuDNN

> 官方頁面：<https://docs.nvidia.com/cudnn/overview>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。


The NVIDIA CUDA Deep Neural Network library (cuDNN) provides optimized operations for training and inference on NVIDIA GPUs. Use attention, matrix multiplication, convolution, and multi-operation fusion through your framework or the cuDNN Python and C++ APIs.

## Integrations

Use cuDNN through the tools in your AI stack, or build directly on its graph APIs. These paths show how selected frameworks and libraries reach cuDNN. Support depends on the operation, selected backend, library versions, and GPU.

EXPLORE AN INTEGRATION

All paths

Training

Inference

Direct API

FRAMEWORKS & TRAINING

◒

PyTorch

J

JAX / XLA

M

Megatron Core

Transformer Engine ↓

PyTorch & JAX also connect directly

LLM INFERENCE

v

vLLM

S

SGLang

ϟ

FlashInfer ↓

cuDNN attention backend

BUILD & EXPERIMENT

\</>

**Your application**Python & C++

AI labs, research & benchmarks

cuDNN

Graph APIs & optimized kernels

Attention Matmul Convolution Fusion

ALSO IN THE ECOSYSTEM

TensorRT for RTX ↗

Tokamax ↗

**Find your path to cuDNN**

Select a framework or library to see how it connects and where to get
started.

[Developer guide](/cudnn/latest/developer/overview)

**Frameworks and training**

PyTorch and JAX connect directly to cuDNN. JAX and Megatron Core also
connect through Transformer Engine.

[Browse samples](/cudnn/latest/samples)

**LLM inference**

Explore the vLLM and SGLang paths through FlashInfer to the cuDNN
attention backend.

[Attention API](/cudnn/latest/operations/Attention)

**PyTorch → cuDNN**

Use cuDNN-backed operations through PyTorch, or integrate the frontend
directly with your tensors.

[Python samples](/cudnn/latest/samples)

**JAX / XLA → cuDNN**

JAX has a direct cuDNN attention path and a path through Transformer
Engine.

[JAX attention API](https://docs.jax.dev/en/latest/_autosummary/jax.nn.dot_product_attention.html)

**Megatron Core → Transformer Engine → cuDNN**

Transformer Engine connects Megatron training workloads to cuDNN
attention kernels.

[Megatron Core docs](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)

**Transformer Engine → cuDNN**

Explore fused attention support for PyTorch and JAX workloads.

[Transformer Engine docs](https://docs.nvidia.com/deeplearning/transformer-engine/examples/attention/attention.html)

**vLLM → FlashInfer → cuDNN**

Use cuDNN through the FlashInfer integration. Execution depends on the
selected backend and supported workload.

[FlashInfer cuDNN API](https://docs.flashinfer.ai/generated/flashinfer.prefill.cudnn_batch_prefill_with_kv_cache.html)

**SGLang → FlashInfer → cuDNN**

Use cuDNN through the FlashInfer integration. Execution depends on the
selected backend and supported workload.

[FlashInfer cuDNN API](https://docs.flashinfer.ai/generated/flashinfer.prefill.cudnn_batch_prefill_with_kv_cache.html)

**FlashInfer → cuDNN**

FlashInfer exposes batched prefill attention with paged KV cache
backed by cuDNN SDPA.

[Explore the API](https://docs.flashinfer.ai/generated/flashinfer.prefill.cudnn_batch_prefill_with_kv_cache.html)

**Your application → cuDNN**

Use the Python or C++ graph API for custom applications, research, and
benchmarks.

[Start building](/cudnn/latest/quickstart)

**TensorRT for RTX → cuDNN**

Explore cuDNN within the RTX inference stack. Check the TensorRT for
RTX documentation for supported computations.

[TensorRT for RTX docs](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/index.html)

**Tokamax → JAX → cuDNN**

Tokamax can select the cuDNN implementation of dot-product attention
through JAX.

[Tokamax](https://github.com/openxla/tokamax)

<noscript>
  Selecting paths requires JavaScript. Use the
  [developer guide](/developer/overview) to explore the APIs.
</noscript>

## Get started

Set up a compatible NVIDIA GPU, CUDA, and cuDNN backend before using the frontend. Check the [supported products](/cudnn/latest/reference/support-matrix) and [installation guide](/cudnn/latest/installation/frontend) for your environment.

#### Python

Install the Python frontend:

```bash
pip install nvidia-cudnn-frontend
```

Check that Python can load the cuDNN backend:

```python
import cudnn

print(cudnn.backend_version())
```

Follow the [Python installation guide](/cudnn/latest/installation/frontend/python-frontend-install), then [build and execute your first graph](/cudnn/latest/quickstart).

#### C++

Set up the headers and libraries with the [C++ installation guide](/cudnn/latest/installation/frontend/cpp-frontend-install). Include the frontend and create an empty graph:

```cpp
#include <cudnn_frontend.h>

auto graph = cudnn_frontend::graph::Graph();
```

Follow the [quick start](/cudnn/latest/quickstart) for a complete example that defines tensors, adds an operation, builds an execution plan, and runs the graph.

For most applications, start with the frontend APIs. Use the [cuDNN backend API](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html#api-overview) if you need a C-only interface or legacy fixed-function routines that the frontend does not expose.

## Operations

cuDNN supports individual operations and flexible fusion patterns. Describe a computation as an [operation graph](/cudnn/latest/developer/graph-api) so cuDNN can select an execution plan for your GPU.

#### [Attention](/cudnn/latest/operations/Attention)

Scaled dot-product attention for transformer training and inference.

#### [Matrix multiplication](/cudnn/latest/operations/Matmul)

Matrix products and supported fusion patterns.

#### [Convolution](/cudnn/latest/operations/Convolutions)

Convolution and cross-correlation for vision and other workloads.

#### [Normalization](/cudnn/latest/operations/Normalizations)

Batch, layer, instance, and RMS normalization.

#### [Mixture of experts](/cudnn/latest/operations/MoeGroupedMatmul)

Grouped matrix multiplication for expert workloads.

#### [Pointwise and reduction](/cudnn/latest/operations/Pointwise)

Arithmetic, activations, comparisons, and reductions.

cuDNN also supports softmax and [pooling](/cudnn/latest/operations/Resampling).

#### [Quick start](/cudnn/latest/quickstart)

Build and run your first computation graph in Python or C++.

#### [Samples](/cudnn/latest/samples)

Explore examples for attention, matrix multiplication, and more.

#### [Open-source kernels](/cudnn/latest/fe-oss-apis/overview)

Explore specialized attention, GEMM fusions, and normalization kernels.

## Contribute and get help

The cuDNN frontend is open source. [Explore the code](https://github.com/NVIDIA/cudnn-frontend), [contribute](https://github.com/NVIDIA/cudnn-frontend/blob/develop/CONTRIBUTING.md), or [report an issue](https://github.com/NVIDIA/cudnn-frontend/issues). See the [release notes](https://github.com/NVIDIA/cudnn-frontend/releases) for updates and [support resources](/cudnn/latest/reference/support) for help.

---
上一篇：（首篇）｜索引：[[cuDNN/latest/Overview/_index|索引]]｜下一篇：[[cuDNNlatest-OV-02-Quickstart]]
