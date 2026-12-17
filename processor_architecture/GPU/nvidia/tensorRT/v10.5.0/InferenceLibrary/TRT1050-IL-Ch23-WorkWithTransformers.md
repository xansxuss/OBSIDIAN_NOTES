---
title: TensorRT 10.5.0 – Working with Transformers
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-transformers.html
author: 
published: 
created: 2026-11-20
description: TensorRT Transformer 加速 API：RoPE（IRotaryEmbeddingLayer）、KV Cache（IKVCacheUpdateLayer）、MoE（IMoELayer）、Multi-Head Attention Fusion，以及多 GPU Context Parallelism（預覽）。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - transformer
  - LLM
  - attention
  - KV-cache
  - RoPE
  - MoE
  - nvidia
---

# Working with Transformers

TensorRT 提供多個專用 Transformer 加速 API，涵蓋 RoPE、KV Cache、MoE 以及 Multi-Head Attention 融合。

---

## 1. RoPE（IRotaryEmbeddingLayer）

> TRT 10.15.1 新增，支援所有 SM 版本。

| 輸入 | 說明 |
|------|------|
| index 0：input | 輸入 activation，shape `[B, N, S, H]` |
| index 1：cosCache | cosine 值，shape `[B, S, H/2]`（或 `[maxPosId+1, rotaryDim/2]`）|
| index 2：sinCache | sine 值，同 cosCache |
| index 3（選用）：positionIds | 位置索引，shape `[B, S]` |

**屬性：**
- `interleaved`：是否交錯格式（相鄰 2 元素組成旋轉向量）
- `rotaryEmbeddingDim`：參與 RoPE 的隱藏維度（0 = 全部）

```cpp
IRotaryEmbeddingLayer* ropeQ = network->addRotaryEmbedding(
    *qInput, *ropeCosCache, *ropeSinCache,
    /*interleaved=*/false, /*rotaryEmbeddingDim=*/0);
ropeQ->setInput(3, *positionIds);  // 可選
```

---

## 2. KV Cache（IKVCacheUpdateLayer）

> TRT 10.15.1 新增。

| 輸入 | 說明 |
|------|------|
| index 0：cache | 當前 KV cache，shape `[B, N, S_max, H]` |
| index 1：update | 新增的 K 或 V，shape `[B, N, S_new, H]` |
| index 2：writeIndices | 每個序列的寫入起始位置，shape `[B]` |

**輸出：** 更新後的 cache，shape `[B, N, S_max, H]`

**重要限制：** cache 輸入與輸出必須使用**相同記憶體位址**（in-place 更新）。

```cpp
// 設定相同記憶體位址
context->setTensorAddress("kCacheInput", cachePtr);
context->setTensorAddress("kCacheOutput", cachePtr);  // 同一指標

IKVCacheUpdateLayer* kCacheLayer = network->addKVCacheUpdate(
    *kCacheInput, *ropeKTensor, *kCacheIndices, KVCacheMode::kLINEAR);
```

---

## 3. MoE（IMoELayer）

> 僅支援 **SM110**（Blackwell）。

| 輸入 | 說明 |
|------|------|
| index 0：hiddenStates | `[B, S, H]` |
| index 1：selectedExpertsForTokens | `[B, S, topK]` |
| index 2：scoresForSelectedExperts | `[B, S, topK]` |
| fcGateWeights（via setGatedWeights）| `[numExperts, H, I]` |
| fcUpWeights | `[numExperts, H, I]` |
| fcDownWeights | `[numExperts, I, H]` |

**支援設定：**
- 權重：NVFP4 雙重量化（Scales 為 FP8）
- hiddenStates：FP8 靜態量化
- 內部 mul 輸出：FP8 靜態量化（`setQuantizationStatic`）
- `activationType`：None 或 SiLU
- 序列長度 S > 16 效能有限

---

## 4. Multi-Head Attention（MHA）融合

MHA 計算：`softmax(Q * Kᵀ ⊗ mask) * V`

> 融合優化將記憶體複雜度從 O(S²) 降低至 O(S)（Flash Attention）。

### 方法一（推薦）：IAttention API

```cpp
IAttention* attention = network->addAttention(
    *scaledQ, *kPresent, *vPresent,
    AttentionNormalizationOp::kSOFTMAX, /*causal=*/false);
attention->setDecomposable(true);  // 允許 fallback 到非融合 kernel
```

**GQA/MQA 支援：** N_kv == 1（MQA）或 N_q % N_kv == 0（GQA）時自動支援。

**FP8 量化 Attention：** 在 Q/K/V 輸入前加 Q/DQ 層，並設定：
```cpp
attention->setNormalizationQuantizeScale(scale);
attention->setNormalizationQuantizeToType(DataType::kFP8);
```

**Mask 設定：**
```cpp
attention->setCausal(true);        // 因果遮罩
attention->setMask(maskTensor);    // 自訂遮罩
```

### 方法二：Primitive INetwork 層組合

由 `IMatrixMultiplyLayer` + `ISoftMaxLayer` + Q/DQ 層組合，TRT 自動識別並融合。

---

## MHA 融合支援矩陣（SM100/SM110）

| 特性 | FP16 | BF16 | FP8 |
|------|------|------|-----|
| Head Size H | 8 ≤ H ≤ 128，H%8=0 | 8 ≤ H ≤ 128，H%8=0 | 16 ≤ H ≤ 128，H%16=0 |
| Sequence Length | 無限制 | 無限制 | 無限制 |
| BMM1 Accumulation | FP32 | FP32 | FP32 |

> FP8 MHA 在 H ≥ 128 或 S ≥ 128 時效能優於 FP16 MHA。

---

## FP8 MHA 完整工作流程

```bash
# 1. 安裝 TensorRT Model Optimizer
pip3 install --extra-index-url https://pypi.nvidia.com nvidia-modelopt

# 2. 量化 ONNX 模型（FP8）
python3 -m modelopt.onnx.quantization \
  --onnx_path=model.onnx --quantize_mode=fp8 \
  --calibration_data=calib.npy --calibration_method=entropy \
  --output_path=model.quant.onnx

# 3. 編譯
trtexec --onnx=model.quant.onnx --saveEngine=model.engine \
  --stronglyTyped --skipInference --profilingVerbosity=detailed

# 4. 確認 MHA 是否融合
trtexec --loadEngine=model.engine \
  --profilingVerbosity=detailed --dumpLayerInfo --skipInference &> output.log
# 在 output.log 中搜尋 "mha" 確認融合
```

---

## 5. Multi-Device Attention（預覽功能）

> TRT 10.16，Context Parallelism，僅 **SM100（Blackwell）及以後**。

透過 NCCL 跨多 GPU 切分 KV 序列：

```cpp
// Builder 設定
config->setPreviewFeature(PreviewFeature::kMULTIDEVICE_RUNTIME_10_16, true);
auto attention = network->addAttention(query, key, value,
    AttentionNormalizationOp::kSOFTMAX, false);
attention->setNbRanks(numGpus);

// Runtime（每個 rank）
context->setCommunicator(ncclComm);
context->enqueueV3(stream);
```

**支援格式：** BF16、FP16  
**需求：** NCCL communicator（`ncclCommInitRank` 或 `ncclCommInitAll`）

---

## 相關參考

- [[TRT1050-IL-Ch11-QuantizedTypes]] — FP8/INT8 量化型別
- [[TRT1050-IL-Ch13-DynamicShapesBasics]] — 動態形狀
- [[TRT1050-IL-Ch12-AccuracyConsiderations]] — 精度考量
