---
title: TensorRT 8.5.3 Developer Guide - Ch14 Troubleshooting
source: https://web.archive.org/web/20230206032744/https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html
author: NVIDIA
published: 2023-01-20
created: 2026-11-20
description: TensorRT 常見問題解答（FAQ）、錯誤訊息說明、程式碼分析工具（Sanitizer/Valgrind/Compute Sanitizer）、日誌格式解讀與問題回報指引
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - 除錯
  - 錯誤訊息
  - Polygraphy
  - Sanitizer
  - NVIDIA
---

# Ch14 Troubleshooting

> 原始文件：https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#troubleshooting

相關筆記：[[TRT853-DG-Ch07-WorkingWithINT8]] | [[TRT853-DG-Ch13-PerformanceBestPractices]]

---

## 14.1 常見問題解答（FAQ）

### Q：如何建立支援多種批次大小的引擎？
使用 [[TRT853-DG-Ch08-WorkingWithDynamicShapes]] 中的 Optimization Profile，對多個批次大小設定 `OptProfilerSelector::kOPT`。

### Q：引擎與校準表可跨 TensorRT 版本移植嗎？
**否**。引擎（PLAN）與 INT8 校準表不保證跨版本相容，升版後必須重新建構。

### Q：如何選擇最佳 Workspace 大小？
透過 `IBuilderConfig::setMemoryPoolLimit()` 設定上限，建議給 Builder 最大可用記憶體。Runtime 只分配實際需要的量（不超過設定值），通常更少。

### Q：如何在多 GPU 上使用 TensorRT？
```cpp
cudaSetDevice(gpuId); // 在建構引擎或反序列化前呼叫
// IExecutionContext 綁定於建立時的 GPU
```

### Q：如何查詢 TensorRT 程式庫版本？
```bash
nm -D libnvinfer.so.* | grep tensorrt_version
# 輸出：00000000abcd1234 B tensorrt_version_#_#_#_#
```

### Q：網路輸出錯誤時如何排查？
1. 開啟 `kVERBOSE` 等級日誌
2. 確認輸入預處理格式正確
3. 先用 FP32 執行排除精度問題
4. 標記中間張量為輸出，驗證中間結果（注意：會抑制最佳化，可能影響結果）
5. 使用 **Polygraphy** 輔助診斷

### Q：如何在 TensorRT 實作 Batch Normalization？
```text
adjustedScale = scale / sqrt(variance + epsilon)
batchNorm     = (input + bias - (adjustedScale * mean)) * adjustedScale
```
透過 `IElementWiseLayer` 序列實作。

### Q：為何 DLA 推論比 GPU 慢？
DLA 設計目標為**最大化能源效率**而非單純速度，可視延遲/吞吐量需求與功耗預算選擇。可同時使用 GPU 與 DLA 以提升整體吞吐量。

### Q：TensorRT 支援 INT4/INT16 量化嗎？
目前（8.5.3）均**不支援**。

### Q：UFF 解析器缺少某層？
UFF 已棄用，建議改用 ONNX 工作流程。

### Q：可以同時使用多個 TensorRT Builder 嗎？
**不建議**。多個 Builder 並行（如多個 `trtexec` 實例）會過度使用系統資源，導致不確定行為。建議分別使用 `--saveEngine` 建構後，再用 `--loadEngine` 載入執行。

### Q：哪些層可以使用 Tensor Core 加速？
卷積（Conv）、反卷積（Deconv）、全連接（FC）、矩陣乘法（GEMM）等數學密集層，部分小通道數/小 group 情況可能選用非 Tensor Core 實作。

### Q：為何有 reformatting 層卻無警告訊息？
Reformat-free I/O 只保證**網路輸入/輸出**不需重新格式化，TensorRT 仍可能在內部張量插入 reformatting 層以提升效能。

---

## 14.2 錯誤訊息說明

### UFF 解析器錯誤

| 錯誤訊息 | 說明 |
|----------|------|
| `The input to the Scale Layer is required to have a minimum of 3 dimensions.` | 輸入維度不正確；UFF 中輸入維度不含批次維度 |
| `Invalid scale mode, nbWeights: <X>` | Scale 層參數配置錯誤 |
| `kernel weights has count <X> but <Y> was expected` | 權重數量不符期望 |
| `<NODE> Axis node has op <OP>, expected Const.` | Axis 必須為 Const 節點，不能為動態值 |

### ONNX 解析器錯誤

| 錯誤訊息 | 說明 |
|----------|------|
| `<X> must be an initializer!` | 該 ONNX 節點輸入需為 Initializer。可用 Polygraphy 常數摺疊：`polygraphy surgeon sanitize model.onnx --fold-constants --output model_folded.onnx` |
| `!inputs.at(X).is_weights()` | 同上 |
| `getPluginCreator() could not find Plugin <name> version 1` | ONNX 解析器無法找到對應 Plugin |

### TensorRT 核心程式庫錯誤

| 類別 | 錯誤訊息 | 說明 |
|------|----------|------|
| **安裝問題** | `Cuda initialization failure with error <code>` | CUDA 或 NVIDIA 驅動安裝損毀 |
| **Builder 錯誤** | `could not find any implementation for node <name>. Try increasing workspace size` | Workspace 不足或 Bug；嘗試增大 `setMemoryPoolLimit()` |
| **Builder 錯誤** | `(kernel/bias) weights has non-zero count but null values` | Weights 結構 count/values 欄位不一致 |
| **Builder 錯誤** | `Builder was created on device different from current device.` | `IBuilder` 建立後不能切換 GPU |
| **INT8 校準錯誤** | `Tensor <X> is uniformly zero.` | 張量分佈全為零：常數零張量、ReLU 全負輸入、校準圖片未提供等 |
| **INT8 校準錯誤** | `Could not find scales for tensor <X>.` | 未設定 INT8 Calibrator 或自訂 Scales 不完整 |
| **版本相容性** | `engine plan file is not compatible with this version of TensorRT` | 引擎版本不符，需重新建構 |
| **版本相容性** | `expecting compute <X> got compute <Y>` | 建構與執行的 GPU Compute Capability 不同，需重新建構 |
| **版本相容性** | `Using engine across different models of devices is not recommended` | 相同 Compute Capability 但不同型號，可能影響效能 |
| **記憶體不足** | `GPU memory allocation failed` / `GPU does not meet minimum memory requirements` | GPU 記憶體不足，無法載入引擎 |
| **FP16 相容性** | `Network needs native FP16 and platform does not have native FP16` | GPU 不支援 FP16；改用 FP32 或更換 GPU |
| **Plugin 錯誤** | `Custom layer <name> returned non-zero initialization` | Plugin `initialize()` 回傳非零值，需檢查 Plugin 實作 |

---

## 14.3 程式碼分析工具

### 14.3.1 Google Sanitizers

#### Address Sanitizer (ASan) 注意事項
- **dlopen 記憶體洩漏誤報**：不要在 Sanitizer 下呼叫 `dlclose`，或在 `dlopen` 時傳入 `RTLD_NODELETE`
- **CUDA + ASan**：需加入 `protect_shadow_gap=0`
  ```bash
  export ASAN_OPTIONS="protect_shadow_gap=0"
  ```
- **CUDA 11.4 誤報**：再加 `alloc_dealloc_mismatch=0`

#### Thread Sanitizer (TSan) 注意事項
建立抑制檔後使用：
```bash
echo "race::dlopen" > tsan.supp
export TSAN_OPTIONS="suppressions=tsan.supp"
```

#### Undefined Behavior Sanitizer (UBSan)
搭配 `-fvisibility=hidden` 有誤報，需加 `-fno-sanitize=vptr`。

### 14.3.2 Valgrind

Valgrind `memcheck` 可能誤報 `dlopen` 相關記憶體洩漏，需在抑制檔加入：
```text
{
   Memory leak errors with dlopen
   Memcheck:Leak
   match-leak-kinds: definite
   ...
   fun:*dlopen*
   ...
}
```
CUDA 11.4 額外加 `--show-mismatched-frees=no`。

### 14.3.3 Compute Sanitizer

`cuGetProcAddress` 可能回傳錯誤碼 500（CUDA 向後相容性檢查），可忽略或用 `--report-api-errors no` 抑制。

---

## 14.4 解讀日誌中的格式輸出

TensorRT 日誌中的張量格式以 **型別 + stride + 向量化資訊** 表示：

### 範例一：FP16 NHWC 格式
```
Half(60,1:8,12,3)
```
- `Half`：元素型別 `DataType::kHALF`（16-bit float）
- `:8`：每向量 8 個元素，沿第 2 軸向量化
- 位址計算：
  ```
  ((half*)base) + (60*n + 1*⌊c/8⌋ + 12*h + 3*w) * 8 + (c mod 8)
  ```

### 範例二：INT8 NCHW 格式
```
Int8(105,15:4,3,1)
```
- `Int8`：元素型別 `DataType::kINT8`
- `:4`：每向量 4 個元素
- 位址計算：
  ```
  (int8_t*)base + (105*n + 15*⌊c/4⌋ + 3*h + w) * 4 + (c mod 4)
  ```

> Scalar 格式（向量大小 = 1）省略 `:1`

---

## 14.5 回報問題

### 14.5.1 回報管道
- **NVIDIA Developer Forum**（需先登入 NVIDIA 開發者帳號）
- **TensorRT GitHub Issues**

### 必要資訊清單
- 環境：OS/Linux 版本、GPU 型號、NVIDIA 驅動、CUDA、cuDNN、Python、TensorFlow/PyTorch/ONNX 版本、TensorRT 版本
- 問題詳細描述
- 重現步驟（ONNX 檔案、最小重現腳本、`kVERBOSE` 日誌）

### 14.5.2 回報功能問題
確保引擎在相同環境（相同 TensorRT/CUDA/cuDNN/GPU）建構與執行；確認 `LD_LIBRARY_PATH` 連結到正確版本。

### 14.5.3 回報精確度問題

**收集診斷資訊：**
```bash
# 使用 Polygraphy 比對 TensorRT vs ONNX Runtime 輸出
polygraphy surgeon sanitize model.onnx --fold-constants --output model_folded.onnx
```

注意：即使 FP32 也不保證與 PyTorch/TF/ORT 位元相同（浮點運算順序不同）；mAP 或 BLEU 等指標明顯下降才算真正 Bug。

**FP16 出現 NaN/Inf 時：**
- 限制權重與輸入範圍（如 [-1, 1]）
- 對 Reduce、ElementWise Power 等易溢出層強制使用 FP32

### 14.5.4 回報效能問題

```bash
# 完整效能日誌
trtexec --onnx=<onnx_file> <精度與形狀旗標> \
  --verbose --profilingVerbosity=detailed \
  --dumpLayerInfo --dumpProfile --separateProfileRun \
  --useCudaGraph --noDataTransfers --useSpinWait --duration=60

# 配合 Nsight Systems 收集分析檔
trtexec --onnx=<onnx_file> <旗標> --verbose --profilingVerbosity=detailed \
  --dumpLayerInfo --saveEngine=<engine_path>
nsys profile -o <output> trtexec --loadEngine=<engine_path> \
  <旗標> --noDataTransfers --useSpinWait --warmUp=0 --duration=0 --iterations=20
```

---

## 導覽

← [[TRT853-DG-Ch13-PerformanceBestPractices]] | [[TRT853-DG-ChA-AppendixA]] →
