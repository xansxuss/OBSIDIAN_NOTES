---
title: TensorRT 10.5.0 Developer Guide Ch13 - Working with DLA
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#dla_topic
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 13 章：DLA 的建構與啟動、layer 支援與限制、GPU fallback、I/O 格式、standalone 模式、記憶體池與稀疏性。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/DeveloperGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - developer-guide
---

# 13. Working with DLA

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#dla_topic>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]、[[CUDA-Tegra-Ch07-cuDLA]]

## 本章重點

NVIDIA DLA（Deep Learning Accelerator）是專為深度學習運算設計的固定功能加速器，目標是以硬體完整加速卷積神經網路（CNN），支援 convolution、deconvolution、fully connected、activation、pooling、batch normalization 等 layer，但**不支援顯式量化（Explicit Quantization）**。

- 用途：把 CNN 運算從 iGPU 卸載（offload）出去，這類負載的功耗效率明顯更好；在重視冗餘的任務關鍵或安全應用中，也能提供獨立的執行管線。
- 為 DLA 建模時，TensorRT builder 解析網路後呼叫 DLA compiler，把網路編譯成 **DLA loadable**。
- 相關筆記：[[CUDA-Tegra-Ch07-cuDLA]]（cuDLA）、[[trtexec_help]]。

## 13.1 建構與啟動 Loadable

DLA loadable 可內嵌在 TensorRT engine 中，也可產生獨立（standalone）形式（見 13.5）。

### 13.1.1 使用 `trtexec`

用 `--useDLACore` 讓 `trtexec` 使用 DLA。例：在 DLA core 0 以 FP16 執行 ResNet-50，不支援的 layer 退回 GPU（GPU Fallback）：

```bash
./trtexec --onnx=data/resnet50/ResNet50.onnx --useDLACore=0 --fp16 --allowGPUFallback
```

### 13.1.2 使用 TensorRT API

#### 13.1.2.1 TensorRT 推論時在 DLA 上執行

- DLA 目前只支援 **FP16 與 INT8** 模式的網路。`DeviceType` 列舉用來指定網路或 layer 執行的裝置。
- `IBuilderConfig` 的 DLA 相關 API：

| API | 功能 |
|-----|------|
| `setDeviceType(ILayer*, DeviceType)` | 設定 layer 必須執行的裝置 |
| `getDeviceType(const ILayer*)` | 取得 layer 執行的裝置；在 GPU 上則回傳 `DeviceType::kGPU` |
| `canRunOnDLA(const ILayer*)` | 檢查 layer 能否在 DLA 上執行 |
| `setDefaultDeviceType(DeviceType)` | 設定 builder 預設裝置；除非用 `setDeviceType` 覆寫，所有能在 DLA 執行的 layer 都會在 DLA 執行 |
| `getDefaultDeviceType()` | 取得預設裝置 |
| `isDeviceTypeSet(const ILayer*)` | 檢查該 layer 是否明確設定過裝置 |
| `resetDeviceType(ILayer*)` | 重設該 layer 的裝置為預設值，未指定預設則為 `kGPU` |
| `allowGPUFallback(bool)` | 通知 builder：原本應在 DLA 執行的 layer 無法執行時改用 GPU（見 13.3） |
| `reset()` | 重設 `IBuilderConfig` 狀態，所有 layer 的裝置變回 `kGPU`，builder 可再用於建構不同 DLA 設定的網路 |

- `IBuilder` 的輔助 API：
  - `getMaxDLABatchSize()`：回傳 DLA 支援的最大 batch size。注意：任一 tensor 的索引維度總體積與要求的 batch size 乘積不可超過此值。
  - `getNbDLACores()`：回傳可用的 DLA core 數量。
- 若無法存取 builder（例如推論應用程式在線上載入 plan 檔），可用 `IRuntime` 的 DLA 擴充：`getNbDLACores()`、`setDLACore(int dlaCore)`（值介於 `0` 到 `getNbDLACores() - 1`，預設 0）、`getDLACore()`（預設 0）。

#### 13.1.2.2 範例：以 DLA 執行 sample

```cpp
auto builder = SampleUniquePtr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(gLogger));
if (!builder) return false;
builder->setMaxBatchSize(batchSize);
config->setMaxWorkspaceSize(16_MB);

// 啟用 GPUFallback 模式，並選擇 FP16 或 INT8
config->setFlag(BuilderFlag::kGPU_FALLBACK);
config->setFlag(BuilderFlag::kFP16);   // 或 config->setFlag(BuilderFlag::kINT8);

// 啟用 DLA 執行，dlaCore 指定要使用的 DLA core
config->setDefaultDeviceType(DeviceType::kDLA);
config->setDLACore(dlaCore);
```

- 做完這些修改，sampleMNIST 即可在 DLA 上執行；要指定 DLA core，在 sample 指令後加 `--useDLACore=<core>`。

#### 13.1.2.3 範例：建立網路時為單一 layer 啟用 DLA

以 Input、Convolution、Output 組成的簡單網路為例：

```cpp
// 1. 建立 builder、builder config 與 network
IBuilder* builder = createInferBuilder(gLogger);
IBuilderConfig* config = builder.createBuilderConfig();
INetworkDefinition* network = builder->createNetworkV2(0U);

// 2. 加入輸入 layer
auto data = network->addInput(INPUT_BLOB_NAME, dt, Dims3{1, INPUT_H, INPUT_W});

// 3. 加入 convolution layer（輸出 20 個 feature map、5x5 kernel、filter 與 bias 權重）
auto conv1 = network->addConvolution(*data->getOutput(0), 20, DimsHW{5, 5},
                                     weightMap["conv1filter"], weightMap["conv1bias"]);
conv1->setStride(DimsHW{1, 1});

// 4. 設定該 convolution layer 在 DLA 上執行
if (canRunOnDLA(conv1))
{
    config->setFlag(BuilderFlag::kFP16);   // 或 kINT8
    builder->setDeviceType(conv1, DeviceType::kDLA);
}

// 5. 標記輸出
network->markOutput(*conv1->getOutput(0));

// 6. 設定要執行的 DLA core
config->setDLACore(0);
```

（官方範例的 API 呼叫寫法依原文保留，實際上 `setDeviceType` / `canRunOnDLA` 為 `IBuilderConfig` 的成員，請以 API 文件為準。）

### 13.1.3 使用 cuDLA API

- cuDLA 是 CUDA 程式模型的擴充，把 DLA runtime 軟體與 CUDA 整合，使你能用 stream、graph 等 CUDA 結構啟動 DLA loadable。
- GPU 與 DLA 之間共用緩衝區的管理與任務同步，由 cuDLA 透明處理。
- 要用 TensorRT 建出可搭配 cuDLA 的獨立 DLA loadable，見 13.5。

## 13.2 DLA 支援的 Layer 與限制

### 13.2.1 一般限制

- 最大支援 batch size 為 4096；非 batch 維度的最大大小為 8192。
- **不支援動態維度**：萬用字元（wildcard）維度的 profile `min`、`max`、`opt` 必須相等；執行期維度必須與建構時的維度相同。
- 若有中間 layer 無法在 DLA 執行且啟用 `GPUFallback`，TensorRT 可能把網路切成多個 DLA loadable；否則可能報錯並退回（見 13.3）。
- 因硬體與軟體記憶體限制，每個 core 同時最多只能載入 16 個 DLA loadable。
- 單一 DLA loadable 內，每個 layer 的 batch size 必須相同；batch size 不同的 layer 會被切到不同的 DLA graph。
- 注意：DLA 的 batch size 是「除 `CHW` 之外所有索引維度」的乘積。例：輸入維度 `NPQRS`，有效 batch size 為 `N*P`。

### 13.2.2 各 Layer 的支援與限制

| Layer | 主要限制 |
|-------|----------|
| Convolution / Fully Connected | 僅支援 2 個空間維度；FP16 與 INT8；kernel 各維度 `[1,32]`；padding `[0,31]` 且須小於對應 kernel 維度；stride `[1,8]`；輸出 map 數 `[1,8192]`；輸入通道數 `[1,8192]`；`kDLA_LINEAR`、`kCHW16`、`kCHW32` 格式的 group 數 `[1,8192]`，`kDLA_HWC4` 格式 group 數 `[1,4]`；dilation `[1,32]`；若 CBUF 需求 `wtBanksForOneKernel + minDataBanks` 超過 `numConvBufBankAllotted` 上限 16 則不支援（CBUF 為卷積內部存放輸入權重與 activation 的快取，詳細資訊會顯示在記錄輸出） |
| Deconvolution | 僅 2 個空間維度；FP16 與 INT8；kernel 與 stride 為 `[1,32]` 或 `1x[64,96,128]`、`[64,96,128]x1`；TensorRT 停用 DLA 上 `[23-32]` 的方形 kernel 與 stride（會嚴重拖慢編譯）；padding 必須為 `0`；group 與 dilation 必須為 `1`；輸入、輸出通道數 `[1,8192]` |
| Pooling | 僅 2 個空間維度；FP16 與 INT8；`kMAX`、`kAVERAGE`；window `[1,8]`；padding `[0,7]`；stride `[1,16]`；INT8 時輸入輸出 tensor scale 必須相同 |
| Activation | 僅 2 個空間維度；FP16 與 INT8；支援 `ReLU`、`Sigmoid`、`TanH`、`Clipped ReLU`、`Leaky ReLU`；`ReLU` 不支援負斜率；`Clipped ReLU` 僅支援 `[1,127]`；`TanH`、`Sigmoid` 的 INT8 以自動升級為 FP16 來支援 |
| Parametric ReLU | slope 輸入必須是建構期常數，且 rank 與輸入 tensor 相同 |
| ElementWise | 僅 2 個空間維度；FP16 與 INT8；`Sum`、`Sub`、`Product`、`Max`、`Min`、`Div`、`Pow`、`Equal`、`Greater`、`Less`；廣播限於 NCHW（形狀相同）、NC11、N111 三種；`Div` 的被除數可為 INT8、FP16 或 FP32 常數，除數必須是 INT8 或 FP32 常數，若其一為常數則其權重值必須全部相同，另一個輸入需為非常數的 INT8；`Pow` 一個輸入必須是填滿相同值的 FP32 常數，另一個為 INT8 非常數 |
| 比較運算（`Equal`、`Greater`、`Less`） | 僅支援 INT8 layer 精度與 INT8 輸入（常數須為填滿相同值的 FP32）；輸出必須是 FP16 或 INT8，所以比較 layer 後面要緊接 Cast（`IIdentityLayer` / `ICastLayer`）轉成 FP16 或 INT8，且除此 Cast 外不能有其他直接使用者；此比較 layer 與後續 Cast 須明確設為 DLA 與 INT8，否則會在 GPU 執行；即使允許 GPU fallback，部分情況（如 loadable 編譯失敗）仍可能建構失敗，此時應取消兩者的裝置類型與 / 或精度設定，讓兩者都卸載到 GPU |
| Scale | 僅 2 個空間維度；FP16 與 INT8；模式支援 `Uniform`、`Per-Channel`、`ElementWise`；僅支援 `scale` 與 `shift` 運算 |
| LRN | window 大小 `3`、`5`、`7` 或 `9`；僅支援 `ACROSS_CHANNELS`；INT8 以自動升級為 FP16 來支援 |
| Concatenation | 僅沿通道軸；至少兩個輸入；所有輸入空間維度相同；FP16 與 INT8；INT8 時所有輸入的動態範圍須相同，且輸出的動態範圍須等於各輸入 |
| Resize | scale 數量必須剛好 4 個，前兩個（batch、通道）必須為 `1`；最後兩個（高、寬）在 nearest-neighbor 模式須為 `[1,32]` 的整數，bilinear 模式須為 `[1,4]` 的整數；bilinear INT8 時若輸入動態範圍大於輸出動態範圍，layer 會升級為 FP16 以保持精度，可能增加延遲 |
| Unary | 支援 `ABS`、`SIN`、`COS`、`ATAN`；`SIN`、`COS`、`ATAN` 的輸入精度須為 INT8；所有輸入非 batch 維度須在 `[1,8192]` |
| Slice | FP16 與 INT8；支援到 DLA 的一般 batch 上限；非 batch 維度 `[1,8192]`；僅支援 4-D 輸入且在 CHW 維度切片；僅支援靜態切片（參數由 `ISliceLayer` setter 或常數輸入 tensor 靜態提供） |
| SoftMax | **僅 NVIDIA Orin 支援，Xavier 不支援**；非 batch 維度 `[1,8192]`；axis 必須是非 batch 維度；FP16 與 INT8；內部有兩種模式依輸入形狀自動選擇：「準確模式」於所有非 batch、非 axis 維度皆為 `1` 時啟動；「最佳化模式」允許非 batch、非 axis 維度大於 1，但限制 axis 維度 ≤ 1024，並含近似計算，可能有微小誤差，axis 愈接近 1024 誤差愈大 |
| Shuffle | 僅 4-D 輸入；非 batch 維度 `[1,8192]`；DLA 會把 layer 拆成獨立的 transpose 與 reshape，因此上述限制套用到每個被拆出的運算；batch 維度不可參與 reshape 或 transpose |
| Reduce | 僅 4-D 輸入；非 batch 維度 `[1,8192]`；FP16 與 INT8；僅支援 MAX 運算，可對 CHW 軸的任意組合做 reduce |

### 13.2.3 在 NVIDIA Orin 上推論

- 由於 Orin 與 Xavier 的 DLA 硬體規格不同，Orin 上 FP16 convolution 的延遲可能最多增加 2 倍。
- Orin 的 DLA 會把非 convolution 運算（FP16 與 INT8）的權重以 **FP19** 值（4 位元組容器）存放在 loadable 內，且通道維度會補齊到 16 的倍數（FP16）或 32 的倍數（INT8）。尤其是大型逐元素 `Scale`、`Add`、`Sub` 運算，會讓 DLA loadable 變大，連帶使包含它的 engine 變大；圖最佳化也可能因改變 layer 類型而無意間觸發這種情況。

## 13.3 GPU Fallback 模式

`GPUFallbackMode` 讓 builder 在標記為 DLA 的 layer 無法在 DLA 執行時改用 GPU。layer 無法在 DLA 執行的原因：

1. layer 的運算 DLA 不支援。
2. 指定的參數超出 DLA 支援範圍。
3. 給定的 batch size 超過 DLA 最大允許值（見 13.2）。
4. 網路中 layer 的組合使內部狀態超出 DLA 能支援的範圍。
5. 平台上沒有可用的 DLA engine。

停用 GPU fallback 時，若有 layer 無法在 DLA 執行，會產生錯誤。

## 13.4 DLA 的 I/O 格式

DLA 有裝置專屬的格式，且因向量寬度的位元組需求而對 layout 有限制。

- **輸入 tensor** 支援：`kDLA_LINEAR`（FP16、INT8）、`kDLA_HWC4`（FP16、INT8）、`kCHW16`（FP16）、`kCHW32`（INT8）。
- **輸出 tensor** 只支援：`kDLA_LINEAR`（FP16、INT8）、`kCHW16`（FP16）、`kCHW32`（INT8）。
- `kCHW16`、`kCHW32`：若 `C` 不是整數倍，必須補齊到下一個 32 位元組邊界。
- `kDLA_LINEAR`：沿 `W` 維度的 stride 必須補齊到 64 位元組；記憶體格式等同 C 陣列 `[N][C][H][roundUp(W, 64/elementSize)]`（`elementSize`：FP16 為 2、INT8 為 1），座標 `(n,c,h,w)` 對應下標 `[n][c][h][w]`。
- `kDLA_HWC4`：沿 `W` 維度的 stride 在 Xavier 須為 32 位元組的倍數，在 Orin 須為 64 位元組的倍數。
  - `C == 1`：TensorRT 對應到原生灰階影像格式。
  - `C == 3` 或 `C == 4`：對應到原生彩色影像格式；`C == 3` 時沿 `W` 的 stride 必須以元素為單位補到 4，補上的通道位於第 4 個索引。理論上補的值無所謂（DLA compiler 會把權重中的第 4 通道補 0），但保險作法是配置一個四通道、以零填滿的緩衝區，只填入三個有效通道。
  - `C` 為 `{1,3,4}` 時補齊後的 `C'` 為 `{1,4,4}`，記憶體 layout 等同 C 陣列 `[N][H][roundUp(W, 32/C'/elementSize)][C']`，座標 `(n,c,h,w)` 對應下標 `[n][h][w][c]`。
- 以 `kDLA_HWC4` 作為 DLA 輸入格式的要求：`C` 必須是 `1`、`3` 或 `4`；第一層必須是 convolution；convolution 參數必須符合 DLA 要求（見 13.2）。
- 啟用 GPU fallback 時，TensorRT 可能插入 reformat layer 以滿足 DLA 需求；否則輸入輸出格式必須與 DLA 相容。任何情況下，TensorRT 預期的資料 stride 都可用 `IExecutionContext::getStrides` 查詢。

## 13.5 DLA Standalone 模式

若需在 TensorRT 之外執行推論，可用 `EngineCapability::kDLA_STANDALONE` 產生 DLA loadable（而非 TensorRT engine），再搭配 cuDLA API 之類使用。

### 13.5.1 用 C++ 建構 DLA Loadable

```cpp
// 1. 設定預設裝置類型與 engine 能力為 DLA standalone 模式
builderConfig->setDefaultDeviceType(DeviceType::kDLA);
builderConfig->setEngineCapability(EngineCapability::kDLA_STANDALONE);

// 2. 指定 FP16、INT8 或兩者
builderConfig->setFlag(BuilderFlag::kFP16);

// 3. standalone 模式不允許 reformat，因此必須設定 kDIRECT_IO
builderConfig->setFlag(BuilderFlag::kDIRECT_IO);

// 4. 必須把 I/O tensor 的允許格式設成 DLA 支援的一種或多種
// 5. 最後照一般方式建構
```

#### 13.5.1.1 用 `trtexec` 產生 DLA Loadable

- 同時指定 `--useDLACore` 與 `--safe`，builder 的能力就會設為 `EngineCapability::kDLA_STANDALONE`；再以 `--inputIOFormats` 與 `--outputIOFormats` 限制 I/O 資料型別與記憶體 layout，並用 `--saveEngine` 將 loadable 存檔。

```bash
./trtexec --onnx=model.onnx --saveEngine=model_loadable.bin --useDLACore=0 --fp16 \
          --inputIOFormats=fp16:chw16 --outputIOFormats=fp16:chw16 --skipInference --safe
```

## 13.6 自訂 DLA 記憶體池

可用 `IBuilderConfig::setMemoryPoolLimit`（C++）或 `IBuilderConfig.set_memory_pool_limit`（Python）自訂網路中每個 DLA 子網路的記憶體池大小。有三種 DLA 記憶體池（詳見 `MemoryPoolType`）：

| 記憶體池 | 說明 |
|----------|------|
| Managed SRAM | 行為類似快取，較大的值可能改善效能；沒有可用 managed SRAM 時 DLA 仍可退回使用 local DRAM 執行；Orin 每個 DLA core 有 1 MiB 專用 SRAM，Xavier 則是 4 MiB SRAM 由包含 2 個 DLA core 在內的多個 core 共用 |
| Local DRAM | 存放 DLA 子網路中的中間 tensor；較大的值可能讓更大的子網路卸載到 DLA |
| Global DRAM | 存放 DLA 子網路的權重；較大的值可能讓更大的子網路卸載到 DLA |

- 每個子網路實際需要的記憶體可能小於池大小，此時只會配置較小的量；池大小只是上限。
- 所有 DLA 記憶體池的大小都必須是 2 的次方，最小 4 KiB，違反會造成 DLA loadable 編譯失敗。
- 多個子網路時，池大小是**每個 DLA 子網路**的上限，而非整個網路；因此要掌握總資源耗用。尤其網路總計最多可消耗池大小兩倍的 managed SRAM。
- 預設 managed SRAM 池大小：Orin 為 0.5 MiB，Xavier 為 1 MiB。Orin 有嚴格的每 core 上限，Xavier 有一些彈性；Orin 的預設值保證任何情況下 engine 的 managed SRAM 總用量都低於硬體上限，但若 engine 只有單一 DLA 子網路，就只用到硬體上限的一半，把池大小調到 1 MiB 可能提升效能。

### 13.6.1 判斷 DLA 記憶體池用量

- 成功把網路編譯成 loadable 後，builder 會回報成功編譯成 loadable 的子網路候選數量，以及這些 loadable 各記憶體池的總使用量。
- 因記憶體不足而失敗的子網路候選，會輸出訊息指出哪個記憶體池不足；在 verbose 記錄中，builder 也會回報各 loadable 的記憶體池需求。

## 13.7 DLA 上的稀疏性（Sparsity）

NVIDIA Orin 平台的 DLA 支援**結構化稀疏（Structured Sparsity, SS）**，可降低延遲並提高生產環境的吞吐量。

### 13.7.1 結構化稀疏

- SS 加速沿 C 維度的 **2:4 稀疏模式**：每連續四個值中，沿 C 維度必須有兩個值為零。一般而言，SS 對運算受限（math-bound）、通道維度為 128 倍數的 INT8 convolution 最有幫助。
- **需求**：僅適用於非 NHWC 格式的 INT8 convolution；通道數必須大於 64。
- **限制**：只有量化後 INT8 權重不超過 256K 的 convolution 能受益（實務上可能更嚴格）；本版本中，只有 `K % 64` 屬於 `{0, 1, 2, 4, 8, 16, 32}` 的 convolution 能受益（`K` 為 kernel 數，即輸出通道數）。
- 一般稀疏性請見 [[TRT1050-DG-Ch06-AdvancedTopics]]。

---
上一篇：[[TRT1050-DG-Ch12-WorkingWithConditionals]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch14-PerformanceBestPractices]]
