---
title: TensorRT 10.5.0 Developer Guide Ch06 - Advanced Topics
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#advanced
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 6 章：版本與硬體相容、Refit 與 weight-stripping、演算法選擇、精度控制、I/O 格式、稀疏、Engine Inspector、權重串流等進階主題。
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

# 6. Advanced Topics

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#advanced>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

進階主題：版本與硬體相容、相容性檢查、Refit（更新權重）與 weight-stripping、以及後續各節（詳見下方章節）。

## 6.1 Version Compatibility（版本相容）

- 預設 engine 只與「建置它的 TensorRT 版本」相容；用適當的建置設定可建出與較新版本相容的 engine。TensorRT 8 建的 engine 可用於 TensorRT 9、10 的 runtime，**反向不行**。
- 從 8.6 起支援：plan 須由 8.6 以上版本建置，runtime 也須 8.6 以上。
- 使用時，engine 在 runtime 可用的 API 是「建置版本 API」與「執行版本 API」的交集。TensorRT 只在 major 版本邊界移除 API，所以同一 major 內不成問題；但要在 TensorRT 10 用 8 或 9 的 engine，必須先遷離已移除的 API，並建議避開棄用 API。
- 若網路由 TensorRT 8 或 9 建立，必須有 `kEXPLICIT_BATCH`；TensorRT 10 預設且無法關閉 explicit batch。

建議的建置方式：

```cpp
// C++：開啟版本相容旗標後建置
builderConfig.setFlag(BuilderFlag::kVERSION_COMPATIBLE);
IHostMemory* plan = builder->buildSerializedNetwork(network, config);
```

```python
# Python
builder_config.set_flag(tensorrt.BuilderFlag.VERSION_COMPATIBLE)
plan = builder.build_serialized_network(network, config)
```

- 要求版本相容 engine，會把一份 lean runtime 複製進 plan。還原時 TensorRT 發現 plan 內含 runtime，就載入它來還原與執行 plan 其餘部分。因為這會在擁有者程序內載入並執行 plan 中的程式碼，**只應還原可信任的 plan**，並明確告知 TensorRT：

```cpp
runtime->setEngineHostCodeAllowed(true);        // C++
```

```python
runtime.engine_host_code_allowed = True         # Python
```

- 把 plugin 打包進 plan 時也需要這個信任旗標（見 Plugin Shared Libraries）。

### 6.1.1 手動載入 runtime

- 上述作法每個 plan 都帶一份 runtime，模型很多時負擔大。替代方案：建置時再加一個旗標排除 lean runtime，由應用程式自己管理 runtime 載入。

```cpp
builderConfig.setFlag(BuilderFlag::kVERSION_COMPATIBLE);
builderConfig.setFlag(BuilderFlag::kEXCLUDE_LEAN_RUNTIME);   // plan 內不含 lean runtime
IHostMemory* plan = builder->buildSerializedNetwork(network, config);
```

- 執行時需要能取得「建置版本」的 lean runtime。例如 plan 用 TensorRT 8.6 建，應用程式連結 TensorRT 10：

```cpp
IRuntime* v10Runtime = createInferRuntime(logger);
IRuntime* v8ShimRuntime = v10Runtime->loadRuntime(v8RuntimePath);   // 載入 8.6 的 lean runtime
engine = v8ShimRuntime->deserializeCudaEngine(v8plan);
```

```python
v10_runtime = tensorrt.Runtime(logger)
v8_shim_runtime = v10_runtime.load_runtime(v8_runtime_path)
engine = v8_shim_runtime.deserialize_cuda_engine(v8_plan)
```

- runtime 會把 TensorRT 10 的 API 呼叫翻譯給 8.6 runtime，檢查該呼叫是否支援並做必要的參數重新對應。

### 6.1.2 從儲存裝置載入

- 多數作業系統可直接從記憶體載入共享 runtime 函式庫；但 Linux kernel 3.17 之前需要暫存目錄，可用 `IRuntime::setTempfileControlFlags` 與 `IRuntime::setTemporaryDirectory` 控制。

### 6.1.3 搭配 ONNX parser

- 由 ONNX parser 產生的 network 要建版本相容 engine 時，必須指定 parser 使用原生的 `InstanceNormalization` 實作，而不是 plugin 版：

```cpp
auto* parser = nvonnxparser::createParser(network, logger);
parser->setFlag(nvonnxparser::OnnxParserFlag::kNATIVE_INSTANCENORM);
```

```python
parser = trt.OnnxParser(network, logger)
parser.set_flag(trt.OnnxParserFlag.NATIVE_INSTANCENORM)
```

- parser 可能還需要 plugin 才能完整實作網路中的 ONNX 運算子；建版本相容 engine 時，部分 plugin 需隨 engine 序列化，或由外部提供並明確載入。可用 `IParser::getUsedVCPluginLibraries` 查詢解析後的網路需要哪些 plugin 函式庫：

```cpp
parser->parseFromFile(filename, static_cast<int>(ILogger::Severity::kINFO));
int64_t nbPluginLibs;
char const* const* pluginLibs = parser->getUsedVCPluginLibraries(nbPluginLibs);
```

```python
status = parser.parse_from_file(filename)
plugin_libs = parser.get_used_vc_plugin_libraries()
```

- 取得清單後如何序列化或外部打包，請看 Plugin Shared Libraries。

## 6.2 Hardware Compatibility（硬體相容）

- 預設 engine 只與「建置它的裝置類型」相容；用建置設定可建出相容其他裝置的 engine。目前**僅支援 Ampere 以後的架構**，且 NVIDIA DRIVE OS 與 JetPack 不支援。
- 例如建出相容所有 Ampere 及更新架構的 engine：

```cpp
config->setHardwareCompatibilityLevel(nvinfer1::HardwareCompatibilityLevel::kAMPERE_PLUS);
```

- 此模式下 TensorRT 會排除不具硬體相容性的 tactic（如使用特定架構指令、或需要比某些裝置更多 shared memory 的），所以吞吐量可能較低、延遲較高，影響程度取決於網路架構與輸入大小。

## 6.3 相容性檢查

- plan 會記錄建立它的函式庫 major、minor、patch、build 版本，與還原時的 runtime 不符就還原失敗；使用版本相容時由 lean runtime 做檢查，而預設 lean runtime 內含於 plan，必定符合。
- plan 也記錄 compute capability（major、minor），與載入的 GPU 不符就還原失敗，確保 build 階段選的 kernel 存在且能執行；使用硬體相容時放寬檢查，`kAMPERE_PLUS` 只確認 compute capability ≥ 8.0。
- 另外檢查下列屬性，不符時發出警告（硬體相容模式除外）：global memory 匯流排寬度、L2 cache 大小、每個 block 與 multiprocessor 的最大 shared memory、texture 對齊需求、multiprocessor 數量、GPU 是整合式或獨立式。
- 序列化與執行系統的 GPU 時脈不同時，序列化端選的 tactic 對執行端可能不是最佳，會有些效能損失。
- 無法替每種 GPU 各建 engine 時，可挑幾張 GPU 來建，在同架構的其他 GPU 上執行。例如 RTX 40xx 系列：用 RTX 4090 與 RTX 4070 各建一個，執行時 4090 的 engine 可用在 4080，4070 的 engine 用在更小的 GPU；多數情況可正常運作，效能只比同 GPU 建的 engine 略降。
- 但若 engine 需要大量裝置記憶體，而還原時可用記憶體比建置時少，還原可能失敗；建議在較小的 GPU 上建置，或在較大的裝置上限制運算資源（見 Limiting Compute Resources）。
- safety runtime 在某些情況下可還原 TensorRT 版本不完全相符的 engine，見 NVIDIA DRIVE OS 6.0 Developer Guide。

## 6.4 Refitting an Engine（更新權重）

- 可在不重建 engine 的情況下用新權重 refit，但**建置時就必須指定**：

```cpp
config->setFlag(BuilderFlag::kREFIT);                    // 允許之後 refit
builder->buildSerializedNetwork(network, config);

// 之後：建立 Refitter
ICudaEngine* engine = ...;
IRefitter* refitter = createInferRefitter(*engine, gLogger);

// 以權重名稱更新（新權重的元素數必須與建置時相同）
Weights newWeights = ...;
refitter->setNamedWeights("Conv Layer Kernel Weight", newWeights);
```

- `setNamedWeights` 出錯（例如名稱錯誤、元素數改變）會回傳 false。權重名稱可在建置時用 `INetworkDefinition::setWeightsName()` 指定（ONNX parser 用它對應 ONNX 模型中的名稱）；否則 TensorRT 依相關 layer 名稱與權重角色自行命名。
- 也可傳入 GPU 上的權重：`refitter->setNamedWeights(name, w, TensorLocation::kDEVICE)`。
- 因為最佳化方式，改了某些權重可能也得提供其他權重。通常呼叫兩次 `IRefitter::getMissingWeights`：第一次取得需要補的數量，第二次取得名稱：

```cpp
int32_t const n = refitter->getMissingWeights(0, nullptr);        // 第一次：取得數量
std::vector<const char*> weightsNames(n);
refitter->getMissingWeights(n, weightsNames.data());              // 第二次：取得名稱
for (int32_t i = 0; i < n; ++i)                                    // 順序不拘，逐一補上
    refitter->setNamedWeights(weightsNames[i], Weights{...});
bool success = refitter->refitCudaEngine();                        // 套用；失敗時查看 log
```

- 回傳的缺漏清單是完整的（只補這些就夠）。也有非同步版本 `refitCudaEngineAsync`（可傳 stream）。
- 可直接更新權重記憶體後再次呼叫 refit；若指標要換，再呼叫 `setNamedWeights` 覆蓋；`unsetNamedWeights` 可取消先前設定，之後即可安全釋放該權重。完成後 `delete refitter`。
- refit 後的 engine 行為就像用新權重建出來的，先前建立的 execution context 可繼續使用。`refitter->getAllWeights(...)` 可列出所有可 refit 的權重。

### 6.4.1 Weight-Stripping（剝除權重）

- 啟用 refit 時所有常數權重都可更新，但有代價：refit 本身的成本，以及因無法常數摺疊而可能錯失部分最佳化。
- 若建置時就知道之後要用的權重（例如 TensorRT 只是執行 ONNX 模型的多個後端之一，想避免 plan 內再多一份權重），可用 weight-stripping：只對「不影響最佳化」的常數權重啟用 refit，並從序列化 engine 中省略它們，得到很小的 plan 檔，執行時再用 ONNX 模型的權重 refit，效能與不可 refit 的 engine 相同。
- `trtexec` 提供 `--stripWeights` 旗標（見 [[trtexec_help]]）。

步驟：

1. 設定建置旗標：`kSTRIP_PLAN` 搭配 `kREFIT` 或 `kREFIT_IDENTICAL`（預設為後者）。`kREFIT_IDENTICAL` 讓 builder 假設之後 refit 的權重與建置時相同；`kSTRIP_PLAN` 剝除可 refit 的權重以縮小 plan。

```cpp
config->setFlag(BuilderFlag::kSTRIP_PLAN);
config->setFlag(BuilderFlag::kREFIT_IDENTICAL);
builder->buildSerializedNetwork(network, config);
```

```python
config.flags |= 1 << int(trt.BuilderFlag.STRIP_PLAN)
config.flags |= 1 << int(trt.BuilderFlag.REFIT_IDENTICAL)
```

2. 建好後存檔並發布給安裝端。
3. 客戶端第一次啟動時更新 engine 內所有權重；因為權重全被剝除，用 `getAllWeights`（Python：`refitter.get_all()`）取得清單。
4. 逐一更新：`refitter->setNamedWeights(name, Weights{...})`。
5. 存成完整的 engine plan，之後應用程式就用它做推論：

```cpp
auto serializationConfig = SampleUniquePtr<nvinfer1::ISerializationConfig>(cudaEngine->createSerializationConfig());
auto serializationFlag = serializationConfig->getFlags();
serializationFlag &= ~(1 << static_cast<uint32_t>(nvinfer1::SerializationFlag::kEXCLUDE_WEIGHTS));  // 取消「排除權重」
serializationConfig->setFlags(serializationFlag);
auto hostMemory = SampleUniquePtr<nvinfer1::IHostMemory>(cudaEngine->serializeWithConfig(*serializationConfig));
```

### 6.4.2 直接用 ONNX 對剝除權重的 engine 做 refit

- 由 ONNX 模型建出的 weight-stripped engine，可用 ONNX parser 函式庫的 `IParserRefitter` 自動 refit：
  1. 建立 `IRefitter`（C++ `createInferRefitter(*engine, gLogger)`；Python `trt.Refitter(engine, TRT_LOGGER)`）。
  2. 建立 `IParserRefitter`（C++ `createParserRefitter(*refitter, gLogger)`；Python `trt.OnnxParserRefitter(refitter, TRT_LOGGER)`）。
  3. 呼叫 `refitFromFile("path_to_onnx_model")`；ONNX 模型必須與建 weight-stripped engine 時完全相同，所有被剝除的權重都找到才回傳 true。
  4. 呼叫 `refitter->refitCudaEngine()`（Python `refit_cuda_engine()`）完成 refit。

### 6.4.3 搭配 lean runtime

- lean runtime 約 40 MiB，與版本相容 engine 用的是同一個。若目標機器上已有權重，軟體發行者只需發佈「無權重 engine + 40 MiB lean runtime」，進一步縮小套件。
- 建議建置方式：同時設定 `kVERSION_COMPATIBLE`、`kEXCLUDE_LEAN_RUNTIME`、`kSTRIP_PLAN`；載入時指定共享 lean runtime 函式庫的完整路徑：`runtime->loadRuntime("your_lean_runtime_full_path")`（Python：`runtime.load_runtime(...)`）。

### 6.4.4 Fine-Grained Refit（細粒度 refit）

- 用 `kREFIT` 時所有權重都標為可 refit，在分不清可訓練與不可訓練權重時方便，但會破壞部分最佳化：例如 GELU 的係數原本能全部編進單一 CUDA kernel，若全標為可 refit，就可能無法把 Conv-GELU 融合成一個 kernel。
- 細粒度 refit API 可精準指定哪些權重可 refit：

```cpp
network->setWeightsName(Weights(weights), "conv1_filter");   // 先命名
network->markWeightsRefittable("conv1_filter");              // 標為可 refit
assert(network->areWeightsMarkedRefittable("conv1_filter"));
config->setFlag(BuilderFlag::kREFIT_INDIVIDUAL);             // 以「個別」模式建置
builder->buildSerializedNetwork(network, config);
```

```python
network.set_weights_name(conv_filter, "conv1_filter")
network.mark_weights_refittable("conv1_filter")
config.set_flag(trt.BuilderFlag.REFIT_INDIVIDUAL)
```

- 其餘 refit 流程與全部權重 refit 相同。

### 6.4.5 細粒度 refit 搭配剝除權重

- 標記好可 refit 的權重後，同時啟用 `kSTRIP_PLAN` 與 `kREFIT_INDIVIDUAL` 兩個旗標即可。

## 6.5 Algorithm Selection 與可重現的建置

- TensorRT optimizer 預設選擇「全域執行時間最短」的演算法：對各實作計時，有時計時相近，系統雜訊就決定某次 build 選到哪一個。不同實作的浮點累加順序通常不同，甚至演算法或精度也不同，所以多次 build 通常不會得到位元層級完全一致的結果。
- 若需要決定性 build，或重現先前的演算法選擇，可實作 `IAlgorithmSelector` 並用 `setAlgorithmSelector` 附加到 builder config：
  - `selectAlgorithms` 收到 `AlgorithmContext`（某 layer 的演算法需求）與符合需求的 `Algorithm` 集合，回傳 TensorRT 應考慮的演算法集合；builder 再從中選出使整個網路執行時間最短的。
  - 若沒回傳任何選項且未設 `BuilderFlag::kREJECT_EMPTY_ALGORITHMS`，TensorRT 視為該 layer 可用任何演算法；設了該旗標則回傳空清單會報錯。
  - 網路針對某 profile 最佳化完成後，TensorRT 會呼叫 `reportAlgorithms`，可用來記錄每層最終的選擇。
- 要決定性 build：`selectAlgorithms` 只回傳單一選項。要重播先前的選擇：用 `reportAlgorithms` 記錄，再在 `selectAlgorithms` 回傳。範例見 `sampleAlgorithmSelector`。
- 注意：
  - 這裡的「layer」與 `INetworkDefinition` 的 `ILayer` 不同，因融合最佳化，可能對應多個網路 layer。
  - 在 `selectAlgorithms` 中挑最快的演算法，不一定讓整個網路最佳，因為可能增加格式轉換（reformat）成本。
  - TensorRT 判定該 layer 為 no-op 時，`IAlgorithm` 的計時為 `0`。
  - `reportAlgorithms` 不提供傳給 `selectAlgorithms` 的 `IAlgorithm` 的計時與 workspace 資訊。

## 6.6 從頭建立 network definition

- 不用 parser，也可以直接用 Network Definition API 建網路。前提：各 layer 的權重已在主機記憶體，建網路時傳給 TensorRT。
- 以下範例建一個簡單網路：Input、Convolution、Pooling、MatrixMultiply、Shuffle、Activation、SoftMax。各 layer 的規格見 NVIDIA TensorRT Operator’s Reference。

### 6.6.1 C++

權重先載入 `weightMap`（範例中的資料結構）；logger 用所有 C++ 範例共用的 `logger.cpp`，輔助類別在 `common.h`。流程如下（以 MNIST 為例）：

```cpp
// 1. 建 builder 與 network（explicit batch）
auto builder = SampleUniquePtr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(sample::gLogger.getTRTLogger()));
const auto explicitBatchFlag = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
auto network = SampleUniquePtr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(explicitBatchFlag));

// 2. 加入輸入：指定名稱、資料型別與完整維度（可有多個輸入，此例只有一個）
auto data = network->addInput(INPUT_BLOB_NAME, datatype, Dims4{1, 1, INPUT_H, INPUT_W});

// 3. 卷積：20 個 5x5 濾波器，並指定 filter 與 bias 權重（權重在主機記憶體）
auto conv1 = network->addConvolution(*data->getOutput(0), 20, DimsHW{5, 5},
                                     weightMap["conv1filter"], weightMap["conv1bias"]);
conv1->setStride(DimsHW{1, 1});

// 4. Max pooling：前一層的輸出當輸入
auto pool1 = network->addPooling(*conv1->getOutput(0), PoolingType::kMAX, DimsHW{2, 2});
pool1->setStride(DimsHW{2, 2});

// 5. Shuffle：把輸入 reshape 成 {batch, mmInputs}，準備矩陣乘法
int32_t const batch = input->getDimensions().d[0];
int32_t const mmInputs = input.getDimensions().d[1] * input.getDimensions().d[2] * input.getDimensions().d[3];
auto inputReshape = network->addShuffle(*input);
inputReshape->setReshapeDimensions(Dims{2, {batch, mmInputs}});

// 6. MatrixMultiply：模型匯出時給的是轉置權重，所以第二個運算元用 kTRANSPOSE
IConstantLayer* filterConst = network->addConstant(Dims{2, {nbOutputs, mmInputs}}, mWeightMap["ip1filter"]);
auto mm = network->addMatrixMultiply(*inputReshape->getOutput(0), MatrixOperation::kNONE,
                                     *filterConst->getOutput(0), MatrixOperation::kTRANSPOSE);

// 7. 加 bias（沿 batch 維度廣播）
auto biasConst = network->addConstant(Dims{2, {1, nbOutputs}}, mWeightMap["ip1bias"]);
auto biasAdd = network->addElementWise(*mm->getOutput(0), *biasConst->getOutput(0), ElementWiseOperation::kSUM);

// 8. ReLU 與 SoftMax
auto relu1 = network->addActivation(*ip1->getOutput(0), ActivationType::kRELU);
auto prob = network->addSoftMax(*relu1->getOutput(0));

// 9. 替輸出命名（推論時綁定記憶體用），並標為整個網路的輸出
prob->getOutput(0)->setName(OUTPUT_BLOB_NAME);
network->markOutput(*prob->getOutput(0));
```

- 傳給 layer 的權重都在主機記憶體；`kEXPLICIT_BATCH` 的意義見 Explicit vs Implicit Batch。
- 到此 MNIST 網路已建構完成；如何建 engine、做推論請看 [[TRT1050-DG-Ch03-TheCppAPI]]。

### 6.6.2 Python

對應範例 `network_api_pytorch_mnist`。權重來自 PyTorch 的 MNIST 模型，流程與 C++ 版本相同：

```python
class ModelData(object):             # 用輔助類別保存模型的中繼資料
    INPUT_NAME = "data"
    INPUT_SHAPE = (1, 1, 28, 28)
    OUTPUT_NAME = "prob"
    OUTPUT_SIZE = 10
    DTYPE = trt.float32

weights = mnist_model.get_weights()           # 從 PyTorch 模型取得權重

TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
builder = trt.Builder(TRT_LOGGER)
EXPLICIT_BATCH = 1 << (int)(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
network = builder.create_network(EXPLICIT_BATCH)

# 輸入 tensor：指定名稱、型別、形狀
input_tensor = network.add_input(name=ModelData.INPUT_NAME, dtype=ModelData.DTYPE, shape=ModelData.INPUT_SHAPE)

# 卷積：指定輸入、輸出 feature map 數、kernel 形狀、權重、bias 與 stride
conv1_w = weights["conv1.weight"].cpu().numpy()
conv1_b = weights["conv1.bias"].cpu().numpy()
conv1 = network.add_convolution_nd(input=input_tensor, num_output_maps=20, kernel_shape=(5, 5), kernel=conv1_w, bias=conv1_b)
conv1.stride_nd = (1, 1)

# 池化：輸入為上一層卷積的輸出
pool1 = network.add_pooling_nd(input=conv1.get_output(0), type=trt.PoolingType.MAX, window_size=(2, 2))
pool1.stride_nd = trt.Dims2(2, 2)

# 第二組卷積 + 池化
conv2 = network.add_convolution_nd(pool1.get_output(0), 50, (5, 5), conv2_w, conv2_b)
conv2.stride_nd = (1, 1)
pool2 = network.add_pooling_nd(conv2.get_output(0), trt.PoolingType.MAX, (2, 2))
pool2.stride_nd = trt.Dims2(2, 2)

# Shuffle：reshape 成 (batch, mm_inputs)，準備矩陣乘法
batch = input.shape[0]
mm_inputs = np.prod(input.shape[1:])
input_reshape = net.add_shuffle(input)
input_reshape.reshape_dims = trt.Dims2(batch, mm_inputs)

# MatrixMultiply：權重是轉置過的，所以第二個運算元用 TRANSPOSE
filter_const = net.add_constant(trt.Dims2(nbOutputs, k), weights["fc1.weight"].numpy())
mm = net.add_matrix_multiply(input_reshape.get_output(0), trt.MatrixOperation.NONE,
                             filter_const.get_output(0), trt.MatrixOperation.TRANSPOSE)

# bias（沿 batch 維度廣播）與 ReLU
bias_const = net.add_constant(trt.Dims2(1, nbOutputs), weights["fc1.bias"].numpy())
bias_add = net.add_elementwise(mm.get_output(0), bias_const.get_output(0), trt.ElementWiseOperation.SUM)
relu1 = network.add_activation(input=fc1.get_output(0), type=trt.ActivationType.RELU)

# 最後一層全連接，替輸出命名並標為網路輸出
fc2 = add_matmul_as_fc(network, relu1.get_output(0), ModelData.OUTPUT_SIZE, fc2_w, fc2_b)
fc2.get_output(0).name = ModelData.OUTPUT_NAME
network.mark_output(tensor=fc2.get_output(0))
```

## 6.7 Strongly Typed Networks（強型別網路）

- 預設 TensorRT 會自動調校 tensor 型別以產生最快的 engine；但當模型精度需要某層以較高精度執行、而 TensorRT 選了較低精度時，可能造成精度損失。
- 做法一：用 `ILayer::setPrecision` 與 `ILayer::setOutputType` 控制層的 I/O 型別（也就是執行精度），但很難判斷哪些 layer 需要高精度。
- 做法二：在模型本身指定低精度用法（例如自動混合精度訓練或量化感知訓練），讓 TensorRT 遵守；TensorRT 仍會自動調校資料排列（layout）以找出最佳 kernel 組合。
- 宣告為強型別後，TensorRT 依運算子型別規格推導每個中間與輸出 tensor 的型別，並在建 engine 時嚴格遵守。因為型別不再自動調校，建出的 engine 可能比「讓 TensorRT 自選型別」的慢，但評估的 kernel 較少，建置時間可能縮短。
- **強型別網路不支援 DLA。**

```cpp
IBuilder* builder = ...;
INetworkDefinition* network = builder->createNetworkV2(1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED));
```

```python
builder = trt.Builder(...)
builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
```

- 強型別網路中，不可使用 layer 的 `setPrecision`、`setOutputType`，也不可使用 builder 的 `kFP16`、`kBF16`、`kFP8`、`kINT8` 旗標；`kTF32` 允許，因為它控制的是 FP32 型別使用 TF32 Tensor Core 與否，而不是 TF32 資料型別。

## 6.8 弱型別網路中的降精度

### 6.8.1 網路層級的精度控制

- TensorRT 預設用 32 位元精度，也可用 16 位元與 8 位元量化浮點；較低精度用較少記憶體、運算更快。是否支援取決於硬體（見 Hardware and Precision），可查詢 builder：

```cpp
if (builder->platformHasFastFp16()) { … }
config->setFlag(BuilderFlag::kFP16);          // 允許選用較低精度實作
```

```python
if builder.platform_has_fp16: ...
config.set_flag(trt.BuilderFlag.FP16)
```

- 有三個精度旗標：FP16、INT8、TF32，可獨立啟用。若更高精度的 kernel 較快、或沒有低精度實作，TensorRT 仍會選高精度 kernel；選定精度後會自動轉換所需的權重。
- FP16 與 TF32 相對簡單，INT8 較複雜，請看 [[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]。
- 注意：即使啟用精度旗標，engine 的輸入輸出 binding 預設仍是 FP32；設定方式見 6.10 I/O Formats。

### 6.8.2 Layer 層級的精度控制

旗標是寬鬆、粗粒度的控制。若網路某部分需要較大動態範圍或對數值精度敏感，可限制單一 layer 的輸入輸出型別：

```cpp
layer->setPrecision(DataType::kFP16);                          // 指定偏好的輸入輸出型別
layer->setOutputType(out_tensor_index, DataType::kFLOAT);      // 另外指定某個輸出的偏好型別
```

```python
layer.precision = trt.fp16
layer.set_output_type(out_tensor_index, trt.fp32)
```

- 運算使用與輸入相同的浮點型別。多數實作輸入輸出型別相同；但 Convolution、Deconvolution、FullyConnected 支援「量化 INT8 輸入、未量化 FP16 或 FP32 輸出」，因為有時需要從量化輸入得到較高精度的輸出才能保住精度。
- 設定精度限制是提示 TensorRT 選擇輸入輸出符合偏好型別的 layer 實作，若前後層型別不符會插入 reformat；但前提是 builder config 也有啟用該精度。
- 預設只有在「能讓網路更快」時才選這種實作；若別的實作更快，會改用並發出警告。可用旗標改變行為：
  - `kPREFER_PRECISION_CONSTRAINTS`：優先遵守限制；若沒有符合限制的實作，發出警告並用最快的可用實作。
  - `kOBEY_PRECISION_CONSTRAINTS`：把上述警告改成錯誤。

```cpp
config->setFlag(BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
config->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
```

- 範例見 `sampleINT8API`。
- 精度限制是可選的：用 `layer->precisionIsSet()`（Python `layer.precision_is_set`）查詢是否有設定；沒設定時 `getPrecision()` 的回傳值沒有意義，輸出型別限制同理。若沒有用 `setPrecision` / `setOutputType` 設定任何限制，PREFER / OBEY 旗標會被忽略，layer 依 builder 允許的精度自行選擇。
- 注意 `ITensor::setType()` 除非用在網路輸入輸出 tensor，否則不會設定該 tensor 的精度限制；`layer->setOutputType()` 與 `layer->getOutput(i)->setType()` 也不同：前者是限制 TensorRT 選用實作的選用型別，後者指定網路輸入輸出的型別，若 tensor 不是網路輸入輸出則被忽略；兩者不同時 TensorRT 會插入 cast 讓兩者都成立。所以對產生網路輸出的 layer 呼叫 `setOutputType()` 時，通常也應設定對應網路輸出的型別使其一致。

### 6.8.3 TF32

- TensorRT 預設允許使用 TF32 Tensor Core。做內積（如卷積、矩陣乘法）時，TF32：把 FP32 被乘數捨入到 FP16 精度但保留 FP32 動態範圍 → 對捨入後的乘數計算精確乘積 → 以 FP32 累加。
- TF32 能加速 FP32 網路，通常不損失精度，對需要高動態範圍（HDR）權重或 activation 的模型比 FP16 穩健。
- 不保證一定用到 TF32 Tensor Core，也無法強制；TensorRT 隨時可退回 FP32，平台不支援時一定退回。要關閉可清除旗標：

```cpp
config->clearFlag(BuilderFlag::kTF32);
```

```python
config.clear_flag(trt.BuilderFlag.TF32)
```

- 建 engine 時設定環境變數 `NVIDIA_TF32_OVERRIDE=0`，即使設了 `kTF32` 也會停用 TF32；它會覆蓋 NVIDIA 函式庫的所有預設與程式設定，僅供除錯用，NVIDIA 函式庫以外的程式碼不應依它改變行為；`0` 以外的值保留供未來使用。
- 警告：執行 engine 時若把此環境變數設成不同的值，可能造成不可預期的精度與效能影響，執行時最好不要設定。
- 除非應用需要 TF32 的高動態範圍，否則 FP16 幾乎總是更快，是較好的選擇。

### 6.8.4 BF16

- Ampere 以後的架構支援 `bfloat16`，與其他精度一樣用 builder 旗標啟用：`config->setFlag(BuilderFlag::kBF16);`（Python：`config.set_flag(trt.BuilderFlag.BF16)`）。
- 並非所有 layer 都支援 bfloat16，詳見 TensorRT Operator 文件。

## 6.9 運算精度控制

有時除了設定運算子輸入輸出精度，還需要控制內部運算精度；TensorRT 預設依 layer 輸入型別與整體效能考量選擇。有兩種 layer 提供額外控制：

- `INormalizationLayer`：提供 `setPrecision` 控制累加精度。預設為避免溢位，即使在混合精度模式也一律以 FP32 累加，不受 builder 旗標影響；可用此方法改成 FP16 累加。
- `IMatrixMultiplyLayer`：預設依輸入型別與效能選累加精度，但保證累加型別的範圍至少與輸入型別一樣大。強型別模式下，要對 FP16 GEMM 強制 FP32 累加，可把輸入先 cast 成 FP32；TensorRT 會辨識此模式並把 cast 與 GEMM 融合，得到「FP16 輸入、FP32 累加」的單一 kernel。

## 6.10 I/O Formats（輸入輸出格式）

- TensorRT 內部用多種資料格式最佳化網路；為了讓 TensorRT 與使用者應用程式有效率地交換資料，這些底層格式會在網路 I/O 邊界（標為網路輸入輸出的 tensor、與 plugin 交換資料處）露出。其他 tensor 由 TensorRT 選最快的格式並可能插入 reformat。
- 可剖析各種 I/O 格式，搭配 TensorRT 前後運算最有效率的格式，組出最佳的資料管線。指定格式時以 bitmask 設定一或多個格式。
- 例：把輸入 tensor 格式設為 `kHWC8`（此格式只適用 `DataType::kHALF`，所以型別也要同步設定）：

```cpp
auto formats = 1U << TensorFormat::kHWC8;
network->getInput(0)->setAllowedFormats(formats);   // 允許的格式（bitmask）
network->getInput(0)->setType(DataType::kHALF);     // kHWC8 僅適用 FP16
```

```python
formats = 1 << int(tensorrt.TensorFormat.HWC8)
network.get_input(0).allowed_formats = formats
network.get_input(0).dtype = tensorrt.DataType.HALF
```

- 對非網路輸入輸出的 tensor 呼叫 `setAllowedFormats()` 或 `setType()` 沒有效果，會被忽略。
- 可用 builder 旗標 `DIRECT_IO` 避免在網路邊界插入 reformat，但通常**適得其反**：engine 可能比允許 reformat 時更慢（reformat 看似多餘，卻能讓最有效率的 kernel 彼此銜接）；若無法在不 reformat 的情況下建出 engine，建置會失敗，且可能只在部分目標平台發生。此旗標給想完全掌控邊界 reformat 的使用者，例如建出完全只在 DLA 上執行、不靠 GPU 做 reformat 的 engine。範例見 `sampleIOFormats`。

支援的格式（欄位為資料型別）：

| 格式 | kINT32 | kFLOAT | kHALF | kINT8 | kBOOL | kUINT8 | kINT64 |
|------|--------|--------|-------|-------|-------|--------|--------|
| kLINEAR | 僅 GPU | 支援 | 支援 | 支援 | 支援 | 支援 | 支援 |
| kCHW2 | — | — | 僅 GPU | — | — | — | — |
| kCHW4 | — | — | 支援 | 支援 | — | — | — |
| kHWC8 | — | — | 僅 GPU | — | — | — | — |
| kCHW16 | — | — | 支援 | — | — | — | — |
| kCHW32 | — | 僅 GPU | 僅 GPU | 支援 | — | — | — |
| kDHWC8 | — | — | 僅 GPU | — | — | — | — |
| kCDHW32 | — | — | 僅 GPU | 僅 GPU | — | — | — |
| kHWC | — | 僅 GPU | — | — | — | 支援 | 支援 |
| kDLA_LINEAR | — | — | 僅 DLA | 僅 DLA | — | — | — |
| kDLA_HWC4 | — | — | 僅 DLA | 僅 DLA | — | — | — |
| kHWC16 | — | — | 僅 Ampere 以後 GPU | — | — | — | — |
| kDHWC | — | 僅 GPU | — | — | — | — | — |

（「—」表示不適用。）

- 向量化格式的通道維度必須以零補齊到向量大小的倍數。例如輸入 binding 維度 `[16,3,224,224]`、`kHALF`、`kHWC8`，實際需要的 buffer 大小是 `16*8*224*224*sizeof(half)` bytes，即使 `engine->getBindingDimension()` 仍回傳 `[16,3,224,224]`；補齊部分（此例 C=3～7）必須填 0。記憶體排列方式見 Data Format Descriptions。

## 6.11 Explicit 與 Implicit Batch

- **Implicit batch**：每個 tensor 都有隱含的 batch 維度，其他維度長度必須固定。早期版本使用，現已棄用但為相容仍支援。
- **Explicit batch**：所有維度都明確且可為動態（長度可在執行時改變）。動態形狀、loop 等許多新功能只在此模式可用，ONNX parser 也必須使用它。
- 例：處理 N 張 H×W、3 通道 NCHW 影像，執行時輸入 tensor 為 [N,3,H,W]。explicit 模式的網路指定 [N,3,H,W]；implicit 模式只指定 [3,H,W]。
- implicit 模式無法表達「跨 batch」的運算，例如：沿 batch 維度做 reduce、reshape batch 維度、把 batch 維度與其他維度轉置。唯一例外是用 `ITensor::setBroadcastAcrossBatch`（網路輸入）或隱式廣播讓 tensor 跨整個 batch 廣播。
- explicit 模式沒有這些限制，batch 軸就是軸 0。更準確的說法是「batch oblivious」：TensorRT 除了特定運算要求外，不給最前面的軸特殊語意；甚至可以沒有 batch 維度（只處理單張影像），或有多個長度不相關的 batch 維度（如兩批資料的所有配對比較）。
- 建立 `INetworkDefinition` 時用旗標指定：

```cpp
INetworkDefinition* network = builder->createNetworkV2(1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));
// implicit batch：用 createNetwork()，或對 createNetworkV2 傳 0
```

```python
builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
# implicit batch：省略參數或傳 0
```

## 6.12 Sparsity（結構化稀疏）

- Ampere 以後的 GPU 支援結構化稀疏（2:4）：權重每 4 個元素的向量至少要有 2 個零，才能獲得更高推論效能。TensorRT 的要求：
  - **Convolution**：對 kernel 權重 `[K, C, R, S]`（`C % 4 == 0`），每個輸出通道、每個空間位置，每 4 個輸入通道至少有 2 個零。檢查演算法如下：

```python
hasSparseWeights = True
for k in range(0, K):
    for r in range(0, R):
        for s in range(0, S):
            for c_packed in range(0, C // 4):
                # 每組 4 個輸入通道中，非零元素不可超過 2 個
                if numpy.count_nonzero(weights[k, c_packed*4:(c_packed+1)*4, r, s]) > 2:
                    hasSparseWeights = False
```

  - **MatrixMultiply**（其中一個輸入由 Constant 產生）：沿歸約軸（`K`）每 4 個元素至少有 2 個零。
- 可用 Polygraphy（`polygraphy inspect sparsity`）檢查 ONNX 模型的權重是否符合 2:4 結構化稀疏。
- 啟用方式：builder config 設 `kSPARSE_WEIGHTS`，並確定啟用 `kFP16` 或 `kINT8`：

```cpp
config->setFlag(BuilderFlag::kSPARSE_WEIGHTS);
config->setFlag(BuilderFlag::kFP16);
config->setFlag(BuilderFlag::kINT8);
```

```python
config.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
config.set_flag(trt.BuilderFlag.FP16)
config.set_flag(trt.BuilderFlag.INT8)
```

- build 結束時，log 末尾會報告哪些 layer 的權重符合結構化稀疏要求、以及哪些 layer 選用了稀疏 tactic；有時稀疏 tactic 反而較慢，TensorRT 就會選一般 tactic。log 例：

```text
[I] [TRT] (Sparsity) Found 3 layer(s) eligible to use sparse tactics: conv1, conv2, conv3
[I] [TRT] (Sparsity) Chose 2 layer(s) using sparse tactics: conv2, conv3
```

- 強制 kernel 權重成為結構化稀疏可能損失精度，可用 PyTorch 的 Automatic Sparsity 工具微調以找回精度。用 `trtexec` 量測結構化稀疏效能請見 [[trtexec_help]]。

## 6.13 Empty Tensors（空 tensor）

- 只要有一個維度長度為零就是空 tensor。長度為零的維度通常不需特殊處理：規則若對任意正整數長度 L 成立，通常對 L=0 也成立。
  - 例：沿最後一軸串接 [x,y,z] 與 [x,y,w]，結果是 [x,y,z+w]，不論 x、y、z、w 是否為零。
  - 隱式廣播規則不變（只有長度為 1 的維度特殊）：[1,y,z] 與 [x,1,z] 用 `IElementWiseLayer` 相加得 [x,y,z]，不論 x、y、z 是否為零。
- engine 的 binding 若是空 tensor，仍需要非空的記憶體位址，且不同 tensor 應有不同位址（與 C++「每個物件位址唯一」一致，例如 `new float[0]` 回傳非空指標）。若記憶體配置器對零 bytes 可能回傳空指標，請改要求至少 1 byte。
- 各 layer 對空 tensor 的特殊處理見 Operator’s Reference。

## 6.14 重複使用輸入 buffer

- 可指定一個 CUDA event，在輸入 buffer 可被重複使用時發出信號，讓應用程式在目前推論尚未結束時，就能立刻平行地填入下一次推論的輸入：

```cpp
context->setInputConsumedEvent(&inputReady);
```

```python
context.set_input_consumed_event(inputReady)
```

## 6.15 Engine Inspector（引擎檢視器）

- `IEngineInspector` API 可檢視 engine 內部資訊：從還原後的 engine 呼叫 `createEngineInspector()` 建立，再用 `getLayerInformation()` 取得某層資訊、`getEngineInformation()` 取得整個 engine 資訊。

```cpp
auto inspector = std::unique_ptr<IEngineInspector>(engine->createEngineInspector());
inspector->setExecutionContext(context);   // 選用：搭配 context 可看特定形狀的資訊
std::cout << inspector->getLayerInformation(0, LayerInformationFormat::kJSON);   // 印出第 0 層資訊
std::cout << inspector->getEngineInformation(LayerInformationFormat::kJSON);     // 印出整個 engine 資訊
```

```python
inspector = engine.create_engine_inspector()
inspector.execution_context = context   # 選用
print(inspector.get_layer_information(0, LayerInformationFormat.JSON))
print(inspector.get_engine_information(LayerInformationFormat.JSON))
```

- 資訊詳細程度取決於建 engine 時 builder config 的 `ProfilingVerbosity`：預設 `kLAYER_NAMES_ONLY` 只印 layer 名稱；`kNONE` 什麼都不印；`kDETAILED` 印詳細資訊（layer 類型、輸入輸出名稱 / 維度 / 格式、參數如 kernel、padding、stride、權重型別與數量、activation、tactic 名稱等，以 JSON 輸出）。
- 若 engine 以動態形狀建置，資訊中的動態維度顯示為 `-1`，且不顯示 tensor 格式（因為這些欄位取決於推論時的實際形狀）。要看特定形狀的資訊：建立 `IExecutionContext`、設好所有輸入維度，再呼叫 `inspector->setExecutionContext(context)`。
- `trtexec` 提供 `--profilingVerbosity`、`--dumpLayerInfo`、`--exportLayerInfo` 旗標，可取得 engine 資訊（見 [[trtexec_help]]）。
- 目前只包含 binding 與 layer 資訊（含中間 tensor 的維度、精度、格式、tactic 索引、layer 類型與參數）；未來版本可能在輸出 JSON 增加新的鍵。部分子圖由尚未整合到 inspector 的新一代圖最佳化器處理，所以其中的 layer 資訊目前不會顯示。

## 6.16 Optimizer Callbacks（建置進度回呼）

- 可監看 TensorRT 建置進度（例如在互動式應用中提供使用者回饋）：實作 `IProgressMonitor` 介面並附加到 `IBuilderConfig`：

```cpp
builderConfig->setProgressMonitor(&monitor);
```

```python
config.progress_monitor = monitor      # 官方原文寫作 context.set_progress_monitor(monitor)；實際是設定在 builder config 上
```

- 最佳化分成階層式巢狀的多個階段（phase），每個階段含數個步驟（step）：階段開始時呼叫 `phaseStart()`（告知名稱與步驟數）、每步完成呼叫 `stepComplete()`、階段結束呼叫 `phaseFinish()`。
- 在 `stepComplete()` 回傳 false，可乾淨地提前終止建置。

## 6.17 Preview Features（預覽功能）

- 這組 API 是 `IBuilderConfig` 的擴充，讓新功能能逐步引入：選定的新功能先以預覽方式開放，讓使用者自行選擇啟用或停用；預覽狀態維持一到兩個 TensorRT 版本週期，之後若不是整合成正式功能，就是被捨棄。完全整合後就不能再由 preview API 控制。
- 以 32 位元 `PreviewFeature` 列舉定義，命名格式為 `<FEATURE_NAME>_XXYY`，`XX`、`YY` 是首次引入該功能的 TensorRT major、minor 版本（兩位數，不足補零）。
- 預覽功能的語意在版本間改變時，舊的會被棄用，修訂後的功能會有新的列舉值與名稱；棄用依棄用政策標示。
- C++ 見 `nvinfer1::PreviewFeature`、`IBuilderConfig::setPreviewFeature`、`getPreviewFeature`；Python 有對應的 `PreviewFeature` 列舉與 `set_preview_feature`、`get_preview_feature`。

## 6.18 Debug Tensors（除錯 tensor）

- 讓你在網路執行時檢視中間 tensor。與「把所有需要的 tensor 都標為輸出」相比：
  1. 全部標為輸出須事先提供記憶體存放；debug tensor 在不需要時可於執行期關閉。
  2. 關閉 debug tensor 時，對網路執行效能的影響降到最低。
  3. 迴圈（loop）內的 debug tensor，每次被寫入都會送出值。
- 使用步驟：
  1. 網路編譯前標記目標 tensor：`networkDefinition->markDebug(&tensor);`（Python `network.mark_debug(tensor)`）。
  2. 繼承 `IDebugListener`，實作處理 tensor 的虛擬函式（資料為線性格式）：

```cpp
virtual void processDebugTensor(
    void const* addr,        // buffer 指標
    TensorLocation location, // tensor 所在位置（主機 / 裝置）
    DataType type,           // 資料型別
    Dims const& shape,       // 形狀
    char const* name,        // tensor 名稱
    cudaStream_t stream) = 0;// CUDA stream
```

  3. 把 listener 附加到 `IExecutionContext`：`executionContext->setDebugListener(&debugListener);`。因為此函式在 `enqueue()` 期間執行，必須使用傳入的 stream 同步資料讀取，例如在該 stream 上呼叫裝置函式來處理或複製資料。
  4. 在 engine 執行前，設定感興趣 tensor 的除錯狀態：`executionContext->setDebugState(tensorName, flag);`（Python `set_debug_state`）。

## 6.19 Weight Streaming（權重串流）

- 把部分權重從裝置記憶體卸載到主機記憶體，網路執行時再依需要串流到裝置，可釋出裝置記憶體，以跑更大的模型或更大的 batch。
- 啟用：建 engine 時網路要用 `kSTRONGLY_TYPED`，並在 builder config 設 `kWEIGHT_STREAMING`：

```cpp
builder->createNetworkV2(1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED));
config->setFlag(BuilderFlag::kWEIGHT_STREAMING);
```

```python
builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
config.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)
```

- 執行時，還原會先配置一塊主機 buffer 存放所有權重，而不是直接上傳到裝置，可能拉高主機記憶體峰值；可用 `IStreamReader` 直接從 engine 檔還原，避免暫存 buffer，降低峰值。
- 還原後設定權重的裝置記憶體預算：`engine->setWeightStreamingBudgetV2(size)`（Python `engine.weight_streaming_budget_v2 = size`）。決定預算可參考的 API：
  - `getStreamableWeightsSize()`：可串流權重的總大小。
  - `getWeightStreamingScratchMemorySize()`：啟用串流時，一個 context 額外需要的暫存記憶體大小。
  - `getDeviceMemorySizeV2()`：一個 context 所需的暫存記憶體總量；若在 `setWeightStreamingBudgetV2()` 啟用串流之前呼叫，回傳值不含串流額外的暫存量（需另用 `getWeightStreamingScratchMemorySize()` 取得），之後呼叫則已包含。
- 還可結合目前的裝置可用記憶體、context 數量與其他配置需求。TensorRT 也能用 `getWeightStreamingAutomaticBudget()` 自動決定預算，但因不知道使用者的實際記憶體配置需求，結果可能不是最佳，甚至造成記憶體不足。
- 若設定的預算大於 `getStreamableWeightsSize()`，會被截到總大小，等於停用串流；可用 `getWeightStreamingBudgetV2()` 查詢目前預算；engine 沒有任何執行中的 context 時，可重新設定來調整。
- 設定預算後，TensorRT 會自動決定哪些權重留在裝置記憶體，以最大化運算與權重取得之間的重疊。

## 6.20 Cross-Platform Compatibility（跨平台相容）

- 預設 engine 只能在建置它的平台（作業系統與 CPU 架構）上執行；建置時設定後可相容其他平台。例如在 Linux x86_64 上建置，預期在 Windows x86_64 上執行：

```cpp
config->setRuntimePlatform(nvinfer1::RuntimePlatform::kWINDOWS_AMD64);
```

- 跨平台 engine 的效能可能與在目標平台原生建置的不同，且**無法在建置它的主機平台上執行**。
- 若跨平台 engine 還需要版本向前相容，必須設定 `kEXCLUDE_LEAN_RUNTIME` 排除目標平台的 lean runtime（見 6.1.1）。

---
上一篇：[[TRT1050-DG-Ch05-HowTensorRTWorks]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]
