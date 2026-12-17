---
title: TensorRT 10.5 範例解析 - trtexec
source: /opt/nvidia/TensorRT/samples/trtexec/trtexec.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT官方命令列工具trtexec原始碼解析，動態載入nvinfer/nvinfer_lean/nvinfer_dispatch三種執行期函式庫、建構/推論/效能分析完整流程
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - trtexec
  - CLI
  - Benchmark
  - DynamicLoading
---

# trtexec 原始碼解析

> 檔案：`trtexec.cpp`＋`README.md`。`trtexec` 是 TensorRT 官方提供的**命令列工具**，不需要撰寫任何程式碼即可對 ONNX 模型進行引擎建構、效能測試（benchmark）與序列化引擎檔案產生——本篇是 TensorRT 10.5 樣本中**唯一的命令列工具**（其餘皆為需要修改原始碼或重新編譯才能調整行為的 C++/Python 範例程式），其 `main()` 本身相對精簡，真正的建構/推論邏輯都委派給 `sampleEngines.h`/`sampleInference.h`/`sampleReporting.h` 等共用輔助模組（因篇幅限制，本篇聚焦 `trtexec.cpp` 自身的程式邏輯，不深入這些輔助模組的實作）。

## 一、兩大用途——效能測試與引擎檔案產生

```
**Benchmarking network** - ... test the performance of running inference on your network using TensorRT.
**Serialized engine generation** - ... pull it into another application that runs inference.
```
README 明確點出 `trtexec` 的兩個核心用途：(1) **效能基準測試**——對給定模型與精度組合快速測得延遲/吞吐量等效能數據，無需自行撰寫測試程式；(2) **產生序列化引擎檔案**——把 ONNX 模型預先編譯成 `.trt`/`.engine` 格式的引擎檔案，供其他應用程式載入使用（跳過每次啟動都要重新編譯的耗時建構階段）。這兩個用途涵蓋了多數開發流程中「快速驗證模型能否在 TensorRT 上運作、效能如何」與「產出可直接部署的引擎檔案」兩大階段性需求。

## 二、動態函式庫載入——`nvinfer`/`nvinfer_lean`/`nvinfer_dispatch` 三種執行期

```cpp
inline std::string const& getRuntimeLibraryName(RuntimeMode const mode)
{
    switch (mode)
    {
    case RuntimeMode::kFULL: return kNVINFER_LIBNAME;         // libnvinfer.so
    case RuntimeMode::kDISPATCH: return kNVINFER_DISPATCH_LIBNAME; // libnvinfer_dispatch.so
    case RuntimeMode::kLEAN: return kNVINFER_LEAN_LIBNAME;    // libnvinfer_lean.so
    }
}
```
`trtexec` 可以依 `--useRuntime` 選項動態載入三種不同的 TensorRT 執行期函式庫之一：
- **`kFULL`**（完整版，`libnvinfer.so`）：提供完整功能，包含建構引擎所需的所有 API。
- **`kLEAN`**（精簡版，`libnvinfer_lean.so`）：只提供**執行**既有引擎所需的最小 API 子集（不含建構器），用於部署端只需要跑引擎、不需要建構引擎的場景，函式庫體積更小。
- **`kDISPATCH`**（分派版，`libnvinfer_dispatch.so`）：一個更薄的轉接層，在執行期動態選擇並載入實際的 `lean` 函式庫版本，用於需要在執行期決定要用哪個 TensorRT 版本（版本相容性場景）的情境。

```cpp
bool initLibrary(LibraryPtr& libPtr, std::string const& libName, FetchPtrs fetchFunc)
{
    libPtr.reset(new DynamicLibrary{libName});
    fetchFunc(libPtr.get());
    ...
}
```
`initNvinfer()`/`initNvonnxparser()` 用 `DynamicLibrary`（封裝 `dlopen()`/`LoadLibrary()` 等平台相依的動態函式庫載入 API）在**執行期**（而非編譯期連結）載入對應的 `.so`/`.dll` 檔案，再透過 `symbolAddress<函式簽名>("符號名稱")` 查找函式庫中的 C 風格入口函式指標（如 `createInferRuntime_INTERNAL`）——這種**執行期動態載入而非編譯期靜態連結**的設計，讓同一個 `trtexec` 執行檔可以依命令列參數彈性選擇要使用哪一種 TensorRT 執行期函式庫，不需要為每種執行期重新編譯 `trtexec` 本身（`#if !TRT_STATIC`/`#else` 分支則是靜態連結組建模式下的簡化路徑，直接呼叫編譯期已連結的符號）。

## 三、外掛函式庫載入——標準外掛與使用者自訂外掛

```cpp
nvinferPluginLib = loadLibrary(kNVINFER_PLUGIN_LIBNAME);
auto pInitLibNvinferPlugins = nvinferPluginLib->symbolAddress<bool(void*, char const*)>("initLibNvInferPlugins");
pInitLibNvinferPlugins(&sample::gLogger.getTRTLogger(), "");
for (auto const& pluginPath : options.system.plugins)
{
    pluginLibs.emplace_back(loadLibrary(pluginPath));
}
```
與 [[TRT1050-SMP-09-OnnxMnistCoordConvAC]] 直接在程式碼中呼叫 `initLibNvInferPlugins()` 不同，`trtexec` 同樣用動態載入的方式呼叫這個初始化函式（因為 `trtexec` 本身也支援 `kLEAN`/`kDISPATCH` 執行期，不一定靜態連結了完整的外掛函式庫）；此外還支援透過 `--plugins` 命令列選項（`options.system.plugins`）動態載入**使用者自己撰寫的外掛函式庫**（`.so` 檔案），讓使用者不需修改 `trtexec` 原始碼就能測試含自訂外掛的模型——這對應 README 中「Profiling a custom layer」範例所述，需要先用 `REGISTER_TENSORRT_PLUGIN` 巨集註冊外掛創建器，再透過 `--plugins` 載入對應的函式庫。

## 四、主流程——建構環境與推論環境分離

```cpp
std::unique_ptr<BuildEnvironment> bEnv(new BuildEnvironment(...));
bool buildPass = getEngineBuildEnv(options.model, options.build, options.system, *bEnv, sample::gLogError);
...
if (options.build.skipInference) { ...; return sample::gLogger.reportPass(sampleTest); }

std::unique_ptr<InferenceEnvironment> iEnv(new InferenceEnvironment(*bEnv));
...
bEnv.reset();  // 釋放建構環境，只保留推論所需的引擎
...
runInference(options.inference, *iEnv, options.system.device, trace);
```
主流程清楚分成兩大階段：**建構階段**（`BuildEnvironment`，包含完整的網路定義、解析器狀態等建構期間才需要的資源）與**推論階段**（`InferenceEnvironment`，只需要已建構好的引擎與執行環境）。`--skipInference` 選項讓使用者可以只做建構（產生引擎檔案）而不實際執行推論測試——這正是 README Example 5（多串流吞吐量調校）中 `--saveEngine ... --skipInference` 的典型用法：先各自用不同精度/設定產生好引擎檔案，之後再分別載入（`--loadEngine`）測試不同串流數下的吞吐量，將「建構」與「測試」兩個耗時不同、迭代次數不同的階段解耦。`bEnv.reset()`——在進入推論階段前明確釋放建構環境，是典型的資源生命週期管理，避免建構階段用到的（可能很大的）暫存資源在推論測試期間繼續佔用記憶體。

## 五、效能剖析（Profiler）與時間追蹤（Trace）匯出

```cpp
bool const profilerEnabled = options.reporting.profile || !options.reporting.exportProfile.empty();
if (profilerEnabled && !options.inference.rerun) { iEnv->profiler.reset(new Profiler); ... }
...
printPerformanceReport(trace, options.reporting, options.inference, ...);
printOutput(options.reporting, *iEnv, options.inference.batch);
...
printPerformanceProfile(options.reporting, *iEnv);
```
對應 README Example 4（匯出時間追蹤）：`--exportTimes=trace.json` 把每次推論呼叫的詳細時間戳記匯出成 JSON，之後可用官方附帶的 `tracer.py`/`profiler.py` Python 腳本讀取並以圖表/統計方式呈現——程式碼中特別註解說明：**啟用逐層效能剖析（profiler）時，額外的同步化開銷會讓整體端到端（e2e）時間測量失真**，因此建議用 `--separateProfileRun` 把「量測逐層耗時」與「量測整體吞吐量」分成兩次獨立執行（`profilerEnabled && options.inference.rerun` 分支正是為此而設計：先完整跑一次拿到乾淨的整體效能數據，再開啟 profiler 重新跑一次專門收集逐層細節）——這是效能測試工具常見的取捨：剖析工具本身的開銷會干擾被測對象的真實效能表現，需要用分離的測量回合來避免互相污染。

## 六、`--stronglyTyped`——強型別網路建構模式

README Example 6 提到的 `NetworkDefinitionCreationFlag::kSTRONGLY_TYPED` 旗標：啟用後，網路中每個張量的資料型別完全由**輸入型別與運算子本身的型別規則**推導決定（而非像一般模式那樣可以透過 `--int8`/`--best` 等建構精度旗標讓建構器自由選擇每層精度）——這與本系列其他範例手動呼叫 `setType()`/`setAllowedFormats()`（[[TRT1050-SMP-05-IOFormats]]）精細控制精度的做法相對：強型別模式犧牲了建構器自動選擇混合精度的彈性，換取「網路的型別行為完全由模型定義本身決定、可預測、可重現」的保證，適合對數值行為一致性要求極高的場景。

## 七、與其他範例的關係

- `--useDLACore`/`--allowGPUFallback` 等 DLA 相關選項與本系列範例中的 `samplesCommon::enableDLA()`（見 [[TRT1050-SMP-08-OnnxMNIST]] 等）語意一致，只是 `trtexec` 透過命令列參數而非程式碼硬編碼控制。
- `--int8`/`--fp16`/`setAllDynamicRanges()` 概念對照 [[TRT1050-SMP-04-INT8API]] 的逐張量精細動態範圍設定 API——`trtexec` 的 `--int8` 若無提供校正資料，則採用隨機權重/統一動態範圍（README 特別註明 `trtexec` 本身不提供校正能力）。
- `--plugins` 載入自訂外掛的使用情境對照 [[TRT1050-SMP-07-NonZeroPlugin]] 的 `IPluginV3` 外掛實作與註冊流程。

## 相關筆記

- [[TRT1050-SMP-08-OnnxMNIST]]
- [[TRT1050-SMP-04-INT8API]]
- [[TRT1050-SMP-07-NonZeroPlugin]]
- [[TRT1050-SMP-05-IOFormats]]
