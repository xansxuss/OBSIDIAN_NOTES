---
title: TensorRT 10.5.0 Developer Guide Ch14 - Performance Best Practices
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#performance
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 14 章：trtexec 基準測試、效能量測與 profiling 工具、軟硬體環境、batching、multi-streaming、CUDA Graph 與 layer fusion。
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

# 14. Performance Best Practices

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#performance>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

說明如何用 `trtexec` 做效能基準測試、各種量測方法與工具（wall-clock、CUDA event、內建 profiler、Nsight Systems）、影響量測的軟硬體環境，以及提升 TensorRT 效能的一般策略（batching、multi-streaming、CUDA Graph、layer fusion）。

> 注意：官方存檔頁面的內容在 14.4.5.2「Types of Fusions」的 GELU 融合處中斷，後續小節在來源中不存在，本篇涵蓋至該處為止，完整內容請見官方頁面。

## 14.1 用 trtexec 做效能基準測試

- `trtexec` 是 TensorRT 效能基準測試用的命令列工具。TensorRT NGC container 內位於 `/opt/tensorrt/bin/trtexec`；手動安裝 TensorRT 時它是安裝內容之一；也可由 TensorRT OSS repository 自行編譯。詳細旗標見 [[trtexec_help]]。

### 14.1.1 以 ONNX 檔案做基準測試

範例：以 ONNX model zoo 的 ResNet-50 v1，量測 batch size 4：

```bash
trtexec --onnx=resnet50-v1-12.onnx --shapes=data:4x3x224x224 --fp16 --noDataTransfers --useCudaGraph --useSpinWait
```

- `--onnx`：ONNX 檔案路徑；`--shapes`：輸入 tensor 形狀，格式為 `name1:shape1,name2:shape2,...`；`--fp16`：啟用 FP16 tactic；其餘旗標用來讓效能結果更穩定。
- 不知道輸入 tensor 名稱與形狀時，可用 Netron 視覺化 ONNX 模型，或用 Polygraphy 檢視：`polygraphy inspect model resnet50-v1-12.onnx`，輸出會顯示例如輸入 `data` 形狀 `('N', 3, 224, 224)`（`'N'` 表示該維度可為動態），因此 batch size 4 的旗標為 `--shapes=data:4x3x224x224`。
- 執行後 `trtexec` 會解析 ONNX、建構 plan 檔、量測效能並印出摘要。最重要的兩項是 **Throughput** 與 median **Latency**。範例結果：吞吐量 507 inferences/s（batch 4，等於 2028 張影像/秒）、median latency 1.969 ms。
- Throughput 與 Latency 的意義見 14.2；其他旗標與指標見 trtexec 章節。

### 14.1.2 ONNX + 量化

- 要獲得量化的額外效能，必須在 ONNX 模型中插入 Quantize/Dequantize 運算，告訴 TensorRT 在何處量化 / 反量化以及使用的 scale。官方建議的 ONNX 量化工具是 `ModelOptimizer` 套件：

```bash
pip3 install --no-cache-dir --extra-index-url https://pypi.nvidia.com nvidia-modelopt

python3 -m modelopt.onnx.quantization --onnx_path resnet50-v1-12.onnx --quantize_mode int8 \
        --output_path resnet50-v1-12-quantized.onnx
```

- 它載入原始 ONNX、以隨機資料做校正、在圖中插入 Q/DQ 運算，再存成新的 ONNX。再用 `trtexec` 量測：

```bash
trtexec --onnx=resnet50-v1-12-quantized.onnx --shapes=data:4x3x224x224 --stronglyTyped --noDataTransfers --useCudaGraph --useSpinWait
```

- 這裡以 `--stronglyTyped` 取代 `--fp16`，要求 TensorRT 嚴格遵循量化 ONNX 模型中的資料型別（包含所有 INT8 Q/DQ 運算）。範例結果：吞吐量 811 inferences/s、median latency 1.23 ms，吞吐量比前一節 FP16 結果提升 60%。（量化背景見 [[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]。）

### 14.1.3 逐層執行時間與 layer 資訊

```bash
trtexec --onnx=resnet50-v1-12-quantized.onnx --shapes=data:4x3x224x224 --stronglyTyped --noDataTransfers \
        --useCudaGraph --useSpinWait --profilingVerbosity=detailed --dumpLayerInfo --dumpProfile --separateProfileRun
```

- `--profilingVerbosity=detailed`：擷取詳細的 layer 資訊；`--dumpLayerInfo`：在 log 顯示逐層資訊；`--dumpProfile --separateProfileRun`：在 log 顯示逐層執行時間。
- layer 資訊包含 layer 名稱、輸入輸出 tensor 名稱、形狀、資料型別、卷積參數、tactic 名稱與 metadata；`Metadata` 欄位顯示該 layer 對應哪些 ONNX 運算——因為 TensorRT 有圖融合最佳化，一個 engine layer 可能對應原模型多個 ONNX 運算。
- 逐層執行時間表有 `Time(ms)`、`Avg.(ms)`、`Median(ms)`、`Time(%)`、`Layer` 欄位，可找出佔端到端延遲最大比例的 layer（效能瓶頸）。表中的 `Total` 是逐層延遲的加總，因量測逐層延遲的額外負擔，通常略大於端到端延遲（例：Total median 1.4162 ms，端到端 1.23 ms）。

### 14.1.4 以 TensorRT plan 檔做基準測試

若用 TensorRT API 建構 `INetworkDefinition` 並在獨立腳本中建 plan 檔，仍可用 `trtexec` 量測：

```bash
trtexec --loadEngine=resnet50-v1-12-quantized.plan --shapes=data:4x3x224x224 --noDataTransfers --useCudaGraph --useSpinWait
```

### 14.1.5 執行時間與迭代次數

- 預設 `trtexec` 暖機至少 200 ms，並執行推論至少 10 次迭代或至少 3 秒（取較長者）。可用 `--warmUp=500`、`--iterations=100`、`--duration=60` 調整（暖機至少 500 ms，至少 100 次迭代或至少 60 秒，取較長者）。

## 14.2 進階效能量測技巧

最佳化之前必須先決定要量測什麼；沒有量測就無法可靠地進步，也無法判斷是否成功。

- **延遲（Latency）**：從輸入送進網路到輸出可用所經過的時間（單次推論），愈低愈好。某些應用中低延遲是關鍵的安全需求，某些應用中則直接影響使用者看到的服務品質。
- **吞吐量（Throughput）**：固定時間內能完成多少次推論，愈高愈好，代表固定運算資源被更有效率地利用；批次處理的總時間由吞吐量決定。也可固定最大延遲，量測該延遲下的吞吐量，作為使用者體驗與系統效率之間合理的折衷。
- 量測前必須選定計時起迄點；許多應用有處理管線，整條管線的延遲與吞吐量可衡量整體系統效能，但前後處理高度依應用而定，本節只考慮網路推論本身。

### 14.2.1 Wall-clock 計時

- 可用來量測應用程式整體的吞吐量與延遲，並把推論時間放在較大系統的脈絡中。C++11 的 `<chrono>` 提供高精度計時器：

```cpp
#include <chrono>
auto startTime = std::chrono::high_resolution_clock::now();
context->enqueueV3(stream);
cudaStreamSynchronize(stream);   // 推論是非同步的，必須明確同步
auto endTime = std::chrono::high_resolution_clock::now();
float totalTime = std::chrono::duration<float, std::milli>(endTime - startTime).count();
```

```python
import time
from cuda import cudart
err, stream = cudart.cudaStreamCreate()
start_time = time.time()
context.execute_async_v3(stream)
cudart.cudaStreamSynchronize(stream)
total_time = time.time() - start_time
```

- 若裝置上同一時間只有一個推論，這是簡單的計時方式；推論通常是非同步的，務必加入明確的 CUDA stream 或 device 同步以等待結果。

### 14.2.2 CUDA Event

- 只在 host 端計時的問題：需要 host/device 同步；最佳化過的應用可能有許多推論在 device 上並行、資料搬移重疊；同步也會為計時增加雜訊。
- CUDA Event API 可在 CUDA stream 中放入事件，GPU 遇到時會打上時間戳記，時間戳記的差即為各運算花費的時間：

```cpp
cudaEvent_t start, end;
cudaEventCreate(&start);
cudaEventCreate(&end);
cudaEventRecord(start, stream);
context->enqueueV3(stream);
cudaEventRecord(end, stream);
cudaEventSynchronize(end);
float totalTime;
cudaEventElapsedTime(&totalTime, start, end);
```

```python
from cuda import cudart
err, stream = cudart.cudaStreamCreate()
err, start = cudart.cudaEventCreate()
err, end = cudart.cudaEventCreate()
cudart.cudaEventRecord(start, stream)
context.execute_async_v3(stream)
cudart.cudaEventRecord(end, stream)
cudart.cudaEventSynchronize(end)
err, total_time = cudart.cudaEventElapsedTime(start, end)
```

### 14.2.3 TensorRT 內建 Profiling

- 深入探究推論效能需要在最佳化後的網路內做更細的計時。TensorRT 有 `Profiler` 介面可自行實作，讓 TensorRT 把 profiling 資訊傳給應用程式；呼叫時網路以 profiling 模式執行，推論結束後會呼叫你的 profiler 物件報告每層時間，可用來找瓶頸、比較不同版本的序列化 engine 等。
- profiling 資訊可從一般 `enqueueV3()` 或 CUDA graph 啟動收集（見 `IExecutionContext::setProfiler()` 與 `reportToProfiler()`）。
- 迴圈內的 layer 被編譯成單一整體 layer，因此沒有個別 layer 的計時；某些子圖（尤其 Transformer 類網路）由尚未與 `Profiler` API 整合的新一代圖最佳化器處理，這類網路請改用 CUDA Profiling Tools 分析逐層效能。
- `IProfiler` 介面的使用範例在共用 sample 程式碼（`common.h`）。也可用 `trtexec` 對給定網路或 plan 檔做 profiling。

### 14.2.4 CUDA Profiling 工具

- 建議的 CUDA profiler 是 **NVIDIA Nsight Systems**；nvprof 與 nvvp 即將棄用。它們可用於任何 CUDA 程式，回報執行期間啟動的 kernel、host 與 device 之間的資料搬移、使用的 CUDA API 呼叫等時間資訊；也可設定只回報程式執行的一部分，或回報傳統 CPU 取樣 profile 與 GPU 資訊。
- 基本用法：先執行 `nsys profile -o <OUTPUT> <INFERENCE_COMMAND>`，再用 Nsight Systems GUI 開啟產生的 `<OUTPUT>.nsys-rep` 檢視。

**只 profile 推論階段**

- 建構階段會嘗試並計時所有可能的 tactic，此階段的 profile 沒有意義，且會包含所有可能的 kernel 而非推論實際選用的。限制 profiling 範圍的方式：
  - 第一階段：把應用程式設計成先建構並序列化 engine。
  - 第二階段：載入序列化的 engine 做推論，只 profile 第二階段。
- 若無法序列化 engine，或必須連續跑完兩階段，可在第二階段前後加入 `cudaProfilerStart()` / `cudaProfilerStop()`，並在 Nsight Systems 指令加 `-c cudaProfilerApi`，只 profile 這兩者之間的部分。

**理解 Nsight Systems 時間軸視圖**

- GPU 活動顯示在 **CUDA HW** 下的列，CPU 活動顯示在 **Threads** 下的列；**CUDA HW** 預設為收合，需手動展開。
- 典型推論流程：應用程式呼叫 `context->enqueueV3()` 或 `context->executeV3()` 排入工作，然後在 stream 上同步等待 GPU 完成。若只看 CPU 活動，可能覺得系統在 `cudaStreamSychronize()` 呼叫中什麼也沒做，其實 GPU 可能正忙於執行工作。`trtexec` 採用較複雜的排程：GPU 仍在執行前一個 query 的工作時，就先排入下一個 query。

**在 Nsight Systems 使用 NVTX 追蹤**

- NVTX（NVIDIA Tools Extension SDK）是用來標記事件與範圍的 C API，讓 Nsight Compute 與 Nsight Systems 能收集 TensorRT 應用程式產生的資料。把 kernel 名稱解回原網路的 layer 很複雜，所以 TensorRT 用 NVTX 為每個 layer 標記一個範圍，讓 CUDA profiler 把每個 layer 與實作它的 kernel 關聯起來。
- 每個 layer 可能啟動一或多個 kernel，實際啟動的 kernel 取決於最佳化後的網路與硬體；依 builder 的選擇，layer 運算之間可能穿插額外的資料重排（reformat）運算，這些可能實作為 device-to-device 記憶體複製或 reformat kernel。

**控制 NVTX 追蹤的細節層級**

- 預設只在 NVTX 標記顯示 layer 名稱；可在建構 engine 時於 `IBuilderConfig` 設定 `ProfilingVerbosity` 控制：
  - `kNONE`：停用 NVTX 追蹤。
  - `kDETAILED`：在 NVTX 標記輸出更詳細的 layer 資訊（輸入輸出維度、運算、參數、tactic 編號等）。

```cpp
builderConfig->setProfilingVerbosity(ProfilingVerbosity::kNONE);       // 停用 NVTX
builderConfig->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);   // 詳細資訊
```

```python
builder_config.profilling_verbosity = trt.ProfilingVerbosity.NONE
builder_config.profilling_verbosity = trt.ProfilingVerbosity.DETAILED
```

- 注意：啟用詳細的 NVTX 標記會增加 `enqueueV3()` 呼叫的延遲，若效能取決於 `enqueueV3()` 的延遲，可能造成效能下降。（官方範例中的屬性名 `profilling_verbosity` 為其原文拼寫，Python 實際屬性請以 API 文件為準。）

**搭配 `trtexec` 使用 Nsight Systems**

```bash
trtexec --onnx=foo.onnx --profilingVerbosity=detailed --saveEngine=foo.plan
nsys profile -o foo_profile --capture-range cudaProfilerApi trtexec --profilingVerbosity=detailed \
        --loadEngine=foo.plan --warmUp=0 --duration=0 --iterations=50
```

- 第一個指令建構並序列化 engine 到 `foo.plan`；第二個以 `foo.plan` 執行推論並產生 `foo_profile.nsys-rep`，再用 Nsight Systems 介面視覺化。`--warmUp=0 --duration=0 --iterations=50` 控制推論迭代次數（預設 `trtexec` 跑 3 秒，可能使 `nsys-rep` 檔很大）。
- 啟用 CUDA graph 時，在 `nsys` 指令加 `--cuda-graph-trace=node` 才看得到逐 kernel 的執行資訊：

```bash
nsys profile -o foo_profile --capture-range cudaProfilerApi --cuda-graph-trace=node trtexec \
        --profilingVerbosity=detailed --loadEngine=foo.plan --warmUp=0 --duration=0 --iterations=50 --useCudaGraph
```

**（選用）啟用 GPU 指標取樣**

- 在獨立 GPU（dGPU）系統上，於 `nsys` 指令加 `--gpu-metrics-device all` 可取樣 GPU 指標（GPU 時脈頻率、DRAM 頻寬、Tensor Core 使用率等），這些指標會顯示在 Nsight Systems 網頁介面。

#### 14.2.4.1 Profile DLA

- 使用 NVIDIA Nsight Systems CLI 時加入 `--accelerator-trace nvmedia`，或在使用者介面啟用 **Collect other accelerators trace**：

```bash
nsys profile -t cuda,nvtx,nvmedia,osrt --accelerator-trace=nvmedia --show-output=true trtexec \
        --loadEngine=alexnet_int8.plan --warmUp=0 --duration=0 --iterations=20
```

- 報告中：`NvMediaDLASubmit` 為每個 DLA 子圖提交一個 DLA 任務，其執行時間可在 DLA 時間軸的 **Other accelerators trace** 找到；因為允許 GPU fallback，TensorRT 自動加入了 `permutationKernelPLC3`、`copyPackedKernel` 等用於資料重排的 CUDA kernel；也會執行 EGLStream API，因為 TensorRT 用 EGLStream 在 GPU 記憶體與 DLA 之間傳輸資料。為了讓 GPU 使用率最大化，`trtexec` 會提前一個 batch 排入 query。DLA 細節見 [[TRT1050-DG-Ch13-WorkingWithDLA]]。

### 14.2.5 追蹤記憶體

- 追蹤記憶體用量與執行效能同樣重要，device 記憶體通常比 host 更受限。建議的機制：建立簡單的自訂 GPU allocator，內部記錄一些統計資料，再呼叫一般的 CUDA 記憶體配置函式。
- 自訂 GPU allocator 可透過 `IGpuAllocator` API 設定給 `IBuilder`（網路最佳化時）與 `IRuntime`（反序列化 engine 時）。可行的做法是記錄目前已配置的記憶體量，並把含時間戳記與其他資訊的配置事件推入全域清單。
- 行動平台上 GPU 與 CPU 記憶體共用系統記憶體；在記憶體很有限的裝置（如 Nano）上，即使所需 GPU 記憶體小於系統記憶體，大型網路仍可能耗盡系統記憶體，此時增加系統 swap 大小可能解決部分問題。範例腳本：

```bash
echo "######alloc swap######"
if [ ! -e /swapfile ]; then
    sudo fallocate -l 4G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo /bin/sh -c 'echo "/swapfile \t none \t swap \t defaults \t 0 \t 0" >> /etc/fstab'
    sudo swapon -a
fi
```

## 14.3 效能量測的軟硬體環境

量測結果受許多因素影響，包括硬體環境（如機器散熱能力）與軟體環境（如 GPU 時脈設定）。涉及 `nvidia-smi` 的項目只支援 dGPU 系統，不支援行動平台。

### 14.3.1 GPU 資訊查詢與監控

- 量測效能時，建議同時記錄並監控 GPU 狀態，出現非預期的結果時可找出可能的根本原因。
- 推論開始前以 `nvidia-smi -q` 取得 GPU 詳細資訊（產品名稱、功耗上限、時脈設定等）；推論執行中並行執行 `nvidia-smi dmon -s pcu -f <FILE> -c <COUNT>`，印出 GPU 時脈頻率、功耗、溫度、使用率等。

### 14.3.2 GPU 時脈鎖定與浮動時脈

- 預設 GPU 時脈頻率是**浮動**的：沒有工作負載時閒置，工作開始時升到 boost 時脈。這通常是理想行為（閒置時發熱較少，有工作時全速）。
- 也可用 `sudo nvidia-smi -lgc <freq>` 把時脈鎖定在特定頻率（用 `sudo nvidia-smi -rgc` 恢復浮動）；`sudo nvidia-smi -q -d SUPPORTED_CLOCKS` 可查詢支援的頻率。
- 用浮動時脈或發生降頻（throttling）時執行 TensorRT 工作負載，會使 tactic 選擇有更多不確定性，且各次推論效能不穩定，因為每個 CUDA kernel 可能以略有不同的時脈執行。
- 對是否鎖定時脈、鎖在哪個頻率，沒有明確建議，取決於你想要確定且穩定的效能，還是最佳平均效能。

### 14.3.3 GPU 功耗與功耗降頻（Power Throttling）

- 當 GPU 平均功耗達到功耗上限（可用 `sudo nvidia-smi -pl <power_cap>` 設定），驅動程式必須把時脈降到較低頻率以維持平均功耗低於上限，不斷變化的時脈頻率可能造成效能量測的不穩定。
- 功耗降頻是設計上的自然現象，GPU 時脈未鎖定或鎖在較高頻率時尤其常見，功耗上限較低的 GPU（如 NVIDIA T4、A2）更明顯。避免功耗降頻造成的效能變異，可把 GPU 時脈鎖在較低頻率以穩定效能。
- 另一個問題是：若基準測試應用的推論之間有空檔（例如每次推論都同步，推論之間 GPU 會閒置），空檔會讓 GPU 功耗降低、時脈升高，使量測數字失真。`trtexec` 設計上讓 GPU kernel 執行之間幾乎沒有空檔，以量測 TensorRT 工作負載的真實吞吐量；因此若你的基準測試應用與 `trtexec` 報告的效能有落差，先檢查是否有功耗降頻與推論間的空檔。
- 功耗也與 activation 值有關，導致不同輸入的效能量測不同：例如把所有網路輸入設為 0 或 NaN 時，因 DRAM 與 L2 cache 的位元翻轉較少，GPU 功耗會比一般數值低。為避免這種差異，務必使用具代表性的輸入資料做效能量測。

### 14.3.4 GPU 溫度與溫度降頻（Thermal Throttling）

- 當 GPU 溫度達到預設門檻（多數 GPU 約 85 °C），驅動程式必須降低時脈以避免過熱；可從 `nvidia-smi dmon` 記錄的溫度逐漸上升且時脈下降來判斷。
- 主動散熱的 GPU（如 Quadro A8000）發生溫度降頻，可能是風扇故障或有障礙物阻擋氣流；被動散熱的 GPU（如 NVIDIA A10）發生則很可能是散熱不當——被動散熱 GPU 需要外部風扇或空調，且氣流必須通過 GPU 才有效。
- 溫度較高也會使電路漏電流增加，在特定時脈下消耗更多功率；因此對較易功耗降頻的 GPU（如 T4），散熱不佳會導致功耗降頻後的穩定時脈更低、效能更差。環境溫度（伺服器周圍）只要 GPU 散熱得宜通常不影響效能，功耗上限較低的 GPU 可能略受影響。

### 14.3.5 H2D/D2H 資料傳輸與 PCIe 頻寬

- dGPU 系統上，輸入資料常需在推論前從 host 複製到 device（H2D），輸出在推論後複製回 host（D2H）；這些傳輸經由 PCIe 匯流排，有時會影響推論效能。
- 要達到最大吞吐量，H2D/D2H 傳輸應與其他推論的 GPU 執行並行，讓 GPU 不會因複製而閒置：可在平行的 stream 中執行多個推論，或在與 GPU 執行不同的 stream 中啟動 H2D/D2H 複製。
- H2D/D2H 複製與 GPU 執行並行時可能互相干擾，尤其 host 記憶體是可分頁（pageable，預設情況）時。因此建議用 `cudaHostAlloc()` 或 `cudaMallocHost()` 為輸入輸出資料配置 **pinned host 記憶體**。
- 檢查 PCIe 頻寬是否成為瓶頸：看 Nsight Systems profile 中某次推論的 H2D 或 D2H 複製延遲是否比 GPU 執行部分更長。若是，可能的解法：
  - 先檢查 GPU 的 PCIe 匯流排設定是否正確（世代，如 Gen3 或 Gen4；通道數，如 x8 或 x16）。
  - 嘗試減少需經 PCIe 傳輸的資料量（例如輸入影像解析度很高時，H2D 傳輸會很可觀）。
  - 若系統使用 AMD x86_64 CPU，用 `numactl --hardware` 檢查 NUMA 設定：位於不同 NUMA 節點的 host 記憶體與 device 記憶體之間的 PCIe 頻寬，遠比位於同一 NUMA 節點的低。
- 行動平台上 host 與 device 共用同一記憶體；若 host 記憶體以 CUDA API 配置且是 pinned（非 pageable），就不需要 H2D/D2H 傳輸。
- 預設 `trtexec` 會量測 H2D/D2H 傳輸延遲，可看出這些複製是否成為 TensorRT 工作負載的瓶頸；若傳輸影響 GPU Compute Time 的穩定性，可加 `--noDataTransfers` 停用傳輸，只量測 GPU 計算。

### 14.3.6 TCC 模式與 WDDM 模式

- Windows 機器上 GPU 有兩種驅動模式：TCC 與 WDDM，可用 `sudo nvidia-smi -dm [0|1]` 指定，但連接顯示器的 GPU 不應設為 TCC 模式。
- TCC 模式：GPU 專注於運算工作，停用 OpenGL、顯示器輸出等圖形支援；是執行 TensorRT 推論的 GPU 建議使用的模式。WDDM 模式則傾向使推論效能較差且不穩定。這不適用於 Linux 系統。

### 14.3.7 Enqueue-Bound 工作負載與 CUDA Graph

- `IExecutionContext` 的 `enqueue()` 是非同步的：所有 CUDA kernel 啟動後立即返回，不等 kernel 執行完成。但某些情況下 `enqueue()` 的時間會比實際 GPU 執行更長，造成 `enqueue()` 延遲成為效能瓶頸（enqueue-bound）：
  1. 運算量很小的工作負載（例如 I/O 很小的卷積、GEMM 很小的矩陣乘法，或整個網路大多是逐元素運算），因多數 CUDA kernel 在 CPU 與 GPU 上的啟動時間相近。解法：以增加 batch size 提高每個 CUDA kernel 的運算量；或用 **CUDA Graph** 把 kernel 啟動擷取成 graph，改為啟動 graph 而不是呼叫 `enqueueV3()`。
  2. 含需要 device 同步的運算（如迴圈、if-else 條件）的工作負載，天生就是 enqueue-bound。此時增加 batch size 可能在不增加延遲的前提下提升吞吐量。
- 在 `trtexec` 中，若報告的 `Enqueue Time` 接近或大於 `GPU Compute Time`，就是 enqueue-bound；建議加 `--useCudaGraph` 啟用 CUDA graph 以降低 `Enqueue Time`（只要工作負載不含無法用 graph 擷取的運算）。

### 14.3.8 `BlockingSync` 與 `SpinWait` 同步模式

- 以 `cudaStreamSynchronize()` 或 `cudaEventSynchronize()` 量測效能時，同步開銷的變異會造成量測變異。
- `cudaStreamSynchronize()` 等待 stream 完成有兩種方式：用 `cudaSetDeviceFlags()` 設定了 `cudaDeviceScheduleBlockingSync` 旗標時使用 blocking-sync 機制，否則使用 spin-wait 機制。CUDA event 類似：以 `cudaEventDefault` 建立的 event，`cudaEventSynchronize()` 使用 spin-wait；以 `cudaEventBlockingSync` 建立的則使用 blocking-sync。
- **blocking-sync**：host 執行緒讓出給其他執行緒直到 device 工作完成；CPU 可閒置省電或給其他 CPU 工作負載使用，但 stream/event 同步的開銷傾向相對不穩定。
- **spin-wait**：host 執行緒持續輪詢直到 device 工作完成；同步開銷較短且較穩定，使延遲量測更穩定，但會佔用一些 CPU 運算資源、耗電較多。
- 若想降低 CPU 功耗，或不想讓同步占用 CPU 資源（例如並行執行其他重型 CPU 工作負載），用 blocking-sync；較重視穩定的量測則用 spin-wait。`trtexec` 預設為 blocking-sync，加 `--useSpinWait` 啟用 spin-wait 同步，以更多 CPU 使用率與功耗換取更穩定的延遲量測。

## 14.4 最佳化 TensorRT 效能

以下聚焦於 GPU 上的一般推論流程與一些通用策略，這些概念適用於多數 CUDA 程式設計師，但對其他背景的開發者可能不那麼顯而易見。

### 14.4.1 Batching

- 最重要的最佳化是用 batching 盡可能並行地計算更多結果。TensorRT 中 batch 是可被一致處理的一組輸入；batch 內每個實例形狀相同、以相同方式流過網路，因此每個實例都可以平行計算。
- 每個網路 layer 都有一些開銷與同步需求；並行計算愈多結果，開銷就攤得愈有效率。此外許多 layer 的效能受輸入的最小維度限制，batch size 為 1 或很小時，這個大小常是效能限制因素；增大 batch size 可改善效能。
- 在 GPU 上，較大的 batch size 幾乎都更有效率。極大的 batch（例如 `N > 2^16`）有時需要擴充的索引計算，應盡量避免；但一般而言增加 batch size 可提升總吞吐量。
- 在 NVIDIA Ada Lovelace 或更新的 GPU 上，若較小的 batch size 讓 GPU 能把輸入 / 輸出值快取在 L2 cache，**縮小** batch size 反而可能顯著提升吞吐量，所以應嘗試多種 batch size 找出最佳效能。
- 有時因應用程式的組織方式而無法 batching（如每個請求都做推論的伺服器），可實作**機會式 batching（opportunistic batching）**：每個進來的請求先等待時間 `T`，若有其他請求進來就合併成一個 batch；否則照常執行單一請求推論。可用 `T` 限制最糟情況下的延遲增加。NVIDIA Triton Inference Server 提供簡單的方式對 TensorRT engine 啟用 dynamic batching。
- 使用方式：batch 維度是 tensor 維度的一部分，可透過 optimization profile 指定 batch size 範圍與最佳化 engine 用的 batch size（見 [[TRT1050-DG-Ch09-WorkingWithDynamicShapes]]）。

### 14.4.2 單次推論內的 Multi-Streaming

- CUDA stream 是組織非同步工作的方式：放入同一 stream 的非同步指令保證依序執行，但相對於其他 stream 可能亂序執行；兩個 stream 中的非同步指令可能被排程並行（受硬體限制）。
- 在 TensorRT 與推論的脈絡中，最佳化後網路的每個 layer 都需要 GPU 工作，但並非所有 layer 都能完全使用硬體運算能力。把請求排到不同 stream，可在硬體可用時立即排程，而無須不必要的同步。
- 從 TensorRT 8.6 起，可用 `IBuilderConfig::setMaxAuxStreams()` 設定 TensorRT 可用來並行執行多個 layer 的**輔助 stream（auxiliary streams）**最大數量；輔助 stream 相對於 `enqueueV3()` 呼叫中提供的「主 stream」。例：最多在 8 個 stream（7 個輔助 + 1 個主）上執行推論：

```cpp
config->setMaxAuxStreams(7);
```

```python
config.max_aux_streams = 7
```

- 這只是設定輔助 stream 的**上限**；若 TensorRT 判斷用更多 stream 沒有幫助，可能使用較少。取得 engine 實際使用的輔助 stream 數量：

```cpp
int32_t nbAuxStreams = engine->getNbAuxStreams();
```

```python
num_aux_streams = engine.num_aux_streams
```

- 由 engine 建立 execution context 時，TensorRT 會自動建立所需的輔助 stream；也可自行指定要讓 TensorRT 使用的輔助 stream：

```cpp
int32_t nbAuxStreams = engine->getNbAuxStreams();
std::vector<cudaStream_t> streams(nbAuxStreams);
for (int32_t i = 0; i < nbAuxStreams; ++i)
{
    cudaStreamCreate(&streams[i]);
}
context->setAuxStreams(streams.data(), nbAuxStreams);
```

```python
from cuda import cudart
num_aux_streams = engine.num_aux_streams
streams = []
for i in range(num_aux_streams):
    err, stream = cudart.cudaStreamCreate()
    streams.append(stream)
context.set_aux_streams(streams)
```

- TensorRT 一定會在 `enqueueV3()` 提供的主 stream 與輔助 stream 之間插入 event 同步：`enqueueV3()` 開始時確保所有輔助 stream 等待主 stream 上的活動；結束時確保主 stream 等待所有輔助 stream 上的活動。
- 啟用輔助 stream 可能增加記憶體消耗，因為某些 activation 緩衝區無法再被重複使用。

### 14.4.3 跨推論的 Multi-Streaming

- 除了單次推論內的 streaming，也可在多個 execution context 之間做 streaming：例如建構含多個 optimization profile 的 engine，為每個 profile 建立一個 execution context，再在不同 stream 上呼叫各 context 的 `enqueueV3()`，讓它們並行執行。
- 多個並行 stream 常讓多個 stream 同時共用運算資源，網路在推論時可用的運算資源可能比 TensorRT 最佳化 engine 時少；這種資源可用性的差異可能讓 TensorRT 為某些 layer 選出次佳的 kernel。為了減輕此影響，可限制 engine 最佳化期間可用的運算資源量，使其與預期的執行期資源較相近；做法是在最佳化期間設定 stream 可用的運算量。
- 也可搭配 host 多執行緒使用 stream：常見模式是把進來的請求分派給一個等待工作的 worker 執行緒池，每個執行緒各有一個 execution context 與一個 CUDA stream，工作到達時各執行緒在自己的 stream 上請求工作，各自擁有獨立的 stream 與 context。

### 14.4.4 CUDA Graph

- CUDA graph 以讓 CUDA 能最佳化排程的方式，表示一連串（更一般地，一個圖）kernel；當應用效能對 CPU 排入 kernel 的時間敏感時特別有用。
- TensorRT 的 `enqueueV3()` 支援對「管線中途不需要 CPU 互動」的模型做 CUDA graph 擷取：

```cpp
// 輸入形狀變更後先呼叫一次 enqueueV3() 以更新內部狀態
context->enqueueV3(stream);

// 擷取 CUDA graph 實例
cudaGraph_t graph;
cudaGraphExec_t instance;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&instance, graph, 0);

// 執行推論時改為啟動 graph，而不是呼叫 enqueueV3()
for (int i = 0; i < iterations; ++i)
{
    cudaGraphLaunch(instance, stream);
    cudaStreamSynchronize(stream);
}
```

```python
from cuda import cudart
err, stream = cudart.cudaStreamCreate()

# 輸入形狀變更後先呼叫一次 execute_async_v3() 以更新內部狀態
context.execute_async_v3(stream)

# 擷取 CUDA graph 實例
cudart.cudaStreamBeginCapture(stream, cudart.cudaStreamCaptureModeGlobal)
context.execute_async_v3(stream)
err, graph = cudart.cudaStreamEndCapture(stream)
err, instance = cudart.cudaGraphInstantiate(graph, 0)

# 執行推論時改為啟動 graph
for i in range(iterations):
    cudart.cudaGraphLaunch(instance, stream)
    cudart.cudaStreamSynchronize(stream)
```

- 不支援 graph 的模型包括含迴圈或條件結構的模型（見 [[TRT1050-DG-Ch11-WorkingWithLoops]]、[[TRT1050-DG-Ch12-WorkingWithConditionals]]）；此時 `cudaStreamEndCapture()` 會回傳 `cudaErrorStreamCapture*` 錯誤表示擷取失敗，但 context 仍可繼續以一般方式（不使用 CUDA graph）做推論。
- 擷取 graph 時要注意動態形狀下的**兩階段執行策略**：(1) 更新模型內部狀態以反映輸入大小的變化；(2) 把工作串流（stream）到 GPU。輸入大小在建構時固定的模型，第一階段每次呼叫都不需要工作；否則若輸入大小自上次呼叫後改變，可能需要一些工作來更新衍生屬性。第一階段**不是設計來被擷取的**，即使擷取成功也可能增加模型執行時間；因此在改變輸入形狀或 shape tensor 的值之後，要先呼叫一次 `enqueueV3()` 清空延遲的更新，再擷取 graph。
- TensorRT 擷取的 graph 與輸入大小及 execution context 的狀態綁定；修改擷取 graph 時所用的 context，執行該 graph 會有未定義行為——特別是應用程式用 `createExecutionContextWithoutDeviceMemory()` 自行提供 activation 記憶體時。最佳實務是**每個擷取的 graph 使用一個 execution context**，並用 `createExecutionContextWithoutDeviceMemory()` 在各 context 之間共用記憶體。
- `trtexec` 可檢查你建構的 TensorRT engine 是否與 CUDA graph 擷取相容（見 trtexec 章節）。

### 14.4.5 啟用融合（Fusion）

#### 14.4.5.1 Layer Fusion

- TensorRT 在建構階段會嘗試對網路做多種最佳化。第一階段盡可能**融合 layer**：融合把網路轉成較簡單的形式，但保持整體行為不變。許多 layer 實作內部有額外的參數與選項，只在融合時才可用。
- 常見例子：卷積後接 ReLU activation。建立這類網路是以 `addConvolution` 加入 Convolution layer，再用 `addActivation`（`ActivationType` 為 `kRELU`）接 Activation layer；未最佳化的圖會有分開的 layer，TensorRT 將其融合成單一 layer。
- 要查看發生了哪些融合，builder 會把運作記錄到建構時提供的 logger；最佳化步驟為 `kINFO` 記錄層級，需確保在 `ILogger` callback 中記錄它們。
- 融合通常是建立一個新 layer，其名稱包含被融合的兩個 layer 的名稱。例：MNIST TensorRT sample 中，名為 `ip1` 的 FullyConnected（InnerProduct）layer 與名為 `relu1` 的 ReLU Activation layer 融合成名為 `ip1 + relu1` 的新 layer。

#### 14.4.5.2 融合類型

支援的 layer 融合：

| 融合 | 條件與說明 |
|------|-----------|
| ReLU Activation | 一個 ReLU activation 後接另一個 ReLU activation，會被單一 activation layer 取代 |
| Convolution + ReLU | Convolution 可為任何類型、值不受限；Activation 必須是 ReLU |
| Convolution + GELU | 輸入輸出精度須相同，皆為 FP16 或 INT8；Activation 須為 GELU；須在 NVIDIA Turing 或更新、CUDA 10.0 的環境 |
| Convolution + Clip | Convolution 可為任何類型、值不受限；Activation 須為 Clip |
| Scale + Activation | Scale layer 後接 Activation layer 可融合成單一 Activation layer |
| Convolution + ElementWise | Convolution 後接 ElementWise layer 的簡單 sum、min 或 max，可融合進 Convolution；sum 不可使用廣播，除非廣播是沿 batch size |
| Padding + Convolution/Deconvolution | 所有 padding 大小皆非負時，padding 後接 Convolution 或 Deconvolution 可融合成單一 Convolution/Deconvolution |
| Shuffle + Reduce | 不含 reshape 的 Shuffle layer（只做排列 permutation，不做 reshape）後接 Reduce layer，可融合成單一 Reduce；Reduce 必須設定 `keepDimensions` |
| Shuffle + Shuffle | 每個 Shuffle 由 transpose、reshape、第二個 transpose 組成；一個 Shuffle 後接另一個可被單一 Shuffle（或什麼都不剩）取代；若兩者都做 reshape，僅當第一個 Shuffle 的第二個 transpose 是第二個 Shuffle 第一個 transpose 的反運算時才允許 |
| Scale | 加 `0`、乘 `1`、或做 `1` 次方的 Scale layer 可被移除 |
| Convolution + Scale | `kUNIFORM` 或 `kCHANNEL` 的 Scale 接在 Convolution 後，可透過調整卷積權重融合成單一卷積；若 scale 的 `power` 參數非常數則停用 |
| Convolution + Generic Activation | 在下述 pointwise 融合之後發生；單一輸入輸出的 pointwise 稱為 generic activation layer，卷積後接它可融合成單一卷積 |
| Reduce | 執行平均池化，會被 Pooling layer 取代；Reduce 必須設定 `keepDimensions`，且對 batching 前的 `CHW` 輸入格式的 `H`、`W` 維度以 `kAVG` 運算做 reduce |
| Convolution + Pooling | Convolution 與 Pooling 精度須相同；Convolution 可能已因先前融合而含有 activation 運算 |
| Depthwise Separable Convolution | 帶 activation 的 depthwise convolution 後接帶 activation 的 convolution，有時可融合成單一最佳化的 DepSepConvolution layer；兩個卷積的精度都須為 INT8，裝置 compute capability 須為 7.2 或更新 |
| SoftMax + Log | 若尚未與先前的 log 運算融合，可融合成單一 SoftMax layer |
| SoftMax + TopK | 可融合成單一 layer，SoftMax 可含或不含 Log 運算 |
| FullyConnected | FullyConnected layer 會被轉換成 Convolution layer，所有卷積的融合都會生效 |

支援的 reduction 運算融合：

- **GELU**：代表下列方程式的一組 Unary 與 ElementWise layer 可融合成單一 GELU reduction 運算：`0.5x × (1 + tanh(√(2/π)(x + 0.044715x³)))`，或另一種表示 `0.5x × (1 + erf(x/√2))`（官方存檔頁面在此中斷，其後的 pointwise、QKV 等融合與其餘小節不在來源中）。

---
上一篇：[[TRT1050-DG-Ch13-WorkingWithDLA]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：（最後一篇）
