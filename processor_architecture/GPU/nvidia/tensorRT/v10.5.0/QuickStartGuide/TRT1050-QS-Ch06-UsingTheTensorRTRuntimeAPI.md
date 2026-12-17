---
title: TensorRT 10.5.0 Quick Start Guide Ch06 - Using the TensorRT Runtime API
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#runtime
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Quick Start Guide 第 6 章：以 C++ 與 Python runtime API 執行影像語意分割。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/QuickStartGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - quick-start-guide
---

# 6. Using the TensorRT Runtime API

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#runtime>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Quick-Start-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 重點

TensorRT API（C++ 與 Python binding）是兼具高效能與客製化的轉換與部署選項。獨立 runtime 通常比 TF-TRT 整合更有效率、更可客製：C++ API 額外負擔較低；Python API 方便搭配資料載入器與 NumPy、SciPy，適合原型、除錯與測試。

教學內容為**影像語意分割**，使用以 ResNet-101 為 backbone 的全卷積模型（FCN-ResNet-101），可接受任意大小的影像並輸出逐像素預測。三個步驟：(1) 設定環境並以 `trtexec` 由 PyTorch 匯出的 ONNX 產生 engine；(2) 用 C++ runtime API 做推論；(3) 用 Python runtime API 做推論。

## 6.1 設定測試容器並建構 engine

1. 從 TensorRT OSS repository 取得教學程式碼：

```bash
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/quickstart
```

2. 轉換預訓練 FCN-ResNet-101 為 ONNX（教學附的匯出腳本會產生 `fcn-resnet101.onnx`，以及 1282×1026 的測試影像 `input.ppm`）。先啟動 NVIDIA PyTorch 容器，再執行匯出腳本：

```bash
docker run --rm -it --gpus all -p 8888:8888 -v `pwd`:/workspace -w /workspace/SemanticSegmentation nvcr.io/nvidia/pytorch:20.12-py3 bash
python3 export.py
```

   模型輸入為 `[batch, 3, height, width]`，輸出為 `[batch, 21, height, width]`（21 個類別的未正規化機率）；匯出 ONNX 時在輸出端加了 `argmax`，直接產生每個像素機率最高的類別標籤。

3. 用 `trtexec` 由 ONNX 建 engine（內部以 ONNX parser 載入模型成網路圖，再以 Builder API 產生最佳化 engine；建 engine 耗時，通常離線進行）：

```bash
trtexec --onnx=fcn-resnet101.onnx --saveEngine=fcn-resnet101.engine --optShapes=input:1x3x1026x1282
```

   `--optShapes` 指定動態形狀輸入的最佳化（opt）形狀。

## 6.2 以 C++ 執行 engine

在測試容器內編譯並執行：

```bash
make
./bin/segmentation_tutorial
```

推論流程（對應 [[TRT1050-DG-Ch03-TheCppAPI]] 的還原 plan 與推論）：

1. **還原 engine**：把檔案內容讀進緩衝區，建立 `IRuntime` 後以 `deserializeCudaEngine` 還原（見下方程式碼）。
2. **設定 execution context 與形狀**：context 保存執行狀態（如存放中間 activation 的持久 device 記憶體）；模型以動態形狀建構，所以推論前須以 `setInputShape` 指定輸入形狀，並用 `getTensorShape` 查出輸出形狀以決定輸出緩衝區大小。
3. **準備記憶體與輸入**：為輸入、輸出配置 CUDA device 記憶體，讀入影像並做前處理（縮放到 [0, 1]，再以 mean `[0.485, 0.456, 0.406]`、std `[0.229, 0.224, 0.225]` 正規化，符合 torchvision 模型的要求），以 `cudaMemcpyAsync` 複製到 device。
4. **執行推論**：以 `setTensorAddress` 綁定輸入 / 輸出位址，呼叫 `enqueueV3`（或 `executeV2`），完成後複製結果回 host 並釋放 device 記憶體。
5. **視覺化**：把逐像素類別預測以偽彩色寫成 `output.ppm`（共 21 類，使用調色盤）。

```cpp
// 1. 還原 engine
std::vector<char> engineData(fsize);
engineFile.read(engineData.data(), fsize);
std::unique_ptr<nvinfer1::IRuntime> mRuntime{nvinfer1::createInferRuntime(sample::gLogger.getTRTLogger())};
std::unique_ptr<nvinfer1::ICudaEngine> mEngine(runtime->deserializeCudaEngine(engineData.data(), fsize));

// 2. 設定輸入形狀並查詢輸出形狀（動態形狀必須）
char const* input_name = "input";
assert(mEngine->getTensorDataType(input_name) == nvinfer1::DataType::kFLOAT);
auto input_dims = nvinfer1::Dims4{1, /* channels */ 3, height, width};
context->setInputShape(input_name, input_dims);
auto input_size = util::getMemorySize(input_dims, sizeof(float));
char const* output_name = "output";
assert(mEngine->getTensorDataType(output_name) == nvinfer1::DataType::kINT64);
auto output_dims = context->getTensorShape(output_name);
auto output_size = util::getMemorySize(output_dims, sizeof(int64_t));

// 3. 配置 device 記憶體並載入、前處理輸入影像
void* input_mem{nullptr};
cudaMalloc(&input_mem, input_size);
void* output_mem{nullptr};
cudaMalloc(&output_mem, output_size);
const std::vector<float> mean{0.485f, 0.456f, 0.406f};
const std::vector<float> stddev{0.229f, 0.224f, 0.225f};
auto input_image{util::RGBImageReader(input_filename, input_dims, mean, stddev)};
input_image.read();
cudaStream_t stream;
auto input_buffer = input_image.process();
cudaMemcpyAsync(input_mem, input_buffer.get(), input_size, cudaMemcpyHostToDevice, stream);

// 4. 綁定位址、執行推論、取回結果並釋放
context->setTensorAddress(input_name, input_mem);
context->setTensorAddress(output_name, output_mem);
bool status = context->enqueueV3(stream);
auto output_buffer = std::unique_ptr<int64_t>{new int64_t[output_size]};
cudaMemcpyAsync(output_buffer.get(), output_mem, output_size, cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
cudaFree(input_mem);
cudaFree(output_mem);
```

說明：輸出型別為 `kINT64`（因為匯出時加了 `argmax`），輸出緩衝區以 `int64_t` 計大小；第 5 步視覺化時，會把 `int64_t` 結果逐一轉成 `int32_t`，再交給 `ArgmaxImageWriter` 寫出 `output.ppm`。範例中的 `stream` 在官方片段裡未顯示建立過程（實務上需先以 `cudaStreamCreate` 建立）。

## 6.3 以 Python 執行 engine

1. 安裝 `pycuda`：`pip install pycuda`。
2. 啟動 Jupyter，並用瀏覽器以提供的 token 登入 `http://<host-ip-address>:8888`：

```bash
jupyter notebook --port=8888 --no-browser --ip=0.0.0.0 --allow-root
```

3. 開啟 `tutorial-runtime.ipynb` 依步驟操作。

TensorRT 的 Python runtime API 與上述 C++ API 一一對應。

---
上一篇：[[TRT1050-QS-Ch05-ONNXConversionAndDeployment]]｜索引：[[tensorRT/v10.5.0/QuickStartGuide/_index|索引]]｜下一篇：[[TRT1050-QS-Ch07-AdditionalResources]]
