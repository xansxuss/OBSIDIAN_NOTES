---
title: cuDNN Samples 解析 - mnistCUDNN（LeNet手寫數字辨識完整前向推論管線）
source: cudnn_samples_v9/mnistCUDNN/mnistCUDNN.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 以Caffe訓練的LeNet網路(卷積/池化/全連接/ReLU/LRN/Softmax)在cuDNN上完成完整前向推論的端到端範例，含FP16三種轉換方式與cudnnFindConvolutionForwardAlgorithm最快演算法搜尋
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDNN
tags:
  - NVIDIA
  - cuDNN
  - LeNet
  - MNIST
  - Inference
  - FP16
  - sample-code
---

# mnistCUDNN——LeNet 手寫數字辨識完整前向推論管線

> 延續 [[cuDNN-01-conv_sample]] 介紹的卷積 API，本範例把卷積、池化、全連接、啟用函式、局部響應正規化（LRN）、Softmax 這些神經網路層全部串接起來，完成一個**完整可執行的端到端推論**——用一組已經用 Caffe 訓練好、匯出成二進位檔的 LeNet 網路權重，對 MNIST 手寫數字圖片做分類。

## 一、網路拓撲（LeNet 變體）

```
1. Convolution   2. Pooling   3. Convolution   4. Pooling
5. Fully connected   6. Relu   7. LRN(Local Response Normalization)   8. Fully Connected   9. SoftMax
```
這是源自 Caffe 官方教學「Training LeNet on MNIST with Caffe」的網路結構，額外加入了 LRN 層（AlexNet 時代常見的跨通道正規化技巧，現代網路已較少使用，但在 cuDNN API 涵蓋範圍中仍是獨立一類運算）。所有權重（`conv1.bin`/`conv2.bin`/`ip1.bin`/`ip2.bin` 及對應的 bias）都是訓練完成後預先匯出的二進位檔，本範例只做**推論（forward pass）**，不包含訓練流程。

## 二、`Layer_t` 結構體與 `network_t` 類別——層與網路的物件導向封裝

```cpp
struct Layer_t { /* 持有該層的權重資料指標、維度資訊、從.bin檔讀入權重的建構邏輯 */ };
class network_t {
    // 把 cudnnConvolutionForward/cudnnPoolingForward/cudnnActivationForward/cudnnSoftmaxForward
    // 等底層API呼叫,包裝成一組符合該網路拓撲的高階方法,依序串接起各層的輸入輸出
};
```
`Layer_t` 負責把訓練好的權重從檔案載入記憶體並記錄其形狀；`network_t` 則是整個推論管線的協調者，依網路拓撲順序依次呼叫底層 cuDNN API（每一層的輸出張量描述符即為下一層的輸入），這種「資料結構持有權重 + 協調類別負責串接層與層之間資料流」的設計模式，是理解任何手刻神經網路推論引擎（不論是 cuDNN 直接呼叫，或是更高階的 TensorRT/ONNX Runtime）內部運作時的共通骨架。

## 三、各層對應的 cuDNN API

```cpp
checkCUDNN(cudnnConvolutionForward(cudnnHandle, ...));   // 卷積層(見 cuDNN-01-conv_sample)
checkCUDNN(cudnnPoolingForward(cudnnHandle, ...));        // 池化層(Max/Average Pooling)
checkCUDNN(cudnnActivationForward(cudnnHandle, ...));     // ReLU等啟用函式
checkCUDNN(cudnnSoftmaxForward(cudnnHandle, ...));        // 最終分類機率輸出(Softmax)
```
LRN 層對應 `cudnnLRNCrossChannelForward`（未在本次摘錄中列出，但屬於同一套「先建立描述符、設定參數、呼叫 Forward 函式」設計模式），全連接層則透過把卷積描述符的 kernel 大小設為等於輸入特徵圖大小來實現（這是 cuDNN 早期版本常見的技巧：全連接層在數學上等價於 kernel 大小等於輸入尺寸的卷積），不需要額外獨立的全連接 API。

## 四、三種 FP16 轉換方式（`fp16Import_t`）

```cpp
typedef enum { FP16_HOST = 0, FP16_CUDA = 1, FP16_CUDNN = 2 } fp16Import_t;
// FP16_HOST : 在CPU上用fp16_emu.cpp提供的軟體模擬函式把FP32權重轉換成FP16再上傳GPU
// FP16_CUDA : 在GPU上用CUDA kernel(fp16_dev.cu)做轉換
// FP16_CUDNN: 利用cuDNN API本身提供的資料型態轉換功能在GPU上轉換
Layer_t<half1> conv1(1, 20, 5, conv1_bin, conv1_bias_bin, argv[0], FP16_HOST);
```
這組設計清楚示範了「同一個轉換任務，從最保守（CPU 軟體模擬，不要求任何硬體 FP16 支援）到最高效（直接用 cuDNN/CUDA 原生 GPU 加速）」的三種實作層次——`fp16_emu.cpp`/`fp16_dev.cu` 這兩個共用檔案提供了軟體模擬 FP16 運算所需的輔助函式（在沒有硬體原生 FP16 支援的舊世代 GPU 上也能跑通）。程式註解明確指出：「當張量為 FP16 時，數學運算仍在 FP32 下進行」——這是訓練/推論中常見的混合精度策略：**儲存**用 FP16（省記憶體頻寬），**累加運算**用 FP32（避免精度損失累積）。

## 五、`cudnnFindConvolutionForwardAlgorithm` vs `cudnnGetConvolutionForwardAlgorithm_v7`

```cpp
std::cout << "Testing cudnnGetConvolutionForwardAlgorithm_v7 ...\n";
checkCUDNN(cudnnGetConvolutionForwardAlgorithm_v7(cudnnHandle, ...));   // 依啟發式規則快速"猜"一個合理的演算法
std::cout << "Testing cudnnFindConvolutionForwardAlgorithm ...\n";
checkCUDNN(cudnnFindConvolutionForwardAlgorithm(cudnnHandle, ...));     // 實際"試跑"所有候選演算法並計時,找出真正最快的那個
```
cuDNN 對同一個卷積運算往往提供多種底層演算法實作（直接卷積、im2col+GEMM、Winograd、FFT等，各自在不同的輸入尺寸/卷積核大小組合下效能表現不同）——`Get*_v7` 系列函式是基於經驗法則快速給出一個「通常夠好」的選擇，不需要實際執行；`Find*` 系列函式則是暴力嘗試每一種候選演算法並實際計時，保證找到當前硬體與輸入形狀組合下真正最快的那個，但需要額外的執行時間成本。這組 API 設計的取捨（啟發式快速估計 vs. 實測找最優解）正是深度學習框架在「第一次執行該層形狀組合時先跑 autotuning（對應 `Find`），之後重複使用找到的最佳演算法（對應快取 `Get` 結果）」這類常見最佳化策略的底層依據。

## 相關筆記

- [[cuDNN-01-conv_sample]]（本範例所有卷積層呼叫的 API 細節，以及 Tensor Core 啟用、張量格式的詳細說明）
- [[cuDNN-03-multiHeadAttention]]、[[cuDNN-04-RNN]]（cuDNN 針對 Transformer 注意力機制與循環神經網路提供的更高階專用 API，與本篇的「逐層手動串接」風格形成對比）
