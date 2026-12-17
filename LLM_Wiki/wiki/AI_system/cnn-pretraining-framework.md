---
tags:
  - AI_system
  - deep-learning
  - cnn
  - pretraining
  - model_architecture
date: 2026-06-12
note-link: "[[AI_system/好用的深度學習CNN預訓練模型框架總整理_從AlexNet到EfficientNet(ML_隨筆).md]]"
source: "https://kilong31442.medium.com/%E5%A5%BD%E7%94%A8%E7%9A%84%E6%B7%B1%E5%BA%A6%E5%AD%B8%E7%BF%92cnn%E9%A0%90%E8%A8%93%E7%B7%B4%E6%A8%A1%E5%9E%8B%E6%A1%86%E6%9E%B6%E7%B8%BD%E6%95%B4%E7%90%86-%E5%BE%9Ealexnet%E5%88%B0efficientnet-ml-%E9%9A%A8%E7%AD%86-f2ccb7a65621"
author:
published:
status: draft
aliases:
  - CNN 預訓練模型框架
  - AlexNet 到 EfficientNet
related: []
process: true
---

# CNN 預訓練模型框架（AlexNet 到 EfficientNet）

> 原始筆記：[[AI_system/好用的深度學習CNN預訓練模型框架總整理_從AlexNet到EfficientNet(ML_隨筆).md]]

## 核心概念

本文介紹深度學習中常見的 CNN 預訓練模型框架，從經典的 AlexNet 到現代的 EfficientNet 系列，說明各模型的結構特點與適用場景。重點在於：遷移學習時選擇適當的預訓練模型，並在計算效率、準確性與資源消耗之間取得平衡。

## 模型拓撲架構

不同 CNN 架構的設計思路與結構差異明顯：

- **AlexNet**：8 層網路，使用大尺寸濾波器（11×11、5×5、3×3），首次使用 ReLU 激活函數與 Dropout。
- **VGG**：以非常小的 3×3 濾波器堆疊，增加網路深度，架構簡潔統一。
- **ResNet**：引入殘差塊（Residual Block），透過殘差連接緩解深層網路的梯度消失問題。
- **MobileNet**：採用深度可分離卷積（Depthwise Separable Convolution），大幅降低計算量與參數數量，適合行動端。
- **EfficientNet**：以複合係數（Compound Coefficient）同時縮放網路寬度、深度與解析度。

## 資料前處理與張量維度

- **標準化**：將像素值縮放到 [0, 1] 或 [-1, 1]，並減去資料集平均值（例如 ImageNet 平均值）。
- **資料增強**：隨機裁剪、水平翻轉、旋轉與顏色抖動，用來增加訓練資料的多樣性。
- **張量維度**：NCHW 格式在 GPU 並行計算中通常效能較佳；NHWC 格式在某些記憶體存取模式下可能較好。依硬體與框架選擇。
- **批次大小**：依 GPU 顯存容量調整，同時影響收斂穩定性與訓練速度。

## 前向傳播推理

- **卷積層**：以滑動視窗計算特徵圖（dot product）。
- **池化層**：最大池化或平均池化，降低空間維度並保留重要資訊。
- **激活函數**：ReLU 及其變體（Leaky ReLU、ELU、Swish）引入非線性。
- **正規化層**：Batch Normalization 或 Layer Normalization，穩定訓練過程。
- **全連接層**：將特徵映射到最終輸出維度。

## 吞吐量與硬體開銷最佳化

- **混合精度訓練**：以 FP16 加速運算並減少顯存佔用，同時維持數值穩定性。
- **梯度累積**：顯存有限時，將大批次分割為多個小批次。
- **模型裁剪**：移除冗餘神經元與連結，降低模型大小（結構化或非結構化）。
- **量化**：INT8 或 FP16 推理，降低記憶體與計算成本。
- **知識蒸餾**：以大模型教導小模型，在效能與大小之間取得較好的平衡。
- **硬體加速**：利用 Tensor Core 等專用單元加速矩陣運算。

## 遷移學習與應用

- **特徵提取**：將預訓練模型作為 backbone，凍結預訓練權重，只訓練新的分類層。
- **微調**：逐層解凍，並對不同層使用分層學習率（differential learning rates），通常以較小的學習率開始。
- **應用領域**：圖像分類、物件偵測（backbone）、圖像分割（encoder）、視覺問答、醫療影像分析。
- **端邊部署**：搭配量化、裁剪與蒸餾，降低模型大小並加速推理。

## Mermaid 心智圖

```mermaid
mindmap
  root((CNN預訓練模型框架))
    模型類型
      AlexNet
        8層網路
        大尺寸濾波器
        首次使用 ReLU 與 Dropout
      VGG
        3x3 濾波器堆疊
        增加網路深度
      ResNet
        殘差塊
        緩解梯度消失
      MobileNet
        深度可分離卷積
        適合行動端
      EfficientNet
        複合係數
        同時縮放寬度 深度 解析度
    遷移學習
      特徵提取
        作為 backbone
        凍結預訓練權重
      微調策略
        逐層解凍
        分層學習率
    應用領域
      圖像分類
      物件偵測 backbone
      圖像分割 encoder
    效能最佳化
      量化 INT8 FP16
      裁剪
      知識蒸餾
      硬體加速
```

## C++ 實作範例（CUDA，無 STL）

以下示範一個簡單的 2D 卷積 CUDA kernel，使用原始指標操作，不使用 STL 容器：

```cpp
#include <cuda_runtime.h>
#include <cstdlib>

// 簡單的 2D 卷積 CUDA kernel
__global__ void conv2d_kernel(
    const float* input,      // 輸入特徵圖 [N*C*H*W]
    const float* weight,     // 卷積核 [OutC*InC*KH*KW]
    float* output,           // 輸出特徵圖 [N*OutC*OH*OW]
    const float* bias,       // 偏置項 [OutC]
    int N, int InC, int H, int W,  // 輸入維度
    int OutC, int KH, int KW,      // 卷積核維度
    int PH, int PW,                // 填充
    int SH, int SW                 // 步長
) {
    // 計算輸出維度
    int OH = (H + 2 * PH - KH) / SH + 1;
    int OW = (W + 2 * PW - KW) / SW + 1;

    // 計算全域執行緒 ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pixels_per_output = OH * OW;
    int outputs_per_channel = N * OutC * pixels_per_output;

    if (idx >= outputs_per_channel) return;

    // 解開多維索引 [n, out_c, oh, ow]
    int n = idx / (OutC * pixels_per_output);
    int out_c = (idx % (OutC * pixels_per_output)) / pixels_per_output;
    int oh = (idx % pixels_per_output) / OW;
    int ow = idx % OW;

    float sum = 0.0f;

    // 執行 KH x KW 卷積運算
    for (int kh = 0; kh < KH; kh++) {
        for (int kw = 0; kw < KW; kw++) {
            int h_in = oh * SH - PH + kh;
            int w_in = ow * SW - PW + kw;

            // 檢查邊界
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                for (int in_c = 0; in_c < InC; in_c++) {
                    int input_idx = n * (InC * H * W) + in_c * (H * W) + h_in * W + w_in;
                    int weight_idx = out_c * (InC * KH * KW) + in_c * (KH * KW) + kh * KW + kw;

                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    // 加上偏置並寫入結果
    int output_idx = n * (OutC * OH * OW) + out_c * (OH * OW) + oh * OW + ow;
    output[output_idx] = sum + bias[out_c];
}

// 主機端啟動函式
void launch_conv2d(
    const float* d_input,
    const float* d_weight,
    float* d_output,
    const float* d_bias,
    int N, int InC, int H, int W,
    int OutC, int KH, int KW,
    int PH, int PW,
    int SH, int SW
) {
    int OH = (H + 2 * PH - KH) / SH + 1;
    int OW = (W + 2 * PW - KW) / SW + 1;

    int total_output_elements = N * OutC * OH * OW;
    int blockSize = 256;
    int gridSize = (total_output_elements + blockSize - 1) / blockSize;

    conv2d_kernel<<<gridSize, blockSize>>>(
        d_input, d_weight, d_output, d_bias,
        N, InC, H, W, OutC, KH, KW, PH, PW, SH, SW
    );
    cudaDeviceSynchronize();
}
```

## Python 純標準庫範例

以下示範只使用標準庫的簡單卷積實作，僅用於教學，實際應用應使用 PyTorch 或 TensorFlow 等最佳化函式庫：

```python
from typing import List, Tuple

def conv2d_simple(
    input: List[List[List[List[float]]]],  # [N][InC][H][W]
    weight: List[List[List[List[float]]]],  # [OutC][InC][KH][KW]
    bias: List[float],                      # [OutC]
    stride: Tuple[int, int] = (1, 1),
    padding: Tuple[int, int] = (0, 0)
) -> List[List[List[List[float]]]]:
    """
    簡單的 2D 卷積實作（僅用於教育目的）
    實際應用應該使用最佳化的庫如 PyTorch 或 TensorFlow
    """
    N = len(input)
    InC = len(input[0])
    H = len(input[0][0])
    W = len(input[0][0][0])

    OutC = len(weight)
    KH = len(weight[0][0])
    KW = len(weight[0][0][0])

    SH, SW = stride
    PH, PW = padding

    OH = (H + 2 * PH - KH) // SH + 1
    OW = (W + 2 * PW - KW) // SW + 1

    output = [[[[0.0 for _ in range(OW)] for _ in range(OH)]
                for _ in range(OutC)] for _ in range(N)]

    for n in range(N):
        for out_c in range(OutC):
            for oh in range(OH):
                for ow in range(OW):
                    sum_val = 0.0
                    for kh in range(KH):
                        for kw in range(KW):
                            h_in = oh * SH - PH + kh
                            w_in = ow * SW - PW + kw

                            if 0 <= h_in < H and 0 <= w_in < W:
                                for in_c in range(InC):
                                    sum_val += input[n][in_c][h_in][w_in] * weight[out_c][in_c][kh][kw]

                    output[n][out_c][oh][ow] = sum_val + bias[out_c]

    return output

# 使用範例與測試
if __name__ == "__main__":
    input_tensor = [[[[1.0, 2.0, 3.0, 4.0],
                      [5.0, 6.0, 7.0, 8.0],
                      [9.0, 10.0, 11.0, 12.0],
                      [13.0, 14.0, 15.0, 16.0]]]]

    weight_tensor = [[[[1.0, 0.0, -1.0],
                       [1.0, 0.0, -1.0],
                       [1.0, 0.0, -1.0]]]]

    bias_tensor = [0.0]

    output = conv2d_simple(input_tensor, weight_tensor, bias_tensor, stride=(1, 1), padding=(1, 1))

    print("輸入張量形狀:", len(input_tensor), "x", len(input_tensor[0]), "x", len(input_tensor[0][0]), "x", len(input_tensor[0][0][0]))
    print("輸出張量形狀:", len(output), "x", len(output[0]), "x", len(output[0][0]), "x", len(output[0][0][0]))
    print("輸出結果:")
    for oh in range(len(output[0][0])):
        row = []
        for ow in range(len(output[0][0][0])):
            row.append(f"{output[0][0][oh][ow]:.2f}")
        print(" ".join(row))
```

## 參考文獻

1. AlexNet: https://papers.nips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf
2. EfficientNet: https://arxiv.org/abs/1905.11946
3. 深度學習框架總覽（ML 隨筆）：https://kilong31442.medium.com/%E5%A5%BD%E7%94%A8%E7%9A%84%E6%B7%B1%E5%BA%A6%E5%AD%B8%E7%BF%92cnn%E9%A0%90%E8%A8%93%E7%B7%B4%E6%A8%A1%E5%9E%8B%E6%A1%86%E6%9E%B6%E7%B8%BD%E6%95%B4%E7%90%86-%E5%BE%9Ealexnet%E5%88%B0efficientnet-ml-%E9%9A%A8%E7%AD%86-f2ccb7a65621
