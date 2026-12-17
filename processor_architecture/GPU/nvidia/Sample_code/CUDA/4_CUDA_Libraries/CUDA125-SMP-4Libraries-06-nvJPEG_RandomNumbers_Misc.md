---
title: CUDA Samples 12.5 範例解析 - 4_CUDA_Libraries/nvJPEG + nvJPEG_encoder + MersenneTwisterGP11213 + oceanFFT + randomFog + lineOfSight
source: cuda-samples-12.5/Samples/4_CUDA_Libraries/nvJPEG/, nvJPEG_encoder/, MersenneTwisterGP11213/, oceanFFT/, randomFog/, lineOfSight/
author: NVIDIA
published:
created: 2026-12-11
description: nvJPEG硬體加速JPEG編解碼、CURAND的MT19937梅森旋轉演算法、cuFFT驅動海洋波浪模擬、偽隨機vs準隨機數生成器比較、Thrust實作視線可見性演算法
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/4_CUDA_Libraries
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - nvJPEG
  - CURAND
  - MersenneTwister
  - cuFFT
  - Thrust
  - LineOfSight
---

# 4_CUDA_Libraries/nvJPEG + CURAND + 其他函式庫應用範例解析

## 一、nvJPEG + nvJPEG_encoder——硬體加速JPEG編解碼

```cpp
// 解碼
nvjpegDecoderCreate(params.nvjpeg_handle, NVJPEG_BACKEND_DEFAULT, &params.nvjpeg_decoder);
nvjpegDecoderStateCreate(params.nvjpeg_handle, params.nvjpeg_decoder, &params.nvjpeg_decoupled_state);
nvjpegDecode(params.nvjpeg_handle, params.nvjpeg_state, data, length, output_format, &imgdesc, stream);  // 單張解碼
// batched模式：一次呼叫解碼多張JPEG影像

// 編碼
nvjpegEncoderParamsSetSamplingFactors(encode_params, NVJPEG_CSS_420, NULL);   // 設定色度抽樣比例(常見的4:2:0等)
nvjpegEncodeImage(nvjpeg_handle, encoder_state, encode_params, &d_image, input_format, image_width, image_height, stream);
nvjpegEncodeRetrieveBitstream(nvjpeg_handle, encoder_state, output_buffer, &length, stream);
```
`nvJPEG` 是 NVIDIA 專門針對 JPEG 影像編解碼設計的 GPU 加速函式庫——JPEG 編解碼涉及 DCT 轉換（可對照 [[CUDA125-SMP-2Concepts-07-dct8x8]] 的手寫 DCT kernel）、量化、霍夫曼編碼等多個步驟，用 GPU 平行處理這整套流程，能比 CPU 端的傳統 JPEG 函式庫快上許多倍，特別適合需要大量處理影像資料的場景（如資料中心影像/影片處理流水線、深度學習訓練資料前處理）。`nvJPEG` 範例示範解碼，支援單張與**批次（batched）**模式（一次呼叫解碼多張影像，與本系列其他 Batched API 如 `cublasSgemmBatched` 同樣的設計思路）；`nvJPEG_encoder` 則展示反向流程——編碼，可設定輸出的色度抽樣比例（如 4:2:0、4:2:2 等常見 JPEG 壓縮格式參數）來權衡壓縮率與影像品質。

## 二、MersenneTwisterGP11213——CURAND的梅森旋轉演算法

```cpp
curandCreateGenerator(&prngGPU, CURAND_RNG_PSEUDO_MTGP32);     // 建立一個「梅森旋轉」亂數產生器(裝置端)
curandCreateGeneratorHost(&prngCPU, CURAND_RNG_PSEUDO_MTGP32);  // 同一演算法的host端版本，用於結果比對驗證
```
延續 [[CUDA125-SMP-2Concepts-04-MonteCarlo]] 介紹的 CURAND Host/Device API 兩種使用模式，本範例聚焦展示 **`CURAND_RNG_PSEUDO_MTGP32`**——這是梅森旋轉演算法（Mersenne Twister）針對 GPU 平行產生最佳化過的一個變體（GP11213 為其具體參數配置的代稱）。梅森旋轉以其極長的週期（標準版本週期達 2^19937-1）與優良的統計均勻性著稱，是許多需要高品質偽隨機數的科學計算、模擬應用偏好的演算法；本範例同時建立 GPU 端與 CPU 端的產生器實例，用於交叉驗證兩者產生的數列是否一致，確保 GPU 平行化版本的正確性。

## 三、oceanFFT——用cuFFT模擬海洋波浪高度場

```cuda
__global__ void generateSpectrumKernel(float2 *h0, float2 *ht, ...);  // 依頻譜模型(如Phillips頻譜)產生某時刻的波浪頻域表示
// ...呼叫cufftExecC2C()把頻域表示轉換回空間域，得到該時刻的海面高度場...
```
海洋表面的波浪模擬，在圖形學中常用**頻譜方法（spectral method）**：不直接在空間域模擬複雜的流體方程，而是依據海洋波浪的統計頻譜模型（如 Phillips 頻譜，描述不同頻率的波浪能量分布），在**頻域**中產生隨時間演化的波浪表示，再透過一次反向 FFT（`cufftExecC2C` 或類似函式）轉換回空間域，得到當下時刻整個海面的高度場，供 OpenGL 渲染。這是 [[CUDA125-SMP-4Libraries-05-CUFFTFamily]] 介紹的 cuFFT 頻域轉換技巧，應用在圖形學即時模擬場景的具體實例——與頻域卷積的差別在於，這裡 FFT 不是用來加速卷積運算，而是直接作為波浪生成模型數學形式的一部分。

## 四、randomFog——偽隨機 vs 準隨機數生成器的視覺化比較

```cpp
curandCreateGenerator(&m_prng, CURAND_RNG_PSEUDO_XORWOW);         // 偽隨機數生成器(PRNG)
curandCreateGenerator(&m_qrng, CURAND_RNG_QUASI_SOBOL32);          // 準隨機數生成器(QRNG, Sobol序列)
curandCreateGenerator(&m_sqrng, CURAND_RNG_QUASI_SCRAMBLED_SOBOL32); // 加擾版Sobol序列
curandGenerateUniform(*m_pCurrent, m_d_samples, m_nSamplesBatchActual);
```
本範例延續 [[CUDA125-SMP-2Concepts-04-MonteCarlo]] 中介紹的「P（偽隨機）vs Q（準隨機）」這條正交軸，用「模擬霧氣中的粒子散布」這個視覺化場景直觀呈現兩者的差異：**偽隨機數**（如 XORWOW 演算法）追求的是「看起來統計上不可預測、不相關」；**準隨機數**（Sobol 序列）追求的則是在多維空間中**盡可能均勻地填滿**取樣空間（低差異序列），避免偽隨機數可能出現的局部聚集或空隙——對於蒙地卡羅積分這類應用，準隨機數通常能用較少的取樣點達到更快的收斂速度，但代價是序列本身彼此高度相關（不適合需要「獨立同分布」假設的統計檢定場景）。加擾（scrambled）版本的 Sobol 序列則是為了緩解原始 Sobol 序列在某些維度上可能出現的規律性問題。

## 五、lineOfSight——用Thrust的inclusive_scan實作視線可見度演算法

```cuda
thrust::device_vector<float> d_angles(ray.length);
// ...對射線上每個點，計算從觀察點望向它所需要的「仰角」...
thrust::inclusive_scan(d_angles.begin(), d_angles.end(), d_scannedAngles.begin(), thrust::maximum<float>());
// ...比較每個點自己的仰角，與目前為止（含自己）所有點中的「最大仰角」是否相等，若相等代表視線未被遮擋，該點可見...
```
視線可見度（Line of Sight）問題：給定一個高度圖與一條從觀察點出發的射線，判斷射線上哪些點能被觀察點直接看見（沒有被中間更高的地形遮擋）。本範例展示一個巧妙的平行化解法：先算出射線上每個點相對觀察點的**仰角**，接著對這一串仰角做 **inclusive scan（前綴掃描）**，但掃描運算子不是常見的加法，而是 `thrust::maximum<float>()`——也就是每個位置的掃描結果，是「從起點到目前為止所有仰角中的最大值」。這樣一來，只要比較「某點自己的仰角」是否等於「掃描結果在該點的值」，就能立即判斷這個點是否可見（如果前面有仰角更高的點擋住視線，掃描結果會是那個更高的值，與自己的仰角不相等，代表被遮擋）——這把一個看似需要「依序檢查前面是否有更高障礙物」的循序問題，轉換成一次平行前綴掃描就能解決，是 [[CUDA125-SMP-2Concepts-15-SortScan]] 中 Hillis-Steele scan 技巧的巧妙應用實例，也示範了 Thrust 函式庫（而非手寫 scan kernel）處理這類前綴運算的簡潔性。

## 相關筆記

- [[CUDA125-SMP-2Concepts-07-dct8x8]]（DCT轉換手寫實作，nvJPEG內部編解碼同樣仰賴DCT這類頻域轉換）
- [[CUDA125-SMP-2Concepts-04-MonteCarlo]]（CURAND Host/Device API與P/Q兩種隨機數生成器的基礎介紹，MersenneTwisterGP11213與randomFog是其延伸應用）
- [[CUDA125-SMP-4Libraries-05-CUFFTFamily]]（cuFFT頻域轉換基礎，oceanFFT是其在圖形學模擬場景的應用）
- [[CUDA125-SMP-2Concepts-15-SortScan]]（Hillis-Steele掃描演算法基礎，lineOfSight是其「用maximum取代加法」的巧妙變體應用）
