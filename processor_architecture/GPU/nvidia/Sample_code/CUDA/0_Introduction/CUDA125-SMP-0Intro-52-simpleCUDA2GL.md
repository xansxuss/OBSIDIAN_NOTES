---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleCUDA2GL
source: cuda-samples-12.5/Samples/0_Introduction/simpleCUDA2GL/main.cpp, simpleCUDA2GL.cu
author: NVIDIA
published:
created: 2026-12-11
description: CUDA/OpenGL互通範例，用cudaGraphicsGLRegisterBuffer將OpenGL PBO註冊給CUDA直接寫入，省去CPU回傳複製
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - OpenGLInterop
  - PBO
---

# 0_Introduction/simpleCUDA2GL 原始碼解析（0_Introduction 分類最後一篇）

> 檔案：`main.cpp`（OpenGL 顯示與視窗邏輯）＋ `simpleCUDA2GL.cu`（CUDA kernel，產生畫面資料）。本篇示範 **CUDA 與 OpenGL 互通（interop）** 的核心機制——讓 CUDA 直接寫入 OpenGL 的緩衝物件，再由 OpenGL 顯示，避免資料在 GPU 與 CPU 之間往返複製。此為純 OpenGL 顯示應用（需視窗環境與 OpenGL/GLUT/GLEW 函式庫），本機無顯示環境下僅做原始碼層級解析，不實際執行驗證。

## 一、kernel 本身相當單純——重點在資料流不在運算

```cuda
__global__ void cudaProcess(unsigned int *g_odata, int imgw) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  uchar4 c4 = make_uchar4((x & 0x20) ? 100 : 0, 0, (y & 0x20) ? 100 : 0, 0);
  g_odata[y * imgw + x] = rgbToInt(c4.z, c4.y, c4.x);  // 棋盤格圖樣
}
```
kernel 本身只是依座標產生一個簡單的棋盤格圖樣，寫入 `g_odata` 這塊緩衝區——這篇範例的技術重點完全不在運算複雜度，而在於 **這塊 `g_odata` 緩衝區本身就是 OpenGL 的 Pixel Buffer Object（PBO）**，CUDA 直接寫入它，OpenGL 直接讀它來顯示，中間不經過任何 CPU 端記憶體複製。

## 二、PBO 建立與向 CUDA 註冊——互通的起點

```cpp
void createPBO(GLuint *pbo, struct cudaGraphicsResource **pbo_resource) {
  glGenBuffers(1, pbo);
  glBindBuffer(GL_ARRAY_BUFFER, *pbo);
  glBufferData(GL_ARRAY_BUFFER, size_tex_data, data, GL_DYNAMIC_DRAW);  // OpenGL配置緩衝區
  glBindBuffer(GL_ARRAY_BUFFER, 0);

  checkCudaErrors(cudaGraphicsGLRegisterBuffer(
      pbo_resource, *pbo, cudaGraphicsMapFlagsWriteDiscard));  // 向CUDA註冊這塊OpenGL緩衝區
}
```
先用標準 OpenGL 函式 `glGenBuffers`/`glBufferData` 配置一塊緩衝區（PBO），接著用 `cudaGraphicsGLRegisterBuffer()` 把這塊**原本屬於 OpenGL 的記憶體**註冊給 CUDA 認識，取得一個 `cudaGraphicsResource` 控制代碼。`cudaGraphicsMapFlagsWriteDiscard` 旗標告訴驅動程式「CUDA 這端只會寫入、不需保留舊內容」，讓驅動程式能做額外最佳化。

## 三、每一幀的 map → 寫入 → unmap 循環

```cpp
// 每一幀渲染迴圈：
cudaGraphicsMapResources(1, &cuda_pbo_dest_resource, 0);       // 把PBO映射進CUDA可存取的位址空間
cudaGraphicsResourceGetMappedPointer((void **)&out_data, &num_bytes, cuda_pbo_dest_resource);  // 取得裝置指標
launch_cudaProcess(grid, block, sbytes, out_data, width);       // CUDA kernel直接寫入PBO記憶體
cudaGraphicsUnmapResources(1, &cuda_pbo_dest_resource, 0);      // 解除映射，交還給OpenGL

glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo_dest);
glTexSubImage2D(...);                                            // OpenGL把PBO內容上傳成紋理並顯示
```
這組 `map → 取指標 → kernel寫入 → unmap` 的四步循環是 CUDA/OpenGL 互通的標準模式：**map 期間**該緩衝區由 CUDA 獨佔存取（OpenGL 不應同時操作它），kernel 寫入完成後 **unmap** 立刻交還給 OpenGL，讓 OpenGL 把同一塊緩衝區的內容（不需複製）當作紋理資料顯示出來。整個流程中，產生的影像資料**從頭到尾都留在 GPU 顯示記憶體內**，CPU 端完全不參與影像資料的搬移。

## 四、與其他記憶體互通機制的對照

這個 `cudaGraphicsResource` 的註冊/映射模式，與整個 0_Introduction 系列中其他「打通不同記憶體域」的機制相比，是同一設計哲學的延伸：
- `simpleIPC`（P2P/IPC 系列）打通**不同行程**之間的 GPU 記憶體共享
- `vectorAddMMAP`（[[CUDA125-SMP-0Intro-39-vectorAddMMAP]]）打通**虛擬位址空間**與多顆實體 GPU 之間的映射
- `simpleCUDA2GL`（本篇）打通 **CUDA 計算結果**與 **OpenGL 顯示管線**之間的資料流

三者的共通模式都是「向對方 API 註冊/宣告一塊記憶體，取得一個可映射/可存取的控制代碼，再依需要 map/unmap」——這正是 CUDA 生態系中處理跨邊界記憶體共享問題的一貫手法。

## 五、extern "C" 的角色——與前面筆記的呼應

```cpp
extern "C" void launch_cudaProcess(dim3 grid, dim3 block, int sbytes,
                                   unsigned int *g_odata, int imgw) {
  cudaProcess<<<grid, block, sbytes>>>(g_odata, imgw);
}
```
`.cu` 檔案把啟動 kernel 的包裝函式宣告為 `extern "C"`，讓 `main.cpp`（一般 C++ 編譯單元，透過 OpenGL/GLUT 標頭檔）能呼叫它而不受 C++ 名稱修飾影響——這與 [[CUDA125-SMP-0Intro-24-cppIntegration]] 介紹的「`.cu` 與 `.cpp` 分離編譯、用 `extern "C"` 跨越語言邊界」手法完全一致，證實這套模式不只用於單純的數值運算程式，也同樣適用於這種結合圖形顯示的複合應用程式架構。

## 六、0_Introduction 分類總結

本篇是 `0_Introduction` 分類 53 篇範例的最後一篇。這個分類完整涵蓋了 CUDA 程式設計的基礎骨架：從最初階的向量加法、記憶體管理，到 stream/event 非同步執行、多 GPU 與 P2P/IPC、cooperative groups 與裝置端同步、texture/surface 完整家族、原子操作與 warp 層級投票指令、Driver API 與 Runtime API 的對應關係、NVRTC 執行期編譯、C++ 模板與 CUDA 限制的折衝手法、虛擬記憶體管理 API，最後到與圖形 API 互通——構成了後續 `1_Utilities`、`2_Concepts_and_Techniques` 等進階分類的共同知識基礎。

## 相關筆記

- [[CUDA125-SMP-0Intro-24-cppIntegration]]（extern "C" 跨語言邊界的基礎手法）
- [[CUDA125-SMP-0Intro-39-vectorAddMMAP]]（另一種記憶體映射/註冊的互通模式）
- [[CUDA125-SMP-0Intro-15-simpleTexture]]（本分類另一條「GPU顯示相關」主題線）
