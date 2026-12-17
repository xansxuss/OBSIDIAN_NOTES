---
title: CUDA Samples 12.5 範例解析 - 5_Domain_Specific/nbody + FDTD3d + Mandelbrot + marchingCubes + volumeRender + smokeParticles + fluidsGL + p2pBandwidthLatencyTest
source: cuda-samples-12.5/Samples/5_Domain_Specific/nbody/, FDTD3d/, Mandelbrot/, marchingCubes/, volumeRender/, smokeParticles/, fluidsGL/, p2pBandwidthLatencyTest/
author: NVIDIA
published:
created: 2026-12-11
description: N體重力模擬tile分塊優化、FDTD有限差分3D波傳播stencil、Mandelbrot集合雙單精度算術、行進立方體等值面萃取、3D紋理體積渲染、流體/煙霧模擬、多GPU P2P頻寬延遲測試
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/5_Domain_Specific
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - NBodySimulation
  - FiniteDifference
  - Mandelbrot
  - MarchingCubes
  - VolumeRendering
  - FluidSimulation
  - P2P
---

# 5_Domain_Specific/物理模擬與視覺化 系列範例解析

## 一、nbody——重力N體模擬的tile分塊最佳化

```cuda
__device__ vec3Type bodyBodyInteraction(vec3Type ai, ...) { /* 計算兩個星體之間的重力交互作用力 */ }

for (int tile = 0; tile < numTiles; tile++) {
  sharedPos[threadIdx.x] = positions[tile * blockDim.x + threadIdx.x];  // 把一批星體位置載入共享記憶體
  __syncthreads();
  for (counter in this tile) {
    acc = bodyBodyInteraction<T>(acc, bodyPos, sharedPos[counter]);    // 用共享記憶體中的資料，計算自己與這批星體的交互作用
  }
}
```
N 體模擬需要計算每個星體與**所有其他星體**之間的重力交互作用，樸素實作是 `O(n²)` 複雜度，且會對全域記憶體產生大量重複讀取（每個星體都要讀取其他所有星體的位置）。本範例是這個經典 GPU Gems 3 文章「Fast N-Body Simulation with CUDA」的實作：把所有星體依序分成多個「tile（批次）」，每次把一個 tile 的星體位置載入**共享記憶體**，讓同一個區塊內的所有執行緒都重複利用這批已經載入的資料計算交互作用力，再換下一個 tile——這大幅降低對全域記憶體的重複存取，是 `O(n²)` 複雜度問題中「用共享記憶體換取頻寬」的經典最佳化範例，也支援擴展到多 GPU（透過零拷貝記憶體讓多張卡共享星體狀態資料）。

## 二、FDTD3d——三維有限差分時域法波傳播模擬

```cuda
#define RADIUS 4
__constant__ float stencil[RADIUS + 1];   // 差分公式的係數，存在常數記憶體(所有執行緒共用、唯讀、有專屬快取)
__global__ void FiniteDifferencesKernel(float *output, const float *input, ...) {
  __shared__ float tile[...][...];          // 共享記憶體快取當前z-slice附近的2D資料平面
  float infront[RADIUS], behind[RADIUS];     // 暫存器陣列，手動維護z方向前後各RADIUS層的資料(滑動視窗)
}
```
FDTD（Finite-Difference Time-Domain）是數值模擬波動方程（如聲波、電磁波傳播）的經典方法：把連續的波動方程離散化成有限差分公式，在三維網格上逐時間步疊代更新。每個網格點的更新值依賴其周圍一定半徑（`RADIUS`）內的鄰居值（這就是「stencil（模板）」運算，與 [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] 的卷積概念本質相通，只是在 3D 網格上操作）。本範例展示處理三維 stencil 運算的典型最佳化手法：用共享記憶體快取目前處理的 2D 平面（x-y slice）及其鄰域，並用**暫存器陣列**手動維護沿 z 方向、半徑範圍內的「滑動視窗」資料（`infront`/`behind`），讓每次往 z 方向推進一層時，只需要讀入一個新的平面、捨棄一個最舊的平面，而非每層都重新讀取整個 3D 鄰域。

## 三、Mandelbrot——曼德博集合與雙單精度算術提升縮放精度

```cuda
__global__ void Mandelbrot0(uchar4 *dst, ...);     // 單精度版本
__global__ void MandelbrotDS0(uchar4 *dst, ...) {    // 雙單精度(double-single)版本
  dsadd(xPos0, xPos1, xPos0, xPos1, xOff0, xOff1);    // 用兩個float模擬出比單一float更高精度的加法運算
}
```
曼德博集合／朱利亞集合的視覺化需要反覆疊代一個簡單的複數方程，判斷每個像素點對應的複數是否發散——當使用者持續放大（zoom in）畫面深入碎形細節時，座標值之間的微小差異會越來越難被單精度浮點數（float，約 7 位有效數字）正確表示，導致影像出現失真的區塊瑕疵。本範例展示 **「雙單精度（double-single）」算術**這個精巧技巧：用**兩個**單精度浮點數組合起來，模擬出介於單精度與雙精度之間的更高精度（透過 `dsadd`／`dsmul` 等手動實作的「高精度加法/乘法」函式，利用兩個浮點數分別儲存「主要部分」與「誤差修正部分」），讓程式在不一定需要原生雙精度硬體支援的情況下，仍能大幅延伸可放大的深度範圍——這是數值計算中「軟體模擬更高精度」的經典技巧範例。

## 四、marchingCubes——用Thrust前綴和做串流壓縮萃取等值面

```cuda
classifyVoxel<<<grid, threads>>>(voxelVerts, voxelOccupied, volume, ...);   // 判斷每個體素(voxel)是否被等值面穿過，若是則算出會產生幾個三角形頂點
// ...用thrust::exclusive_scan對voxelOccupied做前綴和，得出每個"有效"體素應該被壓縮到輸出陣列的哪個位置...
compactVoxels<<<...>>>(...);     // 串流壓縮(stream compaction)：只保留真正需要處理的體素，捨棄空的
generateTriangles<<<...>>>(...); // 對每個有效體素，依照查找表產生實際的三角形頂點
```
行進立方體（Marching Cubes）演算法從一個三維純量場（如 CT 掃描資料、化學分子的電子密度場）中萃取出等值面（isosurface，所有場值等於某個閾值的點構成的曲面），轉換成三角形網格。由於整個 3D 網格中，只有少部分體素真正被等值面穿過（大部分體素完全在等值面內部或外部，不產生任何三角形），直接對所有體素都平行處理會浪費大量運算在「不會產生任何輸出」的體素上。本範例用 **Thrust 的 `exclusive_scan`（前綴和）**實作**串流壓縮（stream compaction）**：先標記每個體素是否「有效」（會產生輸出），再用前綴和算出每個有效體素在最終輸出陣列中的確切位置，把稀疏的有效資料壓縮成連續緊密排列——這是 [[CUDA125-SMP-2Concepts-15-SortScan]] 介紹的 scan 演算法在「過濾稀疏資料」場景的經典應用模式。

## 五、volumeRender——3D紋理體積渲染（光線投射法）

本範例展示體積渲染（volume rendering）的基本技術：把三維純量場資料（如醫學影像的 CT/MRI 掃描體）儲存成 **3D 紋理**，對畫面上每個像素，從觀察點沿著視線方向投射一條射線（ray casting）穿過這個 3D 紋理體積，沿途取樣多個點的密度值與對應的顏色/透明度（透過一張「轉換函數」查找表決定），依序做 alpha 混合累積，最終得到該像素看到的半透明體積效果——這讓使用者能夠「看穿」原本只能看到外表面的資料，呈現內部結構的半透明視覺化效果，是醫學影像視覺化等領域的標準技術，也延伸了 [[CUDA125-SMP-3Features-02-bindlessTexture]] 介紹的紋理物件在 3D 體積資料上的應用。

## 六、smokeParticles + fluidsGL——粒子系統與流體模擬的GPU加速

`smokeParticles` 用大量粒子模擬煙霧的流動，並額外實作「半角度切片（half-angle slicing）」技巧來計算體積陰影效果（讓煙霧本身能遮擋光線、產生自身投射的陰影，增加視覺真實感）；其中粒子的深度排序（決定半透明粒子的繪製順序，正確的 alpha 混合需要由遠到近排序）使用 **Thrust 的排序函式**完成——這與 [[CUDA125-SMP-2Concepts-15-SortScan]] 中介紹的排序演算法選擇思路一致：排序本身不是這個範例的重點，直接呼叫現成、經過最佳化的 Thrust 排序比自己重新實作更務實。`fluidsGL` 則用 **cuFFT** 實作「穩定流體（Stable Fluids）」演算法——流體的 Navier-Stokes 方程中，有一個「讓速度場保持無散度（incompressible）」的投影步驟，透過轉換到頻域處理能大幅簡化計算，這是 [[CUDA125-SMP-4Libraries-05-CUFFTFamily]] 介紹的頻域方法技巧在流體模擬領域的另一個應用實例。

## 七、p2pBandwidthLatencyTest——系統化量測多GPU P2P頻寬與延遲

本範例有系統地測量系統中每一對 GPU 裝置之間，在**啟用 P2P（Peer-to-Peer）直接存取**與**不啟用 P2P（需經過host中轉）**兩種情境下的記憶體傳輸頻寬與延遲，產生一份完整的裝置對裝置效能矩陣報告——這是 [[CUDA125-SMP-0Intro-07-simpleP2P]] 介紹的 P2P 機制的系統化效能驗證工具，幫助開發者在設計多 GPU 應用程式（如本系列 `conjugateGradientMultiDeviceCG`）前，先了解自己系統實際的多 GPU 互連拓樸與效能特性（例如是否有 NVLink 高速互連、PCIe 拓樸對頻寬的影響），據此決定如何切分工作負載。

## 相關筆記

- [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]]（stencil/卷積運算的2D基礎，FDTD3d是其3D延伸且加入z方向滑動視窗暫存器技巧）
- [[CUDA125-SMP-2Concepts-15-SortScan]]（Thrust掃描/排序演算法基礎，marchingCubes的串流壓縮與smokeParticles的粒子排序都是其具體應用）
- [[CUDA125-SMP-4Libraries-05-CUFFTFamily]]（頻域方法基礎，fluidsGL是cuFFT在流體模擬領域的應用）
- [[CUDA125-SMP-0Intro-07-simpleP2P]]（P2P機制基礎，p2pBandwidthLatencyTest是其系統化效能量測工具）
