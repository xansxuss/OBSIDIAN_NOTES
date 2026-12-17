---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/bindlessTexture
source: cuda-samples-12.5/Samples/3_CUDA_Features/bindlessTexture/bindlessTexture_kernel.cu
author: NVIDIA
published:
created: 2026-12-11
description: cudaTextureObject/cudaSurfaceObject「無綁定」紋理物件取代舊式全域綁定API，並用GPU kernel逐層產生MipMap鏈
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - BindlessTexture
  - MipMap
  - TextureObject
  - SurfaceObject
---

# 3_CUDA_Features/bindlessTexture 原始碼解析

> 檔案：`bindlessTexture_kernel.cu`。本範例示範 CUDA 的**無綁定（bindless）紋理/表面物件**機制，並用它實作 GPU 端的 MipMap（多層次細化貼圖）鏈自動產生。

## 一、Bindless——紋理物件可以像普通變數一樣傳遞

早期 CUDA 的紋理存取（texture reference）必須先用一組全域的「綁定」API（如 `cudaBindTexture`）把裝置記憶體與一個**編譯期靜態宣告**的紋理符號關聯起來，這個綁定關係是全域狀態、而且數量/型別在編譯時就固定——如果程式需要同時操作多張動態數量的紋理（例如本範例要處理 MipMap 鏈中每一層），舊式 API 會變得笨重。

```cuda
cudaResourceDesc texRes;
memset(&texRes, 0, sizeof(cudaResourceDesc));
// ...設定texRes描述要包裝哪一塊記憶體...
cudaTextureObject_t texInput;
cudaCreateTextureObject(&texInput, &texRes, &texDescr, NULL);   // 建立一個「紋理物件」——就是個普通的handle（整數）

cudaResourceDesc surfRes;
cudaSurfaceObject_t surfOutput;
cudaCreateSurfaceObject(&surfOutput, &surfRes);                  // 同樣建立一個「表面物件」handle

d_mipmap<<<gridSize, blockSize>>>(surfOutput, texInput, width, height);  // 兩個物件都能當作一般函式參數直接傳給kernel
```
`cudaTextureObject_t`／`cudaSurfaceObject_t` 是**無綁定（bindless）紋理物件**——建立後就是一個普通的 handle（本質上是個整數），可以像任何變數一樣自由地當作 kernel 參數傳遞、存放在陣列或結構中，不受編譯期靜態綁定的限制。這讓程式可以在執行期動態建立任意數量的紋理/表面物件（本範例中 MipMap 鏈每一層都動態建立一組），比舊式全域綁定 API 更有彈性，也是目前 CUDA 建議使用的紋理存取方式。

## 二、d_mipmap kernel——每一層由上一層平均縮小產生

```cuda
__global__ void d_mipmap(cudaSurfaceObject_t mipOutput, cudaTextureObject_t mipInput, uint imageW, uint imageH) {
  uint x = blockIdx.x * blockDim.x + threadIdx.x;
  uint y = blockIdx.y * blockDim.y + threadIdx.y;
  float px = 1.0 / float(imageW), py = 1.0 / float(imageH);
  if ((x < imageW) && (y < imageH)) {
    // 用正規化座標取樣4個相鄰像素（2x2區塊）並取平均——正規化座標讓非2的次方尺寸的貼圖也能正確縮小
    float4 color = tex2D<float4>(mipInput, (x+0)*px, (y+0)*py) + tex2D<float4>(mipInput, (x+1)*px, (y+0)*py)
                 + tex2D<float4>(mipInput, (x+1)*px, (y+1)*py) + tex2D<float4>(mipInput, (x+0)*px, (y+1)*py);
    color /= 4.0;
    surf2Dwrite(to_uchar4(color), mipOutput, x * sizeof(uchar4), y);   // 寫入下一層（解析度減半）的輸出
  }
}
```
MipMap 是圖學中常見的技術：為同一張貼圖預先產生一系列解析度逐層減半的版本（第0層為原圖，之後每層長寬各減半），渲染時依物件在畫面上的實際大小自動挑選最合適的層級取樣，避免遠處物件因為使用過高解析度貼圖而產生鋸齒（摩爾紋）。這個 kernel 用 `tex2D<float4>()` 從輸入層（`mipInput`，一個紋理物件）取樣 2×2 共 4 個相鄰像素並取平均，再用 `surf2Dwrite()` 寫入輸出層（`mipOutput`，一個表面物件，解析度是輸入層的一半）——host 端的 `generateMipMaps()` 函式會對 MipMap 鏈的每一層都重複呼叫這個 kernel 一次（`cudaGetMipmappedArrayLevel()` 取得每一層的記憶體區塊），逐層產生整條 MipMap 鏈，把原本通常是圖形 API（OpenGL/Direct3D）才有的功能，用 CUDA 通用運算 kernel 實作出來。

## 三、為何同時用紋理物件讀、表面物件寫

同一個 kernel 需要「讀取上一層、寫入下一層」兩種不同方向的存取：**紋理物件**（`cudaTextureObject_t`）針對讀取最佳化，提供雙線性內插、正規化座標、紋理快取等圖形管線專屬的硬體加速功能（`tex2D<float4>()` 讀取時使用的正規化座標插值即受惠於此）；**表面物件**（`cudaSurfaceObject_t`）則允許一般的讀寫存取（`surf2Dwrite()`），沒有紋理的內插限制，適合當作一般輸出緩衝區。兩者搭配使用，讓這個 kernel 既能利用紋理硬體的取樣內插能力讀取輸入，又能以一般記憶體寫入的方式輸出結果。

## 相關筆記

- 與 0_Introduction 分類中紋理/表面相關範例（如 simpleTexture、simpleSurfaceWrite 系列）同屬紋理記憶體家族，本篇是其「物件導向無綁定」版本與 MipMap 應用的延伸
