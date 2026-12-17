---
title: CUDA Samples 12.5 範例解析 - 5_Domain_Specific/simpleGL + simpleGLES系列 + postProcessGL + volumeFiltering + nbody_opengles/screen + fluidsGLES
source: cuda-samples-12.5/Samples/5_Domain_Specific/simpleGL/, simpleGLES/, simpleGLES_EGLOutput/, simpleGLES_screen/, postProcessGL/, volumeFiltering/, nbody_opengles/, nbody_screen/, fluidsGLES/
author: NVIDIA
published:
created: 2026-12-11
description: CUDA與OpenGL/OpenGL ES互通的核心模式——註冊/映射/操作/解除映射緩衝區或紋理，涵蓋頂點緩衝區修改、3D表面寫入、後處理、以及嵌入式平台無X11顯示的EGLOutput/screen輸出變體
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/5_Domain_Specific
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - OpenGLInterop
  - OpenGLES
  - GraphicsInterop
  - EGLOutput
---

# 5_Domain_Specific/CUDA-OpenGL/GLES 互通 系列範例解析

> 這批範例共同示範 **CUDA 與 OpenGL（及其嵌入式版本 OpenGL ES）之間的圖形互通（Graphics Interop）**機制——讓 CUDA 能直接讀寫 OpenGL 的緩衝區（頂點緩衝、紋理），不需要透過 CPU 端中轉複製，實現「CUDA 計算、OpenGL 渲染」的高效率協作流程。

## 一、核心互通模式：註冊 → 映射 → CUDA操作 → 解除映射 → OpenGL渲染

```cuda
cudaGraphicsGLRegisterBuffer(&cuda_vbo_resource, vbo, vbo_res_flags);   // 把一個OpenGL緩衝區物件(VBO)註冊給CUDA

// 每一幀的處理迴圈：
cudaGraphicsMapResources(1, &cuda_vbo_resource, 0);                                   // 把資源「映射」給CUDA獨佔存取（這段期間OpenGL不應該同時存取）
cudaGraphicsResourceGetMappedPointer((void **)&dptr, &num_bytes, cuda_vbo_resource);  // 取得一個CUDA kernel能直接讀寫的裝置指標
kernel<<<grid, block>>>(dptr, ...);                                                     // CUDA kernel直接修改這塊緩衝區的內容（如頂點位置）
cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0);                                  // 解除映射，把控制權交還給OpenGL
// ...接著OpenGL直接用這個VBO渲染，看到的就是CUDA kernel剛寫入的最新結果...
```
`simpleGL` 展示了這整套流程最基本、最具代表性的用法：CUDA kernel 直接修改一個 OpenGL 頂點緩衝區（VBO）中儲存的頂點位置資料（例如依照時間產生一個波浪起伏的動畫網格），接著 OpenGL 不需要任何額外的資料複製，直接用這個被 CUDA 更新過的緩衝區渲染畫面——整個「計算」與「顯示」之間的資料流完全留在 GPU 記憶體內，避免了「CUDA 算完 → 複製回 host → 複製進 OpenGL 緩衝區」這種繞一大圈、浪費頻寬與延遲的笨拙做法。`cudaGraphicsMapResources()`／`cudaGraphicsUnmapResources()` 這一組「映射/解除映射」的呼叫，確保同一時間只有 CUDA 或 OpenGL 其中一方在存取這塊共享資源，避免兩者同時讀寫造成的競爭問題。

## 二、simpleGLES + 變體——嵌入式平台的OpenGL ES版本

`simpleGLES` 示範同樣的互通模式套用在 **OpenGL ES**（OpenGL 的嵌入式精簡版本，常見於行動裝置、車用系統、Jetson 等嵌入式平台）上——API 細節略有差異，但核心的註冊/映射/操作/解除映射流程完全相同。由於嵌入式平台往往沒有傳統桌面環境的視窗系統（X11），`simpleGLES_EGLOutput` 進一步展示如何透過 **EGLOutput 機制搭配 DRM（Direct Rendering Manager）函式庫**，繞過視窗系統、直接把渲染結果輸出到顯示器；`simpleGLES_screen` 則用另一種嵌入式平台專屬的顯示輸出路徑達成類似目的——這三篇差異只在於「渲染結果最終如何顯示到螢幕上」這個與 CUDA 運算本身無關的平台相依細節，CUDA-GL 互通的核心邏輯完全一致。`nbody_opengles`／`nbody_screen` 同樣是 [[CUDA125-SMP-5Domain-04-PhysicsSimulationFamily]] 中 N 體模擬範例的嵌入式顯示後端變體（拿掉了桌面版本的使用者互動功能），`fluidsGLES` 則是流體模擬範例的 OpenGL ES 顯示後端變體——這些「平台變體」範例的核心演算法與其桌面對應版本完全相同，差異純粹在於圖形 API 與顯示輸出路徑的選擇。

## 三、volumeFiltering——3D紋理的Surface Write互通

```cuda
surf3Dwrite(output, volumeTexOut, x * sizeof(VolumeType), y, z);   // 直接把濾波後的結果寫入一個3D Surface Object
```
延續 [[CUDA125-SMP-5Domain-04-PhysicsSimulationFamily]] 介紹的 volumeRender 3D 紋理體積渲染，本範例進一步示範如何對 3D 體積資料做**濾波處理**（如 3D 高斯模糊，用於降噪或產生更平滑的體積視覺化效果），並用 `surf3Dwrite()`（可對照 [[CUDA125-SMP-3Features-02-bindlessTexture]] 的 Surface Object 概念）把濾波結果直接寫入一個能被 OpenGL 後續渲染使用的 3D 紋理，展示 Surface Object 這種「可寫入的紋理」機制在 3D 體積資料互通場景中的應用。

## 四、postProcessGL——CUDA作為OpenGL渲染結果的後製濾鏡

本範例展示一個常見的圖形應用模式：先讓 OpenGL 把 3D 場景渲染到一個緩衝區（而非直接顯示到螢幕），接著把這個渲染結果透過互通機制交給 CUDA 做**後製處理**（例如模糊、色調映射、邊緣偵測等影像效果，可結合本系列 [[CUDA125-SMP-5Domain-02-ImageProcessingFilters]] 介紹的各種濾波技巧），處理完後再顯示最終結果——這正是現代遊戲引擎／圖形應用中「後製特效管線（post-processing pipeline）」的簡化示範：渲染與特效處理分離成兩個階段，特效階段可以借助 CUDA 更靈活、更通用的平行運算能力，而不侷限於 OpenGL 著色器語言（GLSL）能表達的運算型態。

## 相關筆記

- [[CUDA125-SMP-5Domain-04-PhysicsSimulationFamily]]（nbody/fluidsGL/volumeRender的核心演算法，本篇是其OpenGL/GLES互通機制與嵌入式平台顯示變體的補充）
- [[CUDA125-SMP-5Domain-02-ImageProcessingFilters]]（各種影像濾波技巧，postProcessGL是其應用於即時渲染後製特效管線的場景）
- [[CUDA125-SMP-3Features-02-bindlessTexture]]（Surface Object可寫入紋理的基礎概念，volumeFiltering是其3D版本的互通應用）
