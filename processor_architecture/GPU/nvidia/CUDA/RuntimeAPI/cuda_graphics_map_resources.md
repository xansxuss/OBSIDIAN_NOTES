# cudaGraphicsMapResources 筆記

## 用途

將圖形資源的存取權從圖形端（EGL、OpenGL、Vulkan 等）交給 CUDA，使 CUDA 核心可以讀寫資料。映射（map）期間，圖形 API 不可存取該資源。

## 函式原型

```c
cudaError_t cudaGraphicsMapResources(
    int count,
    cudaGraphicsResource_t *resources,
    cudaStream_t stream = 0);
```

## 參數

| 參數 | 說明 |
|------|------|
| `count` | `resources` 陣列中的資源數量。 |
| `resources` | 要映射的 `cudaGraphicsResource_t` 陣列。 |
| `stream` | 映射操作所在的 CUDA stream，預設為 `0`（預設 stream）。 |

## 映射期間的規則

- CUDA 可以讀寫該資源。
- 圖形 API 不可存取，否則為未定義行為或錯誤。
- 在 `cudaGraphicsUnmapResources` 之前，不可讓圖形端寫入同一張影像，否則會有競爭條件。

## 映射後取得資料的函式

| 函式 | 用途 |
|------|------|
| `cudaGraphicsResourceGetMappedEglFrame` | 取得 EGL 影像的 `cudaEglFrame`（含 pitch 或 array 指標）。 |
| `cudaGraphicsSubResourceGetMappedArray` | 取得 CUDA array，可供 texture 或 surface 使用。 |
| `cudaGraphicsResourceGetMappedPointer` | 取得裝置線性記憶體指標（適用於部分資源類型）。 |

## 標準流程

```c
// 初始化（通常只做一次）
cudaGraphicsResource_t res;
cudaGraphicsEGLRegisterImage(&res, eglImage, cudaGraphicsRegisterFlagsReadOnly);

// 每一幀
cudaGraphicsMapResources(1, &res, stream);

cudaEglFrame frame;
cudaGraphicsResourceGetMappedEglFrame(&frame, res, 0, 0);
myKernel<<<grid, block, 0, stream>>>(frame /* 依實際參數傳入 */);

cudaGraphicsUnmapResources(1, &res, stream);

// 結束
cudaGraphicsUnregisterResource(res);
```

## 注意事項

1. **同步**：Map 與 Unmap 會排入指定的 stream。同一 stream 上的核心會自動依序執行；若使用不同 stream，須以 event 或同步點確保順序。
2. **錯誤檢查**：每個呼叫都應檢查回傳值，並以 `cudaGetErrorString` 輸出訊息。
3. **效能**：Map 與 Unmap 每幀執行即可，註冊與取消註冊應避免每幀進行。

## 相關筆記

- 註冊與限制見 `cuda_graphics_egl_register_image.md`。
