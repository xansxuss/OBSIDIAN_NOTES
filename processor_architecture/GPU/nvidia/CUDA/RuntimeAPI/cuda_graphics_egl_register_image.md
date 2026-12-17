# cudaGraphicsEGLRegisterImage 筆記

## 用途

將由 EGL 建立的 `EGLImageKHR` 註冊為 CUDA 可用的圖形資源（`cudaGraphicsResource_t`），讓 CUDA 核心能直接存取影像資料，避免額外的記憶體複製（零拷貝）。

## 函式原型

```c
cudaError_t cudaGraphicsEGLRegisterImage(
    cudaGraphicsResource_t *resource,
    EGLImageKHR image,
    unsigned int flags);
```

## 參數

| 參數 | 說明 |
|------|------|
| `resource` | 輸出參數。成功後寫入代表此影像的控制代碼。 |
| `image` | 由 `eglCreateImageKHR` 建立的 `EGLImageKHR`，需支援 `EGL_KHR_image_base`。 |
| `flags` | 存取旗標，見下表。 |

## flags 可用值

| 旗標 | 意義 |
|------|------|
| `cudaGraphicsRegisterFlagsNone` | 無限制，CUDA 可讀可寫。 |
| `cudaGraphicsRegisterFlagsReadOnly` | 只讀，CUDA 不會修改內容。 |
| `cudaGraphicsRegisterFlagsWriteDiscard` | 只寫，寫入前原內容會被丟棄，驅動程式可據此最佳化。 |
| `cudaGraphicsRegisterFlagsSurfaceLoadStore` | 允許以 surface 方式讀寫（`surf2Dread`、`surf2Dwrite`）。 |
| `cudaGraphicsRegisterFlagsTextureGather` | 允許使用 texture gather 指令存取。 |

只讀取相機影像做運算時用 `ReadOnly`；需要寫回結果時用 `None` 或 `WriteDiscard`。

## 使用限制

- 主要用於 Linux 與 Android，常見於 NVIDIA Jetson 的相機與影像管線。
- EGL display 與 CUDA 所用的 GPU 必須相容。
- 註冊後，`EGLImageKHR` 的生命週期仍由應用程式管理。在取消註冊前，不可呼叫 `eglDestroyImageKHR`。
- 釋放順序：`cudaGraphicsUnregisterResource` → `eglDestroyImageKHR`，顛倒會出錯。

## 建議用法

- EGLImage 固定不變時，於初始化階段註冊一次，之後每幀只做 Map 與 Unmap。
- 每幀重複註冊與取消註冊成本高，應避免。

## 相關筆記

- 映射與存取流程見 `cuda_graphics_map_resources.md`。
