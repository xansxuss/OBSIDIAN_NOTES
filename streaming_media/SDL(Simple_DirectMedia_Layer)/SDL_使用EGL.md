---
title: SDL 使用 EGL
source:
author:
published:
created: 2026-10-30
description: SDL2 改用 EGL 取代 GLX/WGL 建立 OpenGL ES context，並取得原生 EGL 物件供 EGLImage 零拷貝顯示使用。
categorization: streaming_media/SDL(Simple_DirectMedia_Layer)
tags:
  - SDL
  - EGL
  - OpenGLES
  - EGLImage
  - zero-copy
  - Jetson
---

# SDL 使用 EGL

> SDL 在桌面平台預設走 GLX（X11）或 WGL（Windows）。要改用 EGL，必須在**建立視窗之前**設定好屬性。

相關筆記：[[SDL2.0教學]]、[[SDL各版本最大差異]]、[[EGLImage]]、[[EGLStream]]、[[NvEglRenderer與GPU記憶體渲染]]、[[NvBufSurface]]、[[nveglglessink]]、[[zerocopy_pipeline_in_cuda]]

## 1. 整體流程

| 階段 | 動作 | 原因 |
|---|---|---|
| ① 初始化 | `SDL_Init(SDL_INIT_VIDEO)` | 載入視訊後端 |
| ② 設定屬性 | `SDL_GL_CONTEXT_EGL=1`、指定 GLES 版本 | 通知 SDL 用 EGL 取代 GLX |
| ③ 建立視窗 | 加上 `SDL_WINDOW_OPENGL` | 視窗才會綁定 EGL surface |
| ④ 建立 context | `SDL_GL_CreateContext` | SDL 內部呼叫 `eglCreateContext` |
| ⑤ 取得原生物件 | `eglGetCurrentDisplay()` 等 | 供 EGLImage、CUDA interop 使用 |
| ⑥ 繪製與交換 | `SDL_GL_SwapWindow` | 內部呼叫 `eglSwapBuffers` |

## 2. 範例程式（C++，SDL2）

### 分類 A：SDL / EGL 初始化

```cpp
#include <SDL2/SDL.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>

struct GLApp {
    SDL_Window*   win = nullptr;
    SDL_GLContext ctx = nullptr;
    EGLDisplay    dpy = EGL_NO_DISPLAY;
    EGLContext    egl_ctx = EGL_NO_CONTEXT;
};

static bool init_sdl_egl(GLApp& app, int w, int h)
{
    // (1) 必須在 SDL_Init 之前設定，強制使用 EGL 後端（X11 常需要）
    SDL_SetHint("SDL_VIDEO_FORCE_EGL", "1");
    if (SDL_Init(SDL_INIT_VIDEO) != 0) return false;

    // (2) 這些屬性必須在 SDL_CreateWindow 之前設定
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_EGL, 1);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    // (3) 視窗必須帶 SDL_WINDOW_OPENGL
    app.win = SDL_CreateWindow("egl", SDL_WINDOWPOS_CENTERED,
                               SDL_WINDOWPOS_CENTERED, w, h,
                               SDL_WINDOW_OPENGL | SDL_WINDOW_SHOWN);
    if (!app.win) return false;

    // (4) 建立 context，內部呼叫 eglCreateContext
    app.ctx = SDL_GL_CreateContext(app.win);
    if (!app.ctx) return false;
    SDL_GL_SetSwapInterval(1); // vsync

    // (5) 取得 SDL 底下實際使用的 EGL 物件
    app.dpy     = eglGetCurrentDisplay();
    app.egl_ctx = eglGetCurrentContext();
    return app.dpy != EGL_NO_DISPLAY && app.egl_ctx != EGL_NO_CONTEXT;
}
```

### 分類 B：EGLImage 轉 GL 紋理（解碼後零拷貝顯示）

```cpp
static GLuint egl_image_to_texture(EGLDisplay dpy, EGLImageKHR img)
{
    // 擴充函式必須用 eglGetProcAddress 取得
    auto glEGLImageTargetTexture2DOES_ =
        (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)
            eglGetProcAddress("glEGLImageTargetTexture2DOES");
    if (!glEGLImageTargetTexture2DOES_) return 0;

    GLuint tex = 0;
    glGenTextures(1, &tex);
    // 外部紋理，格式（如 NV12）由驅動轉換
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, tex);
    glEGLImageTargetTexture2DOES_(GL_TEXTURE_EXTERNAL_OES, (GLeglImageOES)img);
    return tex;
}
```

### 分類 C：主迴圈

```cpp
int main()
{
    GLApp app;
    if (!init_sdl_egl(app, 1280, 720)) return 1;

    bool run = true;
    while (run) {
        SDL_Event e;
        while (SDL_PollEvent(&e))
            if (e.type == SDL_QUIT) run = false;

        glClearColor(0.f, 0.f, 0.f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT);
        // ... 繪製紋理 ...
        SDL_GL_SwapWindow(app.win); // 內部呼叫 eglSwapBuffers
    }

    SDL_GL_DeleteContext(app.ctx);
    SDL_DestroyWindow(app.win);
    SDL_Quit();
    return 0;
}
```

## 3. 邏輯重點

- **屬性順序最重要**：`SDL_GL_SetAttribute` 必須在 `SDL_CreateWindow` 之前呼叫，否則會被忽略。
- **`SDL_GL_CONTEXT_EGL`**：告訴 SDL 用 EGL 而非 GLX/WGL。若平台只有 EGL（Wayland、KMSDRM、嵌入式），SDL 會自動走 EGL。
- **ES profile**：EGL 常搭配 GLES，Jetson 與嵌入式平台通常以 GLES 為主。
- **原生物件**：SDL2 沒有包裝 EGLImage，需自行用 `eglGetCurrentDisplay()` 取得 display，再呼叫 `eglCreateImageKHR` 等擴充函式。
- **SDL3 差異**：提供 `SDL_EGL_GetCurrentDisplay()`、`SDL_EGL_GetWindowSurface()` 等官方函式，不必依賴「目前 context」的隱含狀態。

## 4. 編譯與除錯

```bash
g++ main.cpp -o app $(sdl2-config --cflags --libs) -lEGL -lGLESv2
```

| 問題 | 處理方式 |
|---|---|
| X11 下仍走 GLX | 設定環境變數 `SDL_VIDEO_FORCE_EGL=1` |
| 沒有桌面環境 | `SDL_VIDEODRIVER=kmsdrm` 或 `offscreen` |
| `SDL_GL_CreateContext` 失敗 | 用 `SDL_GetError()` 查原因，常是 GLES 版本太高 |
| 確認實際後端 | `eglQueryString(dpy, EGL_VENDOR)` |

## 5. 後續延伸場景

- Jetson 顯示硬體解碼後的 NVMM 畫面（`NvEglRenderer` 的替代方案）
- 與 CUDA 做 EGL interop（`cudaGraphicsEGLRegisterImage`）
- Headless 離屏渲染
