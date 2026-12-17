---
title: DeepStream 6.4 Registry
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GraphComposer_Registry.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Graph Composer Registry 1.1.0：NGC與本地workspace repository、registry root與兩種cache、extension中繼資料與相依、語意化版本、variant規則與容器內共用cache。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Tools
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - Registry
---

# DeepStream 6.4 Registry

Registry 是 extension 與各工具間的統一介面（版本管理、相依解析），透過 registry CLI 使用；Composer 與 Container Builder 經 GXF Server 存取。

## 一、Repository

| 類型 | 說明 |
|------|------|
| NGC（`ngc-public`） | NVIDIA 發佈的 extension；`registry repo sync -n ngc-public` 下載中繼資料到本地 cache |
| 本地 workspace | 開發中的 extension；預設 `/var/tmp/gxf/.cache/gxf_workspace`；**只保留一個版本**，更新即覆蓋 |

## 二、路徑與 Cache

- registry root 預設 `/var/tmp/gxf/`，可用 **`GXF_REGISTRY_ROOT`** 改
- `registry cache --set <path>` 指定 cache 路徑

| Cache | 來源 | 內容 |
|-------|------|------|
| Extension 中繼資料 cache | `registry repo sync` | extension 介面與上傳到 NGC 的 variant 資訊 |
| Variant 封存 cache | 第一次 `graph install` 時下載 | extension 函式庫、標頭、原始碼、資料，之後重複使用 |

清除 / 刷新 cache 後要**重新 sync** 才能查詢。

## 三、Extension 中繼資料與相依

- 中繼資料：元件與參數、標頭檔、相依、標籤、作者、說明；註冊輸出檔記錄介面資訊
- `local_dependencies`：相依 extension 的註冊 target（先註冊）
- `compute_dependencies`：建置期運算相依 `cuda`、`cudnn`、`tensorrt`、`deepstream`、`vpi`
- 同一張圖中共用相依**只能用單一版本**

## 四、版本

- **MAJOR.MINOR.PATCH** 語意化版本
- `graph install` 會在相同 major 內選**最新的 minor.patch**

## 五、Variant

| 欄位 | 值 |
|------|----|
| `arch` | x86_64、aarch64 |
| `os` | linux |
| `distribution` | ubuntu_22.04（JetPack 6.0 DP） |

- **必須先註冊 x86_64 variant**：交叉編譯的 variant 無法查詢介面，以 x86_64 為介面參考
- 只能在 linux x86_64 註冊
- 重複註冊同 variant 會覆蓋預設 repository 中的舊版

## 六、Graph install 與 manifest

- `register_extension` Bazel 巨集自動產生 manifest，接著以 `registry extn add` 加入 cache 與預設 repository
- `registry graph install`：為 gxe 產生 manifest 與包含所需 extension 的封存

## 七、容器內共用主機 cache

```bash
docker run -it --rm --net=host --runtime nvidia -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix/:/tmp/.X11-unix \
  -v /var/tmp/gxf/.cache/gxf_registry/:/var/tmp/gxf/.cache/gxf_registry/ \
  --privileged <DOCKER-REPOSITORY>
```

## 相關筆記

- [[DS640-TL-02-Registry-CLI]]
- [[DS640-GC-06-Ext-Dev-Workflow]]
