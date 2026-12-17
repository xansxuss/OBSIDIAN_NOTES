---
title: DeepStream 7.1 Composer
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_Composer.html
author: NVIDIA
published:
created: 2026-11-28
description: Composer GUI 參考：選單、工具列、右鍵選單、元件類型與節點分類、建立與連接元件、屬性匯出、子圖與 Backdrop、偏好設定、Run/Container/Extension 工具與遠端串流。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Tools
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - Composer
---

# DeepStream 7.1 Composer

基於 **Omniverse Kit** 的硬體加速 GUI。

## 一、選單與工具列

| 選單 | 項目 |
|------|------|
| File | New Graph、Save Graph（Ctrl+S）、Save Graph As（Shift+Ctrl+S） |
| Edit | Preferences（server 位址、子圖搜尋路徑）、複製貼上、undo / redo |
| Registry | Repo sync（刷新元件清單） |
| Graph / Tools / Window / Help | 官方未詳述 |

| 工具列 | 功能 |
|--------|------|
| New / Open / Save / Close Graph | 圖檔操作 |
| Run Graph（Play） / Stop Graph | 本機或遠端執行 / 停止 |
| Container Builder（Docker 圖示） | 為 x86 或 aarch64 建容器 |
| Export / Load Parameters | 匯出標記的參數或從檔案載入 |
| Delete / Copy / Paste | 編輯 |
| Expand / Minimize / Close Nodes | 顯示全部 / 只顯示已連 port / 隱藏 port |
| Focus Selection / Focus All | 縮放平移 |
| Layout All | 自動排版 |

畫布右鍵：Rename Graph、Export / Load Parameters、Delete Selection、Open / Minimize / Close All、Layout All、Focus；也可**附加另一個圖檔**擴充目前的圖。

## 二、介面元素

| 元素 | 說明 |
|------|------|
| Graph Canvas | 建立編輯圖 |
| Property Window | 選取物件的屬性 |
| Component List | registry 元件；可依 extension 或 workflow 分組；搜尋與版本選擇 |
| Console | 執行輸出 |

## 三、元件類型與節點分類

| 類型 | 角色 | 例 |
|------|------|----|
| Primary | 由 scheduler 執行的運算元件 | Decoder |
| Secondary | 資料交換、設定、排程規則輔助 | SinkPad |
| Connection | 連接 input / output | Connection |
| Subgraph | 載入子圖 | Subgraph |

節點分類：compute、cloud、input / output、neural networks、muxer、utility、image processing

## 四、建立與連接

| 動作 | 作法 |
|------|------|
| 加元件 | 從清單拖到畫布（建新節點）或拖到既有節點 |
| 建 handle 對應元件 | handle 右鍵 → create（Input / Output 建議這樣做） |
| 改名 | 雙擊名稱 |
| 連 handle | 從 handle 拖到既有元件；**一個 handle 只能連一個元件** |
| 解除 | 目標右鍵 Disconnect，或 handle 右鍵 Release |
| 連接節點 | 從 output port（實心圓）拖到相容 input port（半圓），型別須相符 |
| 移除連線 | input port 右鍵 Disconnect |
| 看 port 型別 | 滑鼠停留 |

屬性視窗：文字欄位編輯；**Export-to-resource**（檔案屬性匯出到 resource 檔）；**Export-to-YAML**（匯出到獨立 YAML，即 parameters 檔）

導覽：滾輪縮放、**Alt + 左鍵拖曳**平移

## 五、子圖與 Backdrop

| 功能 | 作法 |
|------|------|
| 匯出介面 | 元件右鍵 Export as an interface，或拖入 interface 節點連接 |
| Placeholder | 拖入 Placeholder 節點 |
| 使用子圖 | 從 Miscellaneous 拖入 Subgraph 節點並設 location |
| 搜尋路徑 | Edit → Preferences（多路徑逗號分隔） |
| 檢視子圖 | 雙擊子圖節點（出現導覽列） |
| Backdrop | 從 Miscellaneous 拖入分組節點，雙擊改名、可改色 |

匯出介面或 placeholder 後要**存檔**才生效。

## 六、偏好與工具

| 設定 | 說明 |
|------|------|
| Server address | 預設 127.0.0.1 |
| Platform Config File | 必填，預設 `/opt/nvidia/graph-composer/config/target_x86_64.yaml` 或 `target_aarch64.yaml` |

| 工具 | 選項 |
|------|------|
| Run Graph | 本機、遠端執行、遠端存取；輸出到 Console |
| Container Builder | Configuration File、Target Config Key（x86 / aarch64）、Additional files、Working Directory；按鈕 Create、Edit、Build |
| GStreamer Extension Generator | 元素清單、輸出目錄；Install Dependencies、Generate、Build（Bazel）；需 DeepStream SDK |

## 七、遠端存取與串流

```bash
composer --enable-streaming ov-streaming    # Omniverse Streaming Client（Windows / Linux 原生客戶端）
composer --enable-streaming webrtc          # 瀏覽器開 http://<host>:8011（被占用時看 console 顯示的 port）
```

WebRTC 限制：**僅 RTX GPU**、不支援複製貼上、穩定度不如 Streaming Client。

## 相關筆記

- [[DS710-GC-03-App-Dev-Workflow]]
- [[DS710-GC-04-Create-AI-App]]
