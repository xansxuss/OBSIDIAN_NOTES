# Obsidian 筆記庫工作規範 (GEMINI.md)

本目錄為使用者的個人知識庫（Obsidian Vault）。在此工作空間進行筆記新增、修改、重構或程式碼解析時，請遵循以下規範：

## 1. 筆記格式與結構
- **YAML Frontmatter**：每篇筆記頂部必須包含標準 frontmatter，例如：
  ```yaml
  ---
  categorization: <分類>
  tags: [<標籤1>, <標籤2>]
  aliases: [<別名1>, <別名2>]
  ---
  ```
- **雙向連結**：使用 Obsidian 標準雙向語法 `[[筆記名稱]]` 或 `[[筆記名稱|顯示文字]]`，主動關聯相關領域筆記（如 `[[jetson-video-decode]]`、`[[hw-decode-pipeline]]`、`[[rk3588-mpp-player]]`）。
- **章節結構**：
  - 核心架構與概念概述
  - 關鍵資料結構與 API / ioctl 對照表
  - 原始碼逐行解析或時序流程分析
  - 「待釐清與後續研究方向」（Open Questions / Next Steps）
- **目錄與清單同步**：不需手動維護清單檔。新增/移動筆記後，重跑 `python gen_notes_overview.py` 即可自動更新 `notes_manifest.jsonl`（結構化清單）與 `notes_overview.md`（精簡總覽）。

## 2. 語言與名詞規範
- 一律使用繁體中文（台灣技術用語），絕對禁止中共用語與簡體字。
- 專用技術術語（如 DMA-BUF、ioctl、NVDEC、V4L2、EGL Image、WarpAffine）保持原英文。

## 3. 程式碼呈現標準
- 逐行詳細說明邏輯與底層功用。
- C++ 範例遵循專案原則：不使用 STL，採用固定大小陣列、環形緩衝區、POSIX pthread 等嵌入式低階寫法。
