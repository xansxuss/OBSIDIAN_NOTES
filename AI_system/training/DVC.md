---
title: DVC 筆記
categorization: AI_system/training
tags:
  - dvc
  - 版控
  - 機器學習
created: 2026-12-11
---

# DVC 筆記

## 必記重點

1. **定位**：DVC 管資料、模型與實驗，Git 管程式碼與指標檔，兩者並用。
2. **核心機制**：以檔案雜湊值定址。`dvc add` 把實體檔放進 `.dvc/cache/`，Git 只追蹤小型的 `.dvc` 指標檔。
3. **三件事缺一不可**：`git commit` 指標、`dvc push` 上傳實體、`dvc pull` 或 `dvc checkout` 還原。
4. **切版本**：`git checkout <commit>` 再 `dvc checkout`。
5. **流程**：`dvc.yaml` 定義階段，`dvc repro` 只重跑有變動的部分。
6. **參數實驗**：`dvc exp run -S 參數=值` 跑實驗，`dvc exp show` 比較，`dvc exp branch` 保留成 Git 分支。
7. **實驗不污染分支**：實驗存在 `refs/exps`，不會產生一般 commit。
8. **不要做的事**：不改快取內的檔案、不 `git add` 已被 `dvc add` 的資料、只 commit 不 push 無法備份。
9. **危險指令**：`dvc gc` 會刪資料，執行前先確認。

**最常用指令**
```
dvc init / dvc add / dvc push / dvc pull / dvc checkout
dvc repro / dvc exp run -S / dvc exp show / dvc exp branch
```

---

## 一、是什麼
- **DVC（Data Version Control）**：用來版控**資料、模型與實驗流程**的開源工具。
- 操作方式與 Git 相似，**與 Git 並用，不取代 Git**。
- 分工：
  - **Git**：程式碼、`params.yaml`、`dvc.yaml`、`dvc.lock`、`.dvc` 指標檔
  - **DVC**：大型資料與模型的實體、快取、遠端儲存、實驗

## 二、核心概念

| 名稱 | 說明 |
|---|---|
| 工作區 | 平常看到的資料夾（如 `data/`、`models/`） |
| `.dvc` 檔 | 小型指標檔，記錄雜湊值、大小、路徑；由 Git 追蹤 |
| 快取 | `.dvc/cache/`，依內容雜湊儲存所有版本的實體檔案 |
| 遠端 | S3、GCS、Azure、SSH、NAS、本機資料夾等 |
| `dvc.yaml` | 定義流程階段（輸入、指令、輸出、參數、指標） |
| `dvc.lock` | 記錄各階段實際執行時的雜湊值，用於判斷是否需重跑 |
| `params.yaml` | 集中存放超參數 |
| 指標 | 如 `metrics.json`，可跨版本比較 |
| 實驗 | 以不同參數跑出的一次結果，DVC 自動記錄 |

## 三、運作原理
- **內容定址**：以檔案雜湊值（預設 MD5）為身分。
- `dvc add data/raw.csv` 的流程：
  1. 實體檔移入 `.dvc/cache/`
  2. 工作區保留連結（支援時用 reflink，否則複製），不額外佔空間
  3. 產生 `raw.csv.dvc`，內容含雜湊與大小
- 相同內容只存一份，版本間共用未變動的部分。
- 切版本流程：`git checkout` 切指標 → `dvc checkout` 還原資料。

## 四、基本指令

**初始化與追蹤**
```bash
git init
dvc init
dvc add data/raw.csv
git add data/raw.csv.dvc .gitignore
git commit -m "add raw dataset"
```

**遠端同步**
```bash
dvc remote add -d myremote s3://bucket/dvc   # 設為預設遠端
dvc push                                     # 上傳
dvc pull                                     # 拉回當前版本資料
dvc fetch                                    # 只下載到快取
```

**版本切換**
```bash
git checkout <commit>
dvc checkout
```

**狀態與清理**
```bash
dvc status
dvc gc --workspace      # 清除未引用快取（執行前確認）
dvc doctor
```

**外部資料**
```bash
dvc get <repo-url> <path>     # 下載他人 repo 的資料
dvc import ...                # 匯入並追蹤外部來源
```

## 五、流程管線（Pipeline）
- 以 `dvc.yaml` 定義 DAG（有向無環圖）。
- 每階段宣告：`cmd`、`deps`、`params`、`outs`、`metrics`。
- `dvc repro`：只重跑輸入或參數有變的階段，其餘使用快取。
- 判斷依據：比對 `deps`、`params` 與 `dvc.lock` 的雜湊值。

```bash
dvc repro
dvc dag
dvc metrics show
dvc metrics diff      # 與上一個 commit 比較
dvc plots show
```

## 六、實驗（Experiments）
處理「不同參數、不同資料量」的主要功能。

```bash
dvc exp run                                  # 執行一次
dvc exp run -S train.lr=0.001                # 覆寫參數
dvc exp run -S data.sample_size=5000
dvc exp show                                 # 列出所有實驗與指標
dvc exp diff                                 # 比較兩實驗
dvc exp apply <exp>                          # 套回工作區
dvc exp branch <exp> <branch-name>           # 轉成 Git 分支
dvc exp gc --workspace
dvc exp push origin <exp>
```

- 實驗不產生一般 commit 或分支，而是存為 Git ref（`refs/exps/...`），不會弄亂分支列表。
- 需要保留時再用 `dvc exp branch` 轉成正式分支。

## 七、Git 與 DVC 分工

| 項目 | Git | DVC |
|---|:---:|:---:|
| 程式碼 | ✅ | |
| `params.yaml`、`dvc.yaml` | ✅ | |
| `.dvc`、`dvc.lock` | ✅ | |
| 大型資料與模型實體 | | ✅ |
| 參數實驗比較 | | ✅ |
| 分支與協作 | ✅ | |

## 八、標準流程
1. `git init && dvc init`，設定遠端
2. `dvc add` 原始資料，commit `.dvc` 檔
3. 撰寫 `dvc.yaml`、`params.yaml`，執行 `dvc repro`，commit 結果，`dvc push`
4. 用 `dvc exp run -S ...` 試參數，用 `dvc exp show` 比較
5. 選定最佳實驗：`dvc exp branch`，再 `git push` 與 `dvc push`

## 九、注意事項
- **先 `git init` 再 `dvc init`**
- **不要直接修改快取中的檔案**；要改就在工作區改後重新 `dvc add`
- **不要 `git add` 已被 `dvc add` 的資料檔**；只 commit `.dvc` 檔
- **只 commit 不 push 無法備份**；他人需 `dvc pull` 才拿得到資料
- **`dvc gc` 會刪資料**，執行前先確認範圍
- **Windows 不支援 reflink/symlink 時**：`dvc config cache.type copy`
- **遠端憑證不要寫進 Git**，用環境變數或 `dvc remote modify --local`
- 第一次 `dvc add` 大量小檔較慢，屬正常

## 十、替代與互補工具
- **Git LFS**：僅做大檔儲存，無流程與實驗功能
- **lakeFS**：資料湖分支版控，適合大團隊
- **MLflow / W&B**：實驗追蹤與儀表板，可與 DVC 並用
