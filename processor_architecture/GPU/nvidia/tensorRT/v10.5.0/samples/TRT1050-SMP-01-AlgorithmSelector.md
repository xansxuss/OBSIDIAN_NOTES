---
title: TensorRT 10.5 Samples 原始碼解析 - sampleAlgorithmSelector
source: /opt/nvidia/TensorRT/samples/sampleAlgorithmSelector/sampleAlgorithmSelector.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT IAlgorithmSelector介面範例，示範AlgorithmCacheWriter/Reader達成確定性(deterministic)引擎建構與可重現的tactic選擇
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - AlgorithmSelector
  - ONNX
---

# sampleAlgorithmSelector 原始碼解析

> 檔案：`sampleAlgorithmSelector.cpp`。示範 TensorRT `IAlgorithmSelector` 介面：建構引擎時，TensorRT 會對每一層嘗試多種底層實作演算法（tactic）並挑選最快者，但由於測速本身帶有雜訊，**同一份模型、同一組設定，每次建構出的引擎底層選用的演算法可能不同**（即非確定性）。本範例示範如何介入這個選擇過程，達到可重現（deterministic）的建構結果。

## 一、`IAlgorithmSelector` 介面——兩個回呼函式

TensorRT 的建構器（Builder）在逐層決定演算法時，呼叫使用者實作的兩個介面方法：
- **`selectAlgorithms(context, choices, nbChoices, selection)`**：TensorRT 針對目前這一層，列出所有候選演算法（`choices`），由使用者實作決定要「保留」哪些候選項（寫入 `selection` 陣列並回傳保留數量）——回傳值決定 TensorRT 後續還會不會繼續對這些候選項做效能測試並擇優。
- **`reportAlgorithms(algoContexts, algoChoices, nbAlgorithms)`**：建構完成後，TensorRT 回報每一層最終選定的演算法，供使用者記錄或驗證。

## 二、`AlgorithmCacheWriter`——記下 TensorRT 預設選擇

```cpp
int32_t selectAlgorithms(... nbChoices, int32_t* selection) noexcept override {
  ASSERT(nbChoices > 0);
  std::iota(selection, selection + nbChoices, 0);   // 保留全部候選項，不做任何篩選
  return nbChoices;
}
void reportAlgorithms(...) noexcept override {
  std::ofstream algorithmFile(mCacheFileName);
  for (每一層) {
    algorithmFile << 層名稱 << 實作ID << tactic ID << 輸入輸出數量;
    for (每個輸入輸出) {
      algorithmFile << 資料型別 << strides資訊 << 向量化維度 << 每元素分量數;
    }
  }
}
```
`selectAlgorithms()` 用 `std::iota` 把 `selection` 填成 `0,1,2,...,nbChoices-1`（即「全部候選都保留，不做任何篩選，讓 TensorRT 用預設方式測速擇優」），真正的「記錄」動作發生在 `reportAlgorithms()`：把 TensorRT 最終選定的每一層演算法（用層名稱、實作 ID、tactic ID 三者唯一識別一個演算法）連同輸入輸出的資料型別、記憶體排列（strides）等細節寫入 `AlgorithmCache.txt` 文字檔——這份檔案記錄的資訊足以在下次建構時**精確複現**同一組演算法選擇。

## 三、`AlgorithmCacheReader`——從快取檔案強制複現選擇

```cpp
int32_t selectAlgorithms(... ) noexcept override {
  std::string const layerName(algoContext.getName());
  auto it = choiceMap.find(layerName);
  auto& algoItem = it->second;
  int32_t nbSelections = 0;
  for (每個候選項 i) {
    if (areSame(algoItem, *algoChoices[i])) {       // 比對實作ID+tactic ID+IO格式是否完全相符
      selection[nbSelections++] = i;
    }
  }
  ASSERT(nbSelections == 1);      // 必須且只能選中一個
  return nbSelections;
}
```
讀取端反過來：建構前先把 `AlgorithmCache.txt` 解析進 `choiceMap`（層名稱→快取的演算法描述），`selectAlgorithms()` 不再「全部保留」，而是在候選清單中**只挑出與快取記錄完全相符的那一個**（`areSame()` 比對實作 ID、tactic ID 與每個輸入輸出的資料型別/strides 是否全部一致），`ASSERT(nbSelections == 1)` 強制要求必須剛好命中一個——若模型或設定在兩次執行之間有變動，快取記錄對不上候選項，這個斷言就會觸發失敗，提醒使用者快取已失效。`reportAlgorithms()` 則反過來驗證 TensorRT 最終選用的演算法確實與快取記錄相符（雙重保險）。

## 四、`MinimumWorkspaceAlgorithmSelector`——依工作記憶體大小篩選（README 提及，程式碼邏輯類推）

README 中列出的第三種選擇器，目的是在候選演算法中挑選**工作記憶體需求最小**者——這與 `AlgorithmCacheWriter`/`Reader` 的「可重現性」目的不同，展示 `IAlgorithmSelector` 介面除了鎖定結果，也能用來實作自訂的效能/資源權衡策略（例如在記憶體受限的嵌入式平台上，犧牲一點速度換取較低的顯存佔用）。

## 五、應用場景與限制

`IAlgorithmSelector` 解決的核心問題是：**同一份 ONNX 模型在同一台機器上建構兩次，得到的 `.engine` 檔案內部可能選用不同的底層 CUDA 核心實作**（因為建構時的 GPU 時脈、系統負載等因素會影響測速結果），這對需要嚴格可重現性驗證（例如安全認證、回歸測試比對數值輸出）的場景是個問題；透過先建構一次並用 `AlgorithmCacheWriter` 記錄選擇，之後所有建構都改用 `AlgorithmCacheReader` 強制套用同一份記錄，即可保證往後建構出的引擎在演算法層級完全一致。

## 相關筆記

- TensorRT Builder/Engine 建構流程基礎概念見既有 TensorRT 8.5.3/10.5.0 Developer Guide 筆記。
