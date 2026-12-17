---
title: TensorRT 10.5 範例解析 - sampleProgressMonitor
source: /opt/nvidia/TensorRT/samples/sampleProgressMonitor/sampleProgressMonitor.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT範例，實作IProgressMonitor三回呼(phaseStart/stepComplete/phaseFinish)搭配終端機escape序列繪製巢狀式引擎建構進度條
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - ProgressMonitor
  - BuilderAPI
---

# sampleProgressMonitor 原始碼解析

> 檔案：`sampleProgressMonitor.cpp`＋`README.md`。以 [[TRT1050-SMP-08-OnnxMNIST]] 為基礎，額外示範 `IProgressMonitor` 介面——讓應用程式能即時掌握 TensorRT **引擎建構過程**的進度（建構期間會嘗試大量候選策略、逐層計時等耗時操作，對大型網路可能需要數分鐘甚至更久，`IProgressMonitor` 讓使用者介面能顯示有意義的進度回饋而非乾等）。

## 一、`IProgressMonitor` 三個回呼——巢狀式進度階段

```cpp
class ConsoleProgressMonitor : public IProgressMonitor
{
    void phaseStart(char const* phaseName, char const* parentPhase, int32_t nbSteps) noexcept final;
    bool stepComplete(char const* phaseName, int32_t step) noexcept final;
    void phaseFinish(char const* phaseName) noexcept final;
};
```
TensorRT 建構器在建構過程中會依序經歷許多巢狀的**階段**（phase）——例如「建構引擎」這個最外層階段之下，可能包含「建構子圖」、再往下「計算設定檔成本」、再往下「對網路節點計時」、最底層「為某個節點尋找最快策略」——`IProgressMonitor` 的三個回呼對應每個階段的生命週期：
- **`phaseStart(phaseName, parentPhase, nbSteps)`**：宣告一個新階段開始，`parentPhase` 讓階段可以巢狀掛在另一個階段底下（形成樹狀結構），`nbSteps` 是這個階段總共包含多少個步驟（用來計算進度百分比）。
- **`stepComplete(phaseName, step)`**：回報某個階段完成了第幾步，**回傳值決定是否繼續建構**——本範例一律回傳 `true`（無條件繼續），但 README 特別說明：若使用者希望能夠**中途取消建構**（例如回應使用者按下取消鍵），可以在這個回呼中回傳 `false` 提早中止建構，這是一個實用的互動設計。
- **`phaseFinish(phaseName)`**：宣告某個階段結束。

## 二、巢狀階段的資料結構——`nbIndents` 與插入位置計算

```cpp
void phaseStart(char const* phaseName, char const* parentPhase, int32_t nbSteps) noexcept final
{
    PhaseEntry newPhase;
    newPhase.title = phaseName;
    newPhase.nbSteps = nbSteps;
    PhaseIter iParent = mPhases.end();
    if (parentPhase)
    {
        iParent = findPhase(parentPhase);
        newPhase.nbIndents = 1 + iParent->nbIndents;
        do { ++iParent; } while (iParent != mPhases.end() && iParent->nbIndents >= newPhase.nbIndents);
    }
    mPhases.insert(iParent, newPhase);
    redraw();
}
```
`mPhases` 是一個 `std::vector<PhaseEntry>`，用**縮排層級**（`nbIndents`）而非真正的樹狀結構來表達巢狀關係——新階段的縮排等於父階段縮排加一，插入位置則透過一個迴圈找到父階段之後、所有縮排層級大於等於自己的子孫階段都跳過之後的位置（確保新階段緊跟在同一個父階段的其他子階段之後插入，維持顯示順序的樹狀直觀性）。這是一種用**扁平陣列模擬樹狀顯示順序**的實用技巧，避免真正建構樹狀資料結構的複雜度，同時仍能用簡單的線性掃描正確處理任意深度的巢狀階段。

## 三、終端機逸出序列——即時重繪進度條

```cpp
auto const moveToStartOfLine = []() { std::cout << "\x1b[0G"; };
auto const clearCurrentLine = []() { std::cout << "\x1b[2K"; };
...
std::cout << "\x1b[" << mPhases.size() << "A";  // 游標上移 N 行
```
`\x1b[0G`（移到行首）、`\x1b[2K`（清除整行）、`\x1b[NA`（游標上移 N 行）都是標準的 **ANSI/VT100 終端機逸出序列**（escape sequence，以 `\x1b`——即 ESC 字元——開頭的特殊字元序列，終端機會把它們解讀為游標控制指令而非印出的文字）——`redraw()` 每次被呼叫時，從目前游標位置開始逐行清除並重畫每個進行中的階段（含縮排與進度條字元），畫完後再把游標移回最上方（`mPhases.size()` 行），讓下一次 TensorRT 自身的 log 訊息輸出能正確疊印在進度條「上方」而不會與其混在一起——README 特別提醒本範例必須在**真正的終端機**（非重導向至檔案）中執行，因為這些逸出序列只有終端機模擬器才會正確解讀，重導向到檔案會直接看到原始的逸出序列字元亂碼。

## 四、`progressBar()`——文字進度條繪製

```cpp
int32_t const completedChars = static_cast<int32_t>(kPROGRESS_INNER_WIDTH * steps / static_cast<float>(nbSteps));
for (i = 0; i < completedChars; ++i) bar << '=';
for (i = completedChars; i < kPROGRESS_INNER_WIDTH; ++i) bar << '-';
```
標準的文字進度條繪製邏輯：固定寬度（`kPROGRESS_INNER_WIDTH = 10`）的方括號區間，依完成比例填入 `=` 字元，其餘填 `-` 字元——README 範例輸出顯示多層巢狀進度條會同時顯示（外層「建構引擎 3/4」、中層「建構子圖 0/1」、內層「尋找最快策略 12/37」），讓使用者對整個建構過程的進度有立體的掌握。

## 五、`config->setProgressMonitor(monitor)`——掛接進度監控器

```cpp
config->setProgressMonitor(monitor);
```
與本系列其他建構設定（`setFlag()`/`setProfileStream()`）相同模式，`IBuilderConfig::setProgressMonitor()` 把自訂的監控器實例掛接到建構設定上，之後 `builder->buildSerializedNetwork()` 執行期間就會透過這個監控器物件回報進度——這是一個典型的**觀察者模式**（observer pattern）應用：TensorRT 內部的建構邏輯完全不需要知道外部如何呈現進度，只需要在恰當的時間點呼叫觀察者介面的回呼方法。

## 六、INT8 模式下關閉 `kREJECT_EMPTY_ALGORITHMS`——建構穩健性注意事項

```cpp
if (mParams.int8)
{
    // The sample fails for Int8 with kREJECT_EMPTY_ALGORITHMS flag set.
    config->clearFlag(BuilderFlag::kREJECT_EMPTY_ALGORITHMS);
}
```
`BuilderFlag::kREJECT_EMPTY_ALGORITHMS`（預設開啟）要求每一層都必須至少找到一個可行的執行策略，否則建構失敗——程式碼註解直接說明此範例在 INT8 模式下搭配這個旗標會建構失敗（某些層在 INT8 精度下可能沒有可行策略），因此需要用 `clearFlag()` 明確關閉這項嚴格檢查，讓建構器對找不到策略的層退回到其他可行精度而非直接整體失敗——這是一個實務上的除錯/相容性注意事項，顯示嚴格的建構旗標有時需要依實際模型與精度組合調整。

## 七、與其他範例的關係

- 基礎骨架、Softmax 後處理、PGM 讀取邏輯完整說明見 [[TRT1050-SMP-08-OnnxMNIST]]（本篇與其高度相似，差異集中在 `IProgressMonitor` 這項新主題）。

## 相關筆記

- [[TRT1050-SMP-08-OnnxMNIST]]
