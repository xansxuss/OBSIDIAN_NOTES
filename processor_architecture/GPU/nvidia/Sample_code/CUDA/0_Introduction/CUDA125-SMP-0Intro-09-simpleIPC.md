---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleIPC
source: cuda-samples-12.5/Samples/0_Introduction/simpleIPC/simpleIPC.cu
author: NVIDIA
published:
created: 2026-12-11
description: 跨行程共享裝置記憶體範例，用cudaIpcGetMemHandle/cudaIpcOpenMemHandle讓不同OS行程存取同一塊GPU記憶體，搭配共享記憶體(shm)傳遞handle
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CUDA-IPC
  - MultiProcess
  - cudaIpcMemHandle
---

# 0_Introduction/simpleIPC 原始碼解析

> 檔案：`simpleIPC.cu`。示範 **CUDA IPC（Inter-Process Communication）**機制——讓**不同的作業系統行程（process）**（而非同一行程內的多個執行緒）共享同一塊 GPU 裝置記憶體。[[CUDA125-SMP-0Intro-07-simpleP2P]] 解決的是「同一行程內，不同 GPU 之間」的直接存取；本範例解決的是「不同行程，同一塊 GPU 記憶體」的共享問題——這在多行程架構（例如一個行程負責擷取影像、另一個行程負責推論，兩者需共用同一份 GPU 上的影像緩衝區）中非常關鍵，可與既有筆記 `foundation/OS/interprocess Communication(IPC).md` 相互參照。

## 一、架構：一個 parent 行程 + N 個 child 行程，用作業系統共享記憶體交換 handle

```cuda
typedef struct shmStruct_st {
  size_t nprocesses;
  int devices[MAX_DEVICES];
  cudaIpcMemHandle_t memHandle[MAX_DEVICES];     // 跨行程傳遞的「記憶體控制代碼」
  cudaIpcEventHandle_t eventHandle[MAX_DEVICES]; // 跨行程傳遞的「事件控制代碼」
} shmStruct;

int main(int argc, char **argv) {
  if (argc == 1) {
    parentProcess(argv[0]);     // 沒有參數 → 我是 parent
  } else {
    childProcess(atoi(argv[1])); // 有參數 → 我是 child，參數是自己的編號
  }
}
```
範例本身會**自我產生（spawn）多個行程**：第一次執行時（無參數）扮演 parent 角色，parent 再呼叫 `spawnProcess()` 以帶參數的方式重新執行同一支執行檔，產生出扮演 child 角色的子行程。parent 與 child 之間透過一塊**作業系統層級的共享記憶體（shared memory，`sharedMemoryCreate`/`sharedMemoryOpen`，本質是 POSIX shm 或 Windows 具名共享記憶體）**交換 `shmStruct` 結構，裡面裝的是 CUDA IPC 的兩種 handle——這正是整個機制的巧妙之處：**CUDA IPC handle 本身只是一段不透明的位元組資料（opaque byte blob）**，可以用任何行程間通訊手段（共享記憶體、socket、pipe）傳遞，不需要 CUDA 專屬的傳輸通道。

## 二、Parent 端——配置記憶體、取得 handle、分送出去

```cuda
cudaSetDevice(shm->devices[i]);
cudaMalloc(&ptr, DATA_SIZE);
cudaIpcGetMemHandle((cudaIpcMemHandle_t *)&shm->memHandle[i], ptr);   // 把裝置指標包裝成可跨行程傳遞的 handle

cudaEventCreate(&event, cudaEventDisableTiming | cudaEventInterprocess);  // 建立「可跨行程」的事件
cudaIpcGetEventHandle((cudaIpcEventHandle_t *)&shm->eventHandle[i], event);
```
`cudaIpcGetMemHandle()` 把一塊已經用 `cudaMalloc` 配置好的裝置記憶體，轉換成一個可以安全序列化、傳給**其他行程**使用的 handle（寫入前面提到的共享記憶體結構）。事件物件（`cudaEvent_t`）要能跨行程共用，必須在建立時加上 `cudaEventInterprocess` 旗標（且必須同時搭配 `cudaEventDisableTiming`——跨行程事件不支援計時功能），再用 `cudaIpcGetEventHandle()` 取得對應的跨行程事件 handle，用於之後跨行程同步（例如 child 寫完資料後 record 這個事件，parent 等待該事件完成）。

## 三、Child 端——打開 handle，取得可用指標

```cuda
cudaSetDevice(shm->devices[id]);
cudaIpcOpenMemHandle(&ptr, *(cudaIpcMemHandle_t *)&shm->memHandle[i],
                     cudaIpcMemLazyEnablePeerAccess);
cudaIpcOpenEventHandle(&event, *(cudaIpcEventHandle_t *)&shm->eventHandle[i]);
```
Child 行程從共享記憶體讀到 parent 寫入的 handle 後，用 `cudaIpcOpenMemHandle()` 把它轉換回**自己這個行程可以直接使用的裝置指標** `ptr`——注意這個指標與 parent 行程中原本的 `ptr` 數值可能不同（各行程有各自獨立的虛擬位址空間），但兩者實際指向**同一塊實體 GPU 記憶體**。`cudaIpcMemLazyEnablePeerAccess` 旗標讓系統在真正需要時才延遲啟用對應的 peer access（若涉及多張 GPU），對應 `cudaIpcOpenEventHandle()` 則是取得可跨行程等待的事件 handle。

## 四、Barrier 同步——用共享記憶體自製的行程間柵欄

```cuda
static void barrierWait(volatile int *barrier, volatile int *sense, unsigned int n) {
  ...// 典型的 sense-reversing barrier：每個行程遞增計數器，最後一個到達的行程翻轉 sense 旗標放行所有人
}
```
由於多個行程各自獨立執行，需要一個同步點確保「所有行程都已經完成資料初始化」才繼續下一步——範例在共享記憶體結構中內嵌一個簡單的 barrier（屏障）計數器與 sense 反轉旗標，所有行程輪詢同一塊共享記憶體中的這兩個變數來實作跨行程同步，這是在沒有作業系統原生跨行程 barrier 原語時常見的手刻做法。

## 五、何時使用 CUDA IPC？

當系統架構天生就是**多行程**（例如影像擷取與 AI 推論分屬不同行程、或用多個獨立行程做容錯隔離），但又需要讓 GPU 資料在行程之間零拷貝共享時，CUDA IPC 是必要機制；若架構允許用單一行程＋多執行緒／多 stream 達成同樣目的（如 [[CUDA125-SMP-0Intro-08-simpleMultiGPU]]），通常更單純，應優先考慮。

## 相關筆記

- [[CUDA125-SMP-0Intro-07-simpleP2P]]
- [[CUDA125-SMP-0Intro-08-simpleMultiGPU]]
- `foundation/OS/interprocess Communication(IPC).md`（既有筆記）
