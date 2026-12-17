---
title: CUDA Samples 12.5 筆記索引
source: https://github.com/NVIDIA/cuda-samples
author:
published:
created: 2026-12-11
description: CUDA Samples 12.5官方範例庫筆記總覽，全部8大分類220個範例已全數整理完成
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - index
---

# CUDA Samples 12.5 筆記索引

> 來源：NVIDIA 官方 `cuda-samples` GitHub 倉庫（版本 12.5，使用者提供的 `cuda-samples-12.5.tar.gz`）。`Samples/` 目錄下共 **220 個範例**，分為 8 大分類，規模遠大於先前整理過的 Service Maker（17篇）／TensorRT samples（11篇），採**分批、一章一篇筆記**的方式持續整理（Task #56）。本頁為總索引，隨每批次整理進度更新。

## 範例庫 8 大分類總覽（共 220 個範例）

| 分類 | 範例數 | 內容概要 | 進度 |
|---|---|---|---|
| 0_Introduction | 53 | CUDA 基礎概念：記憶體管理、stream、P2P、IPC、cooperative groups、texture、occupancy、callback、assert、printf、計時、HyperQ、MPI、C++整合、L2快取常駐、分離編譯、cuda::barrier、原子/投票 intrinsics、NVRTC執行期編譯、C++函式多載、FP16向量化、裝置端lambda/Thrust、Driver+Runtime API混用、平行合併排序、虛擬記憶體管理API、動態連結/PTX JIT、模板特化技巧、3D/Cubemap/Layered紋理、Surface可寫紋理、Pitch Linear紋理綁定、紋理Driver API版本、CUDA/OpenGL互通 等 | ✅ 已完成（53/53） |
| 1_Utilities | 4 | 裝置查詢(Runtime/Driver API)、記憶體頻寬測試(PINNED/PAGEABLE)、多GPU P2P拓樸查詢 | ✅ 已完成（4/4） |
| 2_Concepts_and_Techniques | 34 | EGL互通、函式指標策略模式、Monte Carlo/CURAND、卷積濾波最佳化、API攔截、DCT、特徵值二分搜尋、直方圖私有化、影像去噪、區間算術、內嵌PTX、均勻網格粒子碰撞、平行歸約七階段最佳化、排序/掃描三種設計哲學、warp shuffle掃描、threadfence跨區塊同步、Boruvka MST、Stream-Ordered記憶體配置、Context執行緒解耦 | ✅ 已完成（34/34） |
| 3_CUDA_Features | 24 | Stream優先權、Cooperative Groups binary_partition、Bindless Texture/MipMap、CDP(動態平行化)五篇、可壓縮記憶體、裝置端new/delete、PTX JIT連結、跨行程cuMemMap IPC、Tensor Core GEMM五種精度、非同步拷貝、warp聚合atomics、CUDA Graphs五篇 | ✅ 已完成（24/24） |
| 4_CUDA_Libraries | 41 | 共軛梯度法六變體、cuBLAS家族、cuSolver(Dn/Sp/低階/重分解)、NPP影像處理七篇、cuFFT頻域卷積四篇、nvJPEG編解碼、CURAND進階應用、Thrust視線演算法、cuDLA(Jetson DLA加速器)五篇、NvSciBuf/NvSciSync跨處理單元互通、nvJitLink LTO | ✅ 已完成（41/41） |
| 5_Domain_Specific | 50 | 選擇權定價三方法+準隨機數、影像濾波/電腦視覺六篇、訊號變換與視訊前處理五篇、物理模擬與視覺化八篇、OpenGL/GLES互通九篇、Direct3D(9-12)/Vulkan互通十四篇 | ✅ 已完成（50/50） |
| 6_Performance | 5 | 矩陣轉置七階段最佳化(bank conflict)、記憶體對齊效能對比、CUDA 12.1大型kernel參數、Unified Memory策略效能比較、CUDA Graphs規模效能特性 | ✅ 已完成（5/5） |
| 7_libNVVM | 9 | libNVVM編譯器API(NVVM IR→PTX)、NVVM IR與既有CUDA C函式庫連結、ptxgen命令列工具、共享記憶體/系統呼叫/動態平行化/UVM-lite的IR層級表示法 | ✅ 已完成（7/7，另2篇為common/utils支援目錄非範例） |

## 0_Introduction 已完成筆記（第1-23批，52篇筆記涵蓋全部53個範例，已全數完成 ✅）

| 筆記 | 範例名稱 | 核心主題 |
|---|---|---|
| [[CUDA125-SMP-0Intro-01-vectorAdd]] | vectorAdd | Runtime API 基礎：cudaMalloc/cudaMemcpy/kernel launch 完整生命週期 |
| [[CUDA125-SMP-0Intro-02-vectorAddDrv]] | vectorAddDrv | Driver API 版本：cuCtxCreate/cuModuleLoadData/cuLaunchKernel |
| [[CUDA125-SMP-0Intro-03-asyncAPI]] | asyncAPI | cudaEvent_t 計時與 CPU/GPU 重疊執行（cudaMemcpyAsync + cudaEventQuery 輪詢） |
| [[CUDA125-SMP-0Intro-04-simpleStreams]] | simpleStreams | 多個 cudaStream_t 間的 kernel/記憶體複製重疊，generic pinned memory |
| [[CUDA125-SMP-0Intro-05-matrixMul]] | matrixMul | Shared memory tiling 分塊矩陣乘法，__syncthreads() 同步模式 |
| [[CUDA125-SMP-0Intro-06-simpleZeroCopy]] | simpleZeroCopy | cudaHostAlloc(Mapped)+cudaHostGetDevicePointer 零拷貝記憶體 |
| [[CUDA125-SMP-0Intro-07-simpleP2P]] | simpleP2P | 多GPU Peer-to-Peer：cudaDeviceCanAccessPeer/EnablePeerAccess、UVA |
| [[CUDA125-SMP-0Intro-08-simpleMultiGPU]] | simpleMultiGPU | 多GPU資料平行：cudaSetDevice切換裝置＋每裝置獨立stream |
| [[CUDA125-SMP-0Intro-09-simpleIPC]] | simpleIPC | 跨行程共享GPU記憶體：cudaIpcGetMemHandle/cudaIpcOpenMemHandle |
| [[CUDA125-SMP-0Intro-10-systemWideAtomics]] | systemWideAtomics | atomicAdd_system等跨CPU/GPU原子操作，pageableMemoryAccess判斷 |
| [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]] | simpleCooperativeGroups | Cooperative Groups API：thread_block/tiled_partition通用reduction |
| [[CUDA125-SMP-0Intro-12-cudaOpenMP]] | cudaOpenMP | OpenMP多執行緒各自控制一張GPU，每執行緒獨立cudaSetDevice |
| [[CUDA125-SMP-0Intro-13-UnifiedMemoryStreams]] | UnifiedMemoryStreams | cudaStreamAttachMemAsync動態歸屬managed記憶體，依任務大小CPU/GPU動態排程 |
| [[CUDA125-SMP-0Intro-14-simpleMultiCopy]] | simpleMultiCopy | Pipeline交錯enqueue上傳/kernel/下載，實測量化stream重疊加速效果 |
| [[CUDA125-SMP-0Intro-15-simpleTexture]] | simpleTexture | Texture Object API：cudaArray+cudaTextureObject_t，硬體雙線性內插與邊界wrap |
| [[CUDA125-SMP-0Intro-16-concurrentKernels]] | concurrentKernels | cudaStreamWaitEvent實作fan-in跨stream依賴，多kernel真正並行執行 |
| [[CUDA125-SMP-0Intro-17-simpleOccupancy]] | simpleOccupancy | cudaOccupancyMaxPotentialBlockSize自動建議block size，佔用率計算API |
| [[CUDA125-SMP-0Intro-18-simpleCallback]] | simpleCallback | cudaStreamAddCallback事件驅動GPU完成通知，結合多執行緒接力處理 |
| [[CUDA125-SMP-0Intro-19-simpleAssert]] | simpleAssert | 裝置端assert()使用，失敗印出執行緒座標，cudaDeviceSynchronize回傳cudaErrorAssert |
| [[CUDA125-SMP-0Intro-20-simplePrintf]] | simplePrintf | 裝置端printf()，二維grid×三維block全域索引線性化公式 |
| [[CUDA125-SMP-0Intro-21-clock]] | clock | 裝置內建clock()逐區塊計時，區塊數與SM忙碌度關係實測數據 |
| [[CUDA125-SMP-0Intro-22-simpleHyperQ]] | simpleHyperQ | HyperQ硬體特性避免跨stream偽依賴，CC3.5+多達32個kernel真正並行 |
| [[CUDA125-SMP-0Intro-23-simpleMPI]] | simpleMPI | MPI+CUDA混合架構，MPI_Scatter分發/MPI_Reduce彙總，跨機多GPU骨架 |
| [[CUDA125-SMP-0Intro-24-cppIntegration]] | cppIntegration | extern "C"跨越.cpp/.cu連結邊界，int2向量型別，CPU gold reference驗證模式 |
| [[CUDA125-SMP-0Intro-25-simpleAttributes]] | simpleAttributes | Ampere起L2快取常駐機制：cudaAccessPolicyWindow+cudaStreamSetAttribute |
| [[CUDA125-SMP-0Intro-26-template]] | template | 官方專案骨架範本，extern __shared__動態shared memory宣告，SDK計時工具起手式 |
| [[CUDA125-SMP-0Intro-27-simpleSeparateCompilation]] | simpleSeparateCompilation | 分離編譯/裝置端連結，__device__函式跨.cu檔宣告，裝置端函式指標 |
| [[CUDA125-SMP-0Intro-28-matrixMulDrv]] | matrixMulDrv | matrixMul的Driver API版本，cuLaunchKernel動態shared memory大小參數 |
| [[CUDA125-SMP-0Intro-29-simpleAWBarrier]] | simpleAWBarrier | Volta起cuda::barrier硬體屏障、grid-wide同步、cudaLaunchCooperativeKernel合作式啟動 |
| [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]] | simpleAtomicIntrinsics | 完整列舉基礎原子函式家族：算術(Add/Sub/Max/Min/Inc/Dec)/位元(And/Or/Xor)/CAS |
| [[CUDA125-SMP-0Intro-31-simpleVoteIntrinsics]] | simpleVoteIntrinsics | Warp層級投票指令__any_sync/__all_sync，Volta獨立執行緒排程下mask參數的必要性 |
| [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] | simpleAssert_nvrtc | NVRTC執行期編譯三部曲(nvrtcCreateProgram/CompileProgram/GetCUBIN)，取代nvcc離線編譯 |
| [[CUDA125-SMP-0Intro-33-clock_nvrtc]] | clock_nvrtc | clock範例的NVRTC版本，驗證執行期編譯對演算法行為與動態shared memory機制無副作用 |
| [[CUDA125-SMP-0Intro-34-cppOverload]] | cppOverload | __global__ kernel支援C++函式多載，依參數型別自動綁定版本，cudaFuncGetAttributes查詢資源用量 |
| [[CUDA125-SMP-0Intro-35-fp16ScalarProduct]] | fp16ScalarProduct | half2半精度向量型別，__hfma2等intrinsic函式vs原生運算子重載兩種FP16向量化寫法 |
| [[CUDA125-SMP-0Intro-36-cpp11_cuda]] | c++11_cuda | 裝置端lambda運算式、範本函式子、grid_stride_range包裝，對照Thrust函式庫count_if |
| [[CUDA125-SMP-0Intro-37-simpleDrvRuntime]] | simpleDrvRuntime | 同一程式混用Driver API(context/module/launch)與Runtime API(cudaMalloc/MemcpyAsync) |
| [[CUDA125-SMP-0Intro-38-mergeSort]] | mergeSort | GPU平行合併排序三階段：bitonic sort底層區塊/取樣排名切分/bitonic merge平行合併 |
| [[CUDA125-SMP-0Intro-39-vectorAddMMAP]] | vectorAddMMAP | 虛擬記憶體管理(VMM)API四步驟，單一連續虛擬位址條紋化分散配置到多張GPU實體記憶體 |
| [[CUDA125-SMP-0Intro-40-matrixMulDynlinkJIT]] | matrixMulDynlinkJIT | 執行期dlopen/dlsym動態載入CUDA Driver函式庫，cuModuleLoadDataEx搭配CU_JIT選項JIT編譯PTX |
| [[CUDA125-SMP-0Intro-41-vectorAdd_nvrtc]] | vectorAdd_nvrtc | NVRTC最精簡範例，與simpleAssert_nvrtc/clock_nvrtc合觀確認NVRTC流程與kernel邏輯正交 |
| [[CUDA125-SMP-0Intro-42-simpleTemplates]] | simpleTemplates | SharedMemory<T>模板特化包裝類別，解決extern __shared__動態shared memory無法直接搭配模板型別參數的限制 |
| [[CUDA125-SMP-0Intro-43-matrixMul_nvrtc]] | matrixMul_nvrtc | matrixMul的NVRTC版本，用具名extern "C"包裝函式對模板kernel做顯式實例化，繞過NVRTC符號查找限制 |
| [[CUDA125-SMP-0Intro-44-simpleTexture3D]] | simpleTexture3D | 3D體積紋理，cudaMalloc3DArray/cudaMemcpy3D配置三維資料，tex3D硬體三線性內插 |
| [[CUDA125-SMP-0Intro-45-simpleCubemapTexture]] | simpleCubemapTexture | Cubemap立方體貼圖，cudaArrayCubemap旗標，texCubemap用三維方向向量(非uv座標)取樣，硬體無縫過濾 |
| [[CUDA125-SMP-0Intro-46-simpleSurfaceWrite]] | simpleSurfaceWrite | Surface物件(cudaSurfaceObject_t)，surf2Dwrite裝置端直接寫入cudaArray，紋理的可寫互補 |
| [[CUDA125-SMP-0Intro-47-simplePitchLinearTexture]] | simplePitchLinearTexture | 對照紋理綁定在pitch linear記憶體(cudaMallocPitch)vs cudaArray，kernel層級tex2D用法完全相同 |
| [[CUDA125-SMP-0Intro-48-simpleLayeredTexture]] | simpleLayeredTexture | Layered Texture分層紋理，cudaArrayLayered旗標，tex2DLayered用layer整數索引選層(不跨層內插) |
| [[CUDA125-SMP-0Intro-49-simpleTextureDrv]] | simpleTextureDrv | simpleTexture的Driver API版本，CUDA_ARRAY_DESCRIPTOR/CUDA_MEMCPY2D/cuTexObjectCreate結構體風格 |
| [[CUDA125-SMP-0Intro-50-simpleTemplates_nvrtc]] | simpleTemplates_nvrtc | SharedMemory<T>模板特化+extern C顯式實例化兩技巧疊加於NVRTC流程下，host端亦用模板特化對應型別到字串 |
| [[CUDA125-SMP-0Intro-51-atomicVoteIntrinsics_nvrtc]] | simpleAtomicIntrinsics_nvrtc + simpleVoteIntrinsics_nvrtc | 原子操作與投票指令的NVRTC版本，kernel邏輯與Runtime API版原版完全相同，僅編譯/載入流程改用NVRTC |
| [[CUDA125-SMP-0Intro-52-simpleCUDA2GL]] | simpleCUDA2GL | CUDA/OpenGL互通，cudaGraphicsGLRegisterBuffer註冊PBO，map/寫入/unmap循環避免CPU回傳複製 |

## 跨筆記觀察

- **非同步/並行執行的完整層次**：asyncAPI → simpleStreams → simpleMultiGPU → concurrentKernels → simpleHyperQ，由淺到深建立CUDA平行執行的完整心智模型。
- **平行運算的尺度階梯**：單GPU單stream → 單GPU多stream → 單機多GPU → 跨機多GPU（simpleMPI），完整涵蓋從單卡到叢集的擴展路徑。
- **記憶體層級最佳化的三種互補手段**：matrixMul的shared memory手動管理、simpleTexture的硬體內插/邊界處理、simpleAttributes的L2常駐策略——分別作用在不同的記憶體層級，可對照既有筆記 `processor_architecture/GPU/nvidia/CUDA/memory_hierarchy` 系列。
- **跨語言/跨工具鏈整合模式**：simpleMPI（MPI與CUDA分離編譯）、cppIntegration（.cpp與.cu用extern "C"跨界連結）、simpleSeparateCompilation（裝置端程式碼跨.cu檔連結）三篇合觀，完整呈現CUDA模組化專案在host端與device端各自的程式碼切分與連結機制。
- **錯誤處理與觀察手段的三個層級**：主機端 `cudaError_t` 回傳碼；裝置端 `assert()`；裝置端 `printf()`。
- **四種跨界記憶體共享機制**：simpleZeroCopy、simpleP2P、simpleIPC、systemWideAtomics。
- **間接呼叫/動態派送的兩種層級**：simpleCallback（host端非同步callback事件派送）與simpleSeparateCompilation（device端函式指標動態派送）。
- **同步機制的演進光譜**：__syncthreads()（區塊內，matrixMul）→ Cooperative Groups tile同步/二元樹歸約（simpleCooperativeGroups）→ cuda::barrier的arrive/wait解耦屏障（simpleAWBarrier）→ grid-wide同步cg::sync(grid)（simpleAWBarrier，需搭配cudaLaunchCooperativeKernel合作式啟動），完整呈現同步粒度從細到粗、原語從簡單到精細的演進脈絡。
- **Runtime API vs Driver API 的分塊大小處理**：matrixMul用模板參數在編譯期決定BLOCK_SIZE，matrixMulDrv因Driver API載入預編譯fatbin而退化為執行期變數，兩篇合觀可釐清兩套API模型「原始碼隨呼叫端編譯」vs「載入預編譯二進位」的根本差異。
- **裝置端基礎intrinsic指令的兩大家族**：原子操作（simpleAtomicIntrinsics，解決多執行緒安全更新同一筆資料）與投票指令（simpleVoteIntrinsics，解決warp內執行緒快速交換/彙總布林判斷），場景互補；兩者都需要與systemWideAtomics／simpleCooperativeGroups的shfl操作合觀，建立「warp-level primitive」的完整工具箱概念。
- **NVRTC執行期編譯 vs nvcc離線編譯**：simpleAssert_nvrtc／clock_nvrtc分別與simpleAssert／clock是「同一份演算法邏輯，兩種編譯時機」的對照組，證實NVRTC只是把編譯時機延後到執行期，不改變CUDA語意或效能模型；三部曲nvrtcCreateProgram→nvrtcCompileProgram→nvrtcGetCUBIN/PTX之後仍沿用Driver API模組載入機制（cuModuleLoadData/cuModuleGetFunction/cuLaunchKernel）。
- **向量化/打包型別家族**：int2（cppIntegration）、half2（fp16ScalarProduct）同屬「打包多個資料共用一次記憶體存取/運算指令」的設計，前者著重記憶體頻寬，後者更進一步利用硬體FP16原生雙元素運算單元。
- **同一運算邏輯的兩種介面風格**：fp16ScalarProduct的intrinsic函式(__hfma2)寫法 vs 原生運算子重載(*/+)寫法，與cppOverload的C++多載機制、c++11_cuda的裝置端lambda合觀，呈現CUDA C++對現代C++語言特性（運算子重載、函式多載、lambda、範本）的完整支援程度。
- **Driver API與Runtime API的關係釐清**：vectorAdd(純Runtime)、vectorAddDrv(純Driver)、simpleDrvRuntime(兩者混用，共用同一個CUcontext/stream/裝置指標)三篇合觀，完整證實Runtime API是建構在Driver API之上的簡化包裝層，兩者操作同一份底層資源，可依需求局部混搭而非全有全無。
- **手寫平行邏輯 vs 現成函式庫演算法**：c++11_cuda中手寫count_if+atomicAdd版本與thrust::count_if版本的對照，呈現「理解底層實作」與「善用現成函式庫」兩種開發路徑的取捨。
- **「拆解序列相依任務成平行子任務」的通用思路**：mergeSort的取樣排名(sample rank)技巧，與simpleMultiGPU/mergeSort的資料切分思路一脈相承——面對天生序列相依的演算法，找出可平行計算的「切分點」是平行化的關鍵第一步。
- **記憶體配置API的精細化光譜**：一般cudaMalloc/cuMemAlloc（簡單但不可控）→ vectorAddMMAP的VMM API四步驟拆解（複雜但可精細控制虛擬位址與實體記憶體的對應關係）——與simpleZeroCopy/simpleP2P/simpleIPC等篇合觀，完整呈現CUDA記憶體管理從簡單到進階的完整光譜。
- **三種「執行期才決定機器碼」的路徑**：NVRTC（從CUDA C++原始碼字串編譯，simpleAssert_nvrtc/clock_nvrtc/vectorAdd_nvrtc/matrixMul_nvrtc）、PTX JIT（從預先產生的PTX中介碼JIT編譯，matrixMulDynlinkJIT）、動態連結CUDA Driver函式庫本身（dlopen/dlsym，matrixMulDynlinkJIT）——三者合觀呈現CUDA在「編譯時機」與「連結時機」兩個維度上，從建置期固定走向執行期彈性決定的完整技術圖譜。
- **C++模板遇上CUDA特有限制的兩種解法**：simpleTemplates（編譯期自動選擇：模板特化包裝類別`SharedMemory<T>`解決extern __shared__限制）vs matrixMul_nvrtc（執行期手動選擇：具名extern "C"包裝函式對模板做顯式實例化，解決NVRTC字串符號查找限制），完整呈現「讓編譯器自動選」與「讓程式邏輯手動選」兩種化解衝突的思路。
- **紋理記憶體的維度擴展**：simpleTexture(2D，tex2D+uv座標) → simpleTexture3D(3D體積，tex3D+uvw座標，三線性內插) → simpleCubemapTexture(Cubemap，texCubemap+三維方向向量，硬體無縫面邊界過濾)，完整呈現CUDA紋理硬體從平面到立體、從座標定址到方向定址的能力擴展脈絡。
- **唯讀紋理 vs 可寫Surface vs 底層儲存選擇**：simpleSurfaceWrite證實Surface是紋理的可寫互補（共用cudaArray，但surf2Dwrite可從裝置端直接寫入，不需繞道host）；simplePitchLinearTexture則證實紋理底層儲存可以是一般透明的pitch linear記憶體、不一定要用cudaArray不透明格式——兩篇合觀完整呈現CUDA紋理/Surface機制在「讀寫能力」與「底層儲存透明度」兩個維度上的完整選擇空間。
- **第三維語意的統一框架**：simpleTexture3D(連續內插的體積)、simpleCubemapTexture(固定六面方向定址)、simpleLayeredTexture(離散索引選層，不內插)三篇合觀，呈現同一套cudaMalloc3DArray底層API，依傳入旗標與對應取樣函式(tex3D/texCubemap/tex2DLayered)衍生出三種截然不同第三維解讀方式的完整圖譜。
- **Runtime API vs Driver API 的紋理版本對照**：simpleTextureDrv與simpleTexture的對照，再次印證（呼應vectorAdd/vectorAddDrv、matrixMul/matrixMulDrv）Driver API一貫用結構體封裝參數的風格，以及CUtexObject與cudaTextureObject_t底層共用同一種不透明控制代碼。
- **NVRTC與kernel邏輯完全正交**：simpleAtomicIntrinsics_nvrtc與simpleVoteIntrinsics_nvrtc進一步證實（延續clock_nvrtc的觀察）NVRTC執行期編譯基礎設施與被編譯的kernel複雜度/主題完全無關——不論是向量加法、原子操作家族、或warp層級投票指令，NVRTC外層流程(compileFileToCUBIN→loadCUBIN→cuModuleGetFunction→cuLaunchKernel)始終一致。
- **跨邊界記憶體共享的三種體現**：simpleCUDA2GL的cudaGraphicsResource註冊/map/unmap模式，與simpleIPC(跨行程共享)、vectorAddMMAP(跨GPU虛擬位址映射)並列，同屬「向對方API註冊記憶體、取得控制代碼、依需要map/unmap」這套CUDA生態系一貫的跨邊界資料共享設計哲學——這次打通的是CUDA計算結果與OpenGL顯示管線。

## 0_Introduction 分類總結

本分類 53 個範例已於 2026-12-11 全數整理完畢（52篇筆記，其中一篇合併涵蓋兩個高度重複的NVRTC範例）。完整涵蓋 CUDA 程式設計基礎骨架：記憶體模型與管理、stream/event非同步機制、多GPU與P2P/IPC、cooperative groups與裝置端同步原語、完整texture/surface家族(2D/3D/Cubemap/Layered/Pitch-Linear)、原子操作與warp投票intrinsics、Driver API與Runtime API對應關係、NVRTC執行期編譯、C++模板與CUDA限制折衝手法、虛擬記憶體管理API、以及CUDA/OpenGL圖形互通。這些主題構成後續 `1_Utilities`、`2_Concepts_and_Techniques` 等進階分類的共同知識基礎。

## 1_Utilities 已完成筆記（第24批，4篇，已全數完成 ✅）

| 筆記 | 範例名稱 | 核心主題 |
|---|---|---|
| [[CUDA125-SMP-1Util-01-bandwidthTest]] | bandwidthTest | H2D/D2H/D2D三方向頻寬量測，PINNED vs PAGEABLE記憶體效能對照，cudaEvent計時手法 |
| [[CUDA125-SMP-1Util-02-deviceQuery]] | deviceQuery | cudaGetDeviceProperties一次性查詢硬體規格，Driver/Runtime版本澄清 |
| [[CUDA125-SMP-1Util-03-deviceQueryDrv]] | deviceQueryDrv | deviceQuery的Driver API版本，cuDeviceGetAttribute逐項查詢風格 |
| [[CUDA125-SMP-1Util-04-topologyQuery]] | topologyQuery | cudaDeviceGetP2PAttribute查詢多GPU P2P連結能力與GPU-CPU原子支援 |

### 1_Utilities 跨筆記觀察

- **環境健檢工具箱三部曲**：deviceQuery/deviceQueryDrv（硬體規格）→ bandwidthTest（實測頻寬）→ topologyQuery（多GPU拓樸），構成開發任何上層CUDA應用前的標準診斷流程。
- **Runtime vs Driver API查詢風格再現**：deviceQuery(一次性結構體)與deviceQueryDrv(逐項cuDeviceGetAttribute查詢)的對照，延續0_Introduction分類中vectorAdd/vectorAddDrv、matrixMul/matrixMulDrv、simpleTexture/simpleTextureDrv等多次出現的「Runtime API封裝結構體 vs Driver API逐項/顯式結構體」設計哲學對比。

## 2_Concepts_and_Techniques 已完成筆記（第25-26批，4篇筆記涵蓋9個範例，進行中）

| 筆記 | 範例名稱 | 核心主題 |
|---|---|---|
| [[CUDA125-SMP-2Concepts-01-EGLStream_CUDA_Interop]] | EGLStream_CUDA_Interop + EGLStream_CUDA_CrossGPU | EGL Stream producer-consumer模式，CrossGPU版本延伸至跨行程/跨GPU資料流 |
| [[CUDA125-SMP-2Concepts-02-EGLSync_CUDAEvent_Interop]] | EGLSync_CUDAEvent_Interop | EGLSync橋接GL/CUDA雙向事件等待，GPU排程層級同步不阻塞CPU |
| [[CUDA125-SMP-2Concepts-03-FunctionPointers]] | FunctionPointers | 裝置端函式指標表實作Sobel/Box/Threshold濾波器策略模式，cudaMemcpyFromSymbol取出裝置端函式位址 |
| [[CUDA125-SMP-2Concepts-04-MonteCarlo]] | MC_EstimatePiP/Q + MC_EstimatePiInlineP/Q + MC_SingleAsianOptionP | CURAND函式庫，P/Q(偽隨機/準隨機)與Batch/Inline(Host API/Device API)兩正交維度，延伸至亞式選擇權金融定價 |
| [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] | boxFilter + convolutionSeparable + convolutionTexture | 三種影像濾波最佳化：滑動窗口加減法、可分離卷積+shared memory halo、紋理記憶體硬體邊界處理 |
| [[CUDA125-SMP-2Concepts-06-cuHook]] | cuHook | LD_PRELOAD+dlsym攔截CUDA Driver API符號，RTLD_NEXT呼叫真實函式，連dlsym自己都攔截繞過動態查找漏洞 |
| [[CUDA125-SMP-2Concepts-07-dct8x8]] | dct8x8 | JPEG標準8x8區塊DCT，矩陣乘法定義法(kernel1)vs可分離蝴蝶演算法(kernel2)兩種實作對照 |
| [[CUDA125-SMP-2Concepts-08-eigenvalues]] | eigenvalues | 對稱三對角矩陣特徵值平行二分搜尋，Sturm序列計數判斷小於x的特徵值個數，區間獨立收斂天生適合平行化 |
| [[CUDA125-SMP-2Concepts-09-histogram]] | histogram | 64/256-bin直方圖，每個warp私有shared memory子直方圖降低atomicAdd競爭範圍，兩階段合併(子直方圖→區塊→最終) |
| [[CUDA125-SMP-2Concepts-10-imageDenoising]] | imageDenoising | KNN(單點色彩距離)vs NLM(鄰域patch相似度)兩種適應性去噪，NLM2用shared memory快取重疊鄰域加速 |
| [[CUDA125-SMP-2Concepts-11-interval]] | interval | 區間算術C++模板類別(方向性捨入保證)，區間牛頓法保證找出所有根，裝置端手寫堆疊vs遞迴兩種實作對照 |
| [[CUDA125-SMP-2Concepts-12-inlinePTX]] | inlinePTX + inlinePTX_nvrtc | asm()內嵌PTX組合語言讀取laneid特殊暫存器，nvrtc版本證實內嵌PTX在執行期編譯下同樣可用 |
| [[CUDA125-SMP-2Concepts-13-particles]] | particles | 均勻網格空間劃分加速粒子碰撞檢測，calcHash+thrust::sort_by_key+reorderDataAndFindCellStart三階段管線，O(n²)降為近似O(n) |
| [[CUDA125-SMP-2Concepts-14-reduction]] | reduction + reductionMultiBlockCG | 平行歸約reduce0~reduce7七階段漸進最佳化(消除warp分歧/bank conflict/warp shuffle/grid-stride)，MultiBlockCG用grid.sync()單kernel完成全部歸約 |
| [[CUDA125-SMP-2Concepts-15-SortScan]] | radixSortThrust + scan + sortingNetworks | Thrust排序一行呼叫、Hillis-Steele平行前綴和三階段分治、比特尼排序網路資料無關固定比較序列，三種排序/掃描設計哲學對照 |
| [[CUDA125-SMP-2Concepts-16-scalarProd_shflScan_threadFenceReduction]] | scalarProd + shfl_scan + threadFenceReduction | 批次向量內積複用歸約樹，warp shuffle完全取代shared memory做掃描，__threadfence()+atomicInc實現單kernel跨區塊同步(CG出現前的經典替代手法) |

### 2_Concepts_and_Techniques 跨筆記觀察

- **EGL互通三篇的互補關係**：EGLStream系列解決「資料如何在CUDA與其他GPU API之間流動」，EGLSync解決「操作順序如何在CUDA與其他GPU API之間同步」——資料流與同步是跨API協作的兩個正交面向。
- **忙碌輪詢 vs GPU排程層級事件等待**：EGLStream_CUDA_Interop用CPU端`eglQueryStreamKHR()`輪詢新影格，EGLSync_CUDAEvent_Interop則用`cuEventCreateFromEGLSync`/`eglWaitSyncKHR`在GPU排程器內部等待——後者是更高效的同步手法，呼應0_Introduction分類「同步機制演進光譜」的跨API延伸。
- **裝置端函式指標的使用情境光譜**：FunctionPointers把0_Introduction的simpleSeparateCompilation（裝置端寫死選擇）延伸為host端透過cudaMemcpyFromSymbol動態選擇，呈現同一技巧從「編譯期/裝置端決定」到「執行期/host端決定」的應用擴展。
- **CURAND Host API vs Device API 的取捨**：MonteCarlo系列的Batch(Host API一次性產生)/Inline(Device API即時產生)對照，與0_Introduction的NVRTC/PTX JIT等「執行期決定」主題呼應，但這次決定的是「亂數何時產生」而非「程式碼何時編譯」。
- **影像濾波最佳化的三種互補技巧**：boxFilter(利用演算法特性簡化計算)、convolutionSeparable(利用核心可分離性+shared memory halo)、convolutionTexture(依賴硬體紋理快取/邊界處理)——三者適用條件不同，也可疊加使用，與0_Introduction的L2快取常駐(simpleAttributes)同屬「善用硬體記憶體層級」主題的延伸。
- **可分離性簡化運算的跨領域重現**：dct8x8的kernel2蝴蝶演算法與convolutionSeparable的可分離卷積是同一種數學思路（二維運算拆解成兩次一維運算）在不同領域（頻域轉換 vs 空間濾波）的重現，證實「利用數學結構拆解降低運算量」是跨演算法領域的通用最佳化原則。
- **「切分成獨立子問題再平行處理」的再一次體現**：eigenvalues的區間切分策略，與0_Introduction的mergeSort取樣排名技巧一脈相承——面對看似需要序列處理的問題，找出可以切開的「獨立子問題」邊界，是平行化的關鍵思路，在排序、特徵值求解等不同演算法領域反覆出現。
- **私有化(privatization)降低競爭的通用策略**：histogram讓每個warp在shared memory持有私有子直方圖，與0_Introduction的systemWideAtomics/simpleAtomicIntrinsics形成對照——面對高度競爭的原子操作，「先分散到小範圍各自累計、再逐層合併」比起「所有人直接搶同一塊記憶體」通常效能更好。
- **利用相鄰執行緒資料重疊的shared memory快取模式再現**：imageDenoising的NLM2與convolutionSeparable的halo快取是同一設計哲學在不同演算法（去噪 vs 卷積）的重現。
- **C++現代特性在CUDA裝置端的又一例證**：interval的模板類別+運算子重載，與c++11_cuda的裝置端lambda/模板函式子合觀，持續印證CUDA C++對現代語言特性的支援廣度。

- **空間資料結構 vs 排序 vs 歸約——三種「降低問題規模」的通用策略**：particles用均勻網格把O(n²)降為O(n)、reduction系列展示同一歸約問題的七層效能調校、eigenvalues/mergeSort展示切分獨立子問題——三篇合觀呈現CUDA效能工程中「改變演算法結構降低複雜度」與「同一演算法內部微調記憶體存取模式」兩個層次的最佳化。
- **warp shuffle在不同場景的反覆出現**：reduction的reduce4/5/7用tile32.shfl_down()取代shared memory做最後幾輪歸約，與0_Introduction的simpleVoteIntrinsics/simpleCooperativeGroups的warp-level primitive主題一脈相承，證實shuffle指令是歸約類問題在warp層級的標準最佳化手段。
- **資料相依 vs 資料無關演算法的對照譜系**：mergeSort(資料相依的取樣排名)、eigenvalues(資料相依的區間收斂)、sortingNetworks(完全資料無關的固定比較序列)三篇合觀，呈現平行演算法設計中「依資料動態調整換取較低總工作量」與「固定模式換取SIMD友善/零分歧」兩種設計哲學的完整光譜。
- **「區塊局部處理→合併」的三度重現**：histogram(私有子直方圖合併)、reduction(局部歸約合併)、scan(局部掃描+偏移量廣播)三篇展示同一種分治模式，依問題性質(計數/加總/累積前綴)微調合併方式。
- **單一kernel跨區塊同步的兩種世代手法**：reductionMultiBlockCG用現代Cooperative Groups的grid.sync()，threadFenceReduction用更早期的__threadfence()+atomicInc「搶票」手法——兩者達成相同效果(單一kernel內完成跨區塊協調)，呈現CUDA同步機制隨硬體世代演進、新API出現後舊手法仍可行但不再必要的技術演進脈絡。
- **warp shuffle取代shared memory的普遍性**：shfl_scan(掃描)與reduction的reduce4/5(歸約)分別在兩種不同演算法中用shuffle取代shared memory做warp內操作，證實這是warp層級最佳化的通用手段而非特例。

### 3_CUDA_Features 完成筆記列表（24/24，全數完成）

| 筆記 | 涵蓋範例 | 重點摘要 |
|---|---|---|
| [[CUDA125-SMP-3Features-01-StreamPriorities_binaryPartitionCG]] | StreamPriorities + binaryPartitionCG | cudaStreamCreateWithPriority設定排程優先權；cg::binary_partition依條件動態拆分warp為兩個子群組各自歸約 |
| [[CUDA125-SMP-3Features-02-bindlessTexture]] | bindlessTexture | cudaTextureObject/cudaSurfaceObject無綁定紋理物件，GPU kernel逐層產生MipMap鏈 |
| [[CUDA125-SMP-3Features-03-cdpSimplePrint_cdpSimpleQuicksort]] | cdpSimplePrint + cdpSimpleQuicksort | CDP基礎入門：kernel內直接遞迴啟動子kernel，樹狀列印與單執行緒版遞迴quicksort |
| [[CUDA125-SMP-3Features-04-cdpAdvanced]] | cdpAdvancedQuicksort + cdpBezierTessellation + cdpQuadtree | CDP進階：warp層級atomics佇列式quicksort、依曲率自適應細分貝茲曲線、四元樹依點數動態遞迴切分 |
| [[CUDA125-SMP-3Features-05-cudaCompressibleMemory_newdelete]] | cudaCompressibleMemory + newdelete | cuMemCreate設定CU_MEM_ALLOCATION_COMP_GENERIC可壓縮記憶體節省頻寬；裝置端C++ new/delete與虛擬函式、placement new |
| [[CUDA125-SMP-3Features-06-ptxjit_memMapIPCDrv]] | ptxjit + memMapIPCDrv | cuLinkCreate/cuLinkAddData執行期JIT連結PTX成可執行模組；cuMemExportToShareableHandle做Driver API層級跨行程記憶體池分享 |
| [[CUDA125-SMP-3Features-07-TensorCoreGemmFamily]] | cudaTensorCoreGemm + bf16/tf32/imma/dmmaTensorCoreGemm | WMMA API驅動Tensor Core做GEMM，涵蓋half/bf16/tf32/int8/double五種精度，cuda::pipeline與Cooperative Groups非同步拷貝 |
| [[CUDA125-SMP-3Features-08-globalToShmemAsyncCopy_warpAggregatedAtomicsCG]] | globalToShmemAsyncCopy + warpAggregatedAtomicsCG | cuda::pipeline多階段非同步拷貝+cuda::barrier到達等待同步實作矩陣乘法；Cooperative Groups聚合warp內atomic操作降低競爭 |
| [[CUDA125-SMP-3Features-09-CudaGraphsFamily]] | simpleCudaGraphs + jacobiCudaGraphs + graphMemoryNodes + graphMemoryFootprint + graphConditionalNodes | 顯式API vs Stream Capture建圖、cudaGraphExecUpdate更新已實例化圖、圖內記憶體配置節點與虛擬位址重用、條件節點實現圖內if/while邏輯 |

### 3_CUDA_Features 跨筆記觀察

- **CDP與CUDA Graphs條件節點是解決同一類問題的兩種世代手法**：兩者都讓GPU能依資料內容自主決定控制流程/平行結構，CDP是在kernel執行中動態啟動子kernel（執行期決定），圖條件節點則是在圖結構本身預先編碼好分支邏輯（結構預先定義，執行時依條件值選擇路徑）——呼應2_Concepts_and_Techniques分類「同步機制隨硬體世代演進」的主題，CDP與圖條件節點是不同時期解決「GPU自主控制流程」需求的兩代方案。
- **記憶體管理的Driver API vs Runtime API兩種抽象層級再次對照**：memMapIPCDrv用底層cuMemExportToShareableHandle做跨行程IPC，與2_Concepts_and_Techniques分類streamOrderedAllocationIPC的高階cudaMemPool IPC API是同一需求的兩種實作深度，cudaCompressibleMemory/graphMemoryNodes則進一步延伸虛擬記憶體管理API到壓縮與圖節點情境。
- **非同步拷貝技巧的持續深化**：從Tensor Core GEMM系列的cuda::pipeline基礎用法，到globalToShmemAsyncCopy的多階段pipeline+cuda::barrier到達等待屏障比較，呈現同一項技術在同一分類內逐步從「單一用途範例」擴展為「多種實作策略系統性比較」的教學安排。
- **私有化/聚合降低競爭策略的再次重現**：warpAggregatedAtomicsCG的warp聚合atomics，與2_Concepts_and_Techniques分類histogram的私有子直方圖合併同屬「降低atomic競爭」主題，前者是「warp內先聚合成一次操作」，後者是「先分散到小範圍再合併」，兩種互補策略在不同問題情境下各自適用。
- **精度與效能的權衡光譜**：Tensor Core GEMM五種精度（half/bf16/tf32/int8/double）完整呈現深度學習訓練(bf16)、既有FP32程式碼加速(tf32)、量化推論(int8)、高精度科學計算(double)等不同應用場景對精度/效能取捨的實際需求差異。

### 4_CUDA_Libraries 完成筆記列表（41/41，全數完成）

| 筆記 | 涵蓋範例 | 重點摘要 |
|---|---|---|
| [[CUDA125-SMP-4Libraries-01-ConjugateGradientFamily]] | conjugateGradient + CudaGraphs + MultiBlockCG + MultiDeviceCG + Precond + UM（6篇） | cuBLAS+cuSPARSE共軛梯度疊代法六種變體：CUDA Graphs封裝、單kernel多區塊CG、多GPU、ILU0前處理、Unified Memory |
| [[CUDA125-SMP-4Libraries-02-cuBLASFamily]] | simpleCUBLAS + LU + XT + batchCUBLAS + matrixMulCUBLAS（5篇） | 基礎GEMM、批次LU分解、CUBLAS-XT自動多GPU切分、批次GEMM、cuBLAS vs手寫kernel效能對照 |
| [[CUDA125-SMP-4Libraries-03-cuSolverFamily]] | cuSolverDn/Sp_LinearSolver + 低階Cholesky/QR + cuSolverRf（5篇） | 稠密/稀疏兩套API、低階符號分析+數值分解兩階段、重分解加速(結構不變數值更新場景) |
| [[CUDA125-SMP-4Libraries-04-NPPFamily]] | FilterBorderControl + boxFilter + histEqualization + cannyEdgeDetector + watershedSegmentation + batchedLabelMarkers + freeImageInterop（7篇） | NPP邊界處理、箱型濾波、直方圖等化、Canny邊緣偵測、分水嶺分割、Union-Find連通元件標記、FreeImage互通 |
| [[CUDA125-SMP-4Libraries-05-CUFFTFamily]] | simpleCUFFT + MGPU + 2d_MGPU + callback（4篇） | FFT頻域卷積三步驟、cufftXt多GPU自動切分、cuFFT Callback融合逐點相乘進kernel |
| [[CUDA125-SMP-4Libraries-06-nvJPEG_RandomNumbers_Misc]] | nvJPEG + nvJPEG_encoder + MersenneTwisterGP11213 + oceanFFT + randomFog + lineOfSight（6篇） | 硬體加速JPEG編解碼、梅森旋轉演算法、cuFFT海洋模擬、偽隨機vs準隨機比較、Thrust視線可見度演算法 |
| [[CUDA125-SMP-4Libraries-07-cuDLAFamily]] | cuDLAStandaloneMode + HybridMode + ErrorReporting + LayerwiseStatsStandalone/Hybrid（5篇） | Jetson DLA硬體加速器獨立模式vs與CUDA協作混合模式、錯誤偵測、逐層效能剖析 |
| [[CUDA125-SMP-4Libraries-08-jitLto_cudaNvSci]] | jitLto + cudaNvSci + cudaNvSciNvMedia（3篇） | nvJitLink LTO連結時跨編譯單元內聯最佳化、NvSciBuf/NvSciSync跨處理單元零拷貝記憶體/同步共享 |

### 4_CUDA_Libraries 跨筆記觀察

- **「函式庫自動多GPU切分」模式的反覆出現**：cublasXtSgemm、cufftXtExecDescriptor都提供與單GPU版本幾乎相同的呼叫介面，內部自動切分工作到多張卡——這與conjugateGradientMultiDeviceCG需要手動管理Unified Memory提示與跨裝置Cooperative Groups的做法形成對照，呈現「函式庫高階抽象全自動」vs「自行管理需要更多控制力但也更多心力」的兩種多GPU程式設計取捨。
- **批次化處理降低小型工作額外開銷的主題一再出現**：cublasXgemmBatched、nvjpeg的batched解碼、cuSolverSp_LinearSolver的batched LU分解，都是同一個效能工程原則的不同函式庫實例：當工作負載是大量小型獨立任務時，打包成一次呼叫比逐一呼叫更有效率。
- **符號分析/數值計算兩階段分離的設計思路**：cuSolver的Low-level API展示「符號分析可重複使用」，cuSolverRf進一步把這個概念封裝成專門的重分解加速函式庫——呼應2_Concepts_and_Techniques分類「切分子問題」「分階段處理」等主題在稀疏矩陣領域的具體應用。
- **kernel融合降低記憶體往返的技巧再次出現**：cuFFT Callback把逐點相乘「嵌入」FFT kernel內部執行，與2_Concepts_and_Techniques的convolutionTexture利用紋理快取、3_CUDA_Features的cuda::memcpy_async隱藏延遲，都屬於「減少不必要的全域記憶體讀寫往返」這個貫穿全系列的效能主題。
- **Jetson平台異質運算整合的獨特挑戰**：cuDLA家族與cudaNvSci/cudaNvSciNvMedia共同呈現嵌入式/車用平台特有的工程考量——多個固定功能硬體加速器（DLA、ISP、NvMedia編解碼器）需要透過NvSciBuf/NvSciSync等跨處理單元機制共享記憶體與同步，這是桌上型/資料中心GPU應用較少遇到、但在邊緣運算場景至關重要的整合課題。

### 5_Domain_Specific 完成筆記列表（50/50，全數完成）

| 筆記 | 涵蓋範例 | 重點摘要 |
|---|---|---|
| [[CUDA125-SMP-5Domain-01-OptionsPricingFamily]] | BlackScholes(+nvrtc) + binomialOptions(+nvrtc) + quasirandomGenerator(+nvrtc) + SobolQRNG + MonteCarloMultiGPU（8篇） | 選擇權定價三方法(解析公式/二項式樹/蒙地卡羅)，Niederreiter/Sobol準隨機序列生成器 |
| [[CUDA125-SMP-5Domain-02-ImageProcessingFilters]] | bicubicTexture + bilateralFilter + recursiveGaussian + SobelFilter + stereoDisparity + HSOpticalFlow（6篇） | 紋理硬體雙三次插值、保邊緣雙邊濾波、Deriche遞迴高斯、Sobel邊緣偵測、SIMD SAD立體視差、Horn-Schunck光流PDE |
| [[CUDA125-SMP-5Domain-03-TransformsAndCodecs]] | dwtHaar1D + fastWalshTransform + convolutionFFT2D + dxtc + NV12toBGRandResize（5篇） | Haar小波分解、快速Walsh-Hadamard變換、FFT大核心2D卷積、DXT紋理壓縮、NV12轉BGR平面格式縮放 |
| [[CUDA125-SMP-5Domain-04-PhysicsSimulationFamily]] | nbody + FDTD3d + Mandelbrot + marchingCubes + volumeRender + smokeParticles + fluidsGL + p2pBandwidthLatencyTest（8篇） | N體重力tile優化、FDTD 3D波傳播stencil、雙單精度碎形、行進立方體串流壓縮、體積渲染、流體煙霧模擬、P2P頻寬延遲量測 |
| [[CUDA125-SMP-5Domain-05-OpenGLInteropFamily]] | simpleGL + simpleGLES系列(3篇) + postProcessGL + volumeFiltering + nbody_opengles/screen + fluidsGLES（9篇） | CUDA-OpenGL/GLES核心互通模式(註冊/映射/操作/解除映射)、3D Surface Write、後製管線、嵌入式平台顯示變體 |
| [[CUDA125-SMP-5Domain-06-D3D_Vulkan_InteropFamily]] | simpleD3D9/10/11/12 + Texture變體(4篇) + RenderTarget + simpleVulkan/MMAP + vulkanImageCUDA + SLID3D10Texture + VFlockingD3D10 + fluidsD3D9（14篇） | D3D/Vulkan互通機制演進(Keyed Mutex→cudaExternalMemory/Semaphore標準化)、SLI紋理互通、V形雁群編隊模擬 |

### 5_Domain_Specific 跨筆記觀察

- **圖形互通機制的歷史演進脈絡完整呈現**：從OpenGL/D3D9/D3D10的直接映射模式，到D3D11的Keyed Mutex，再到D3D12/Vulkan統一標準化的cudaExternalMemory/cudaExternalSemaphore——六篇圖形互通範例合觀，呈現CUDA跨圖形API同步機制隨圖形API世代演進，從「各自為政」走向「統一標準介面」的技術演進史，與4_CUDA_Libraries分類NvSciBuf/NvSciSync解決車用平台跨處理單元同步是同一類問題在不同系統情境下的呼應。
- **「尷尬並行」vs「序列相依」問題的光譜再現**：BlackScholes(完全獨立執行緒)、binomialOptions(區塊間平行但區塊內序列遞推)、HSOpticalFlow(PDE疊代求解)三者呈現平行化難度的完整光譜，與2_Concepts_and_Techniques分類「資料相依vs資料無關演算法」主題一脈相承。
- **可分離性與串流壓縮技巧的跨領域重現**：bicubicTexture的可分離雙三次插值呼應convolutionSeparable的可分離卷積；marchingCubes的Thrust掃描串流壓縮呼應SortScan分類介紹的scan演算法在稀疏資料過濾場景的應用——證實這些核心技巧是貫穿整個CUDA Samples庫的通用設計模式，不限於特定領域。
- **共享記憶體/暫存器滑動視窗降低全域記憶體存取的技巧反覆出現**：nbody的tile分塊、FDTD3d的z方向滑動視窗暫存器、SobelFilter的共享記憶體快取，都是「用片上記憶體換取頻寬」這個貫穿全系列最常見效能主題的具體領域應用實例。
- **函式庫優先於手寫實作的原則延伸到領域應用層**：fluidsGL/convolutionFFT2D的cuFFT應用、marchingCubes/smokeParticles的Thrust應用，呼應4_CUDA_Libraries分類「善用官方函式庫」的核心工程原則，證實這個原則不僅適用於通用計算，也適用於特定領域的複雜演算法實作。

### 6_Performance 完成筆記列表（5/5，全數完成）

| 筆記 | 涵蓋範例 | 重點摘要 |
|---|---|---|
| [[CUDA125-SMP-6Performance-01-AllSamples]] | transpose + alignedTypes + LargeKernelParameter + UnifiedMemoryPerf + cudaGraphsPerfScaling（5篇） | 矩陣轉置七階段最佳化(shared memory padding消除bank conflict)、記憶體對齊存取速度對比、CUDA 12.1大型kernel參數改進、Unified Memory多種策略效能比較、CUDA Graphs規模效能特性 |

### 7_libNVVM 完成筆記列表（7/7，全數完成）

| 筆記 | 涵蓋範例 | 重點摘要 |
|---|---|---|
| [[CUDA125-SMP-7libNVVM-01-AllSamples]] | simple + cuda-c-linking + ptxgen + cuda-shared-memory + syscalls + device-side-launch + uvmlite（7篇） | libNVVM編譯器API基礎流程、與既有CUDA C函式庫JIT連結、命令列IR編譯工具、共享記憶體/系統呼叫/動態平行化/UVM-lite在NVVM IR層級的表示法規範 |

## 220 篇 CUDA Samples 全系列整理完成

本任務（Task #56）歷經多個工作階段，自 0_Introduction 開始、以 7_libNVVM 告終，已完成 NVIDIA 官方 `cuda-samples` 12.5 版本全部 **8 大分類、220 個範例**的 Obsidian 筆記整理，全數部署至 `processor_architecture/GPU/nvidia/Sample_code/CUDA/` 目錄下對應子資料夾。全系列筆記透過 `[[wikilink]]` 建立了完整的交叉引用網絡，串連起貫穿各分類反覆出現的核心主題（共享記憶體最佳化、warp層級原語、可分離性演算法設計、串流壓縮、函式庫優先於手寫實作、CUDA平台跨世代技術演進等）。本索引檔案完整記錄了整個系列的分類總覽、各分類完成筆記列表與跨筆記觀察。

> 本索引與各筆記會隨後續批次持續擴充；由於範例數量龐大（220篇），本任務採分批進行，每次完成一批後更新本索引。（筆記庫根目錄已無 note_list.txt，改用本 _index.md 作為進度依據，詳見 obsidian-notes 記憶筆記）
