---
title: IOMMU 詳細說明
source: 
author: 
published: 
created: 2026-11-04
description: IOMMU 是替「裝置 DMA」做位址轉換與存取隔離的硬體單元，本篇整理其原理、Linux 核心架構、與 dma-buf 的關係及 VFIO 使用方式。
categorization: foundation/OS｜Linux 核心／記憶體管理／DMA
tags:
  - IOMMU
  - DMA
  - Linux-kernel
  - VFIO
  - SMMU
  - VT-d
  - dma-buf
  - zero-copy
---

# IOMMU 詳細說明

## 一句話重點

**MMU 管 CPU 的記憶體存取，IOMMU 管「裝置」的記憶體存取。**
裝置（網卡、GPU、VPU、RGA、ISP…）發出 DMA 時，用的是 **IOVA（I/O Virtual Address）**，由 IOMMU 查頁表轉成實體位址（PA），同時檢查權限。

相關筆記：[[IOMMU]]（本篇）、[[ioctl]]（VFIO 與 dma-heap 都靠 ioctl 操作）、[[dma-heap]]、[[使用者空間中的DMA-BUF]]

---

## 1. 為什麼需要 IOMMU

| 問題 | 沒有 IOMMU | 有 IOMMU |
| --- | --- | --- |
| 實體不連續的記憶體 | DMA 需要實體連續（CMA）或裝置自帶 scatter-gather | IOMMU 把分散的實體頁映射成**連續的 IOVA**，裝置看到一整塊 |
| 位址範圍受限 | 32-bit 裝置只能存取 4GB 以下，需 bounce buffer（SWIOTLB）多一次拷貝 | IOVA 可限制在裝置可定址範圍，不必 bounce |
| 安全與隔離 | 裝置可對**任何**實體位址做 DMA（有漏洞的韌體／惡意裝置可讀寫核心記憶體） | 裝置只能碰到被映射的頁，其餘觸發 fault |
| 虛擬化／直通 | VM 無法安全地直接操作實體裝置 | 把 Guest 實體位址（GPA）映射到主機實體位址，才能做 device passthrough |
| 除錯 | 錯誤 DMA 會悄悄污染記憶體 | 越界 DMA 會產生 IOMMU fault log，容易定位 |

---

## 2. 位址的名詞整理

| 名稱 | 誰使用 | 說明 |
| --- | --- | --- |
| VA（Virtual Address） | CPU 上的行程 | 見 [[Linux行程虛擬位址空間佈局]] |
| PA（Physical Address） | 記憶體控制器 | DRAM 真實位址 |
| IOVA（I/O Virtual Address） | 裝置 | 經 IOMMU 轉換，Linux 核心中的 `dma_addr_t` 實際就是它 |
| Bus Address | PCIe 匯流排 | 無 IOMMU 時通常等於 PA；有 IOMMU 時等於 IOVA |
| GPA / HPA | 虛擬化 | Guest Physical / Host Physical |

> 重點：**`dma_addr_t` 不一定是實體位址**。有 IOMMU 時它是 IOVA，只對「該裝置」有意義，同一塊記憶體給不同裝置會得到不同的 `dma_addr_t`。

---

## 3. 運作原理

```
                 CPU 側                              裝置側
          ┌──────────────┐                    ┌──────────────┐
   VA ───▶│     MMU      │───▶ PA             │   DMA Master │
          └──────────────┘      ▲             └──────┬───────┘
                                │                    │ IOVA
                                │             ┌──────▼───────┐
                                │             │    IOMMU     │  ← 查 IOTLB／走頁表
                                │             │ (權限檢查)   │     失敗 → fault
                                │             └──────┬───────┘
                                └────── PA ◀─────────┘
                                         DRAM
```

1. 裝置發出 DMA 請求，帶著 IOVA 與「身分」（PCIe 的 Requester ID／BDF、ARM 的 StreamID）。
2. IOMMU 依身分找出**該裝置專屬的 translation context（domain）**。
3. 先查 **IOTLB**（快取）；未命中就走頁表（page table walk）。
4. 頁表項包含 PA 與權限（Read／Write）。權限不符或沒映射 → 回報 **IOMMU fault**，該筆 DMA 被擋下。
5. 核心換頁表內容後，需做 **IOTLB invalidation**，否則裝置可能還用舊的映射。

---

## 4. 各平台實作

| 平台 | 名稱 | 身分識別 | 備註 |
| --- | --- | --- | --- |
| Intel x86 | VT-d（DMAR） | PCIe BDF → Root Table → Context Table → 第二層頁表 | 另有 **Interrupt Remapping** |
| AMD x86 | AMD-Vi | Device ID → Device Table | 核心參數 `amd_iommu=` |
| ARM | SMMU（v2 / v3） | StreamID（v3：Stream Table → Context Descriptor） | v3 有 Command Queue／Event Queue |
| Rockchip | rockchip-iommu | 每個 IP 各自掛一顆 IOMMU | 在 DT 以 `iommus = <&xxx_mmu>;` 連接，例如 VOP、VPU、RGA、ISP |
| NVIDIA Tegra | Tegra SMMU／ARM SMMU | StreamID | Jetson 上的 NVDEC／NVENC 等經由 SMMU，見 [[NVIDIA_Jetson_reference]] |

延伸能力：
- **ATS／PRI／PASID**：讓裝置使用「行程的虛擬位址」做 DMA，稱為 **SVA（Shared Virtual Addressing）**，裝置甚至可以處理 page fault（見 [[page_fault]]）。

---

## 5. Linux 核心架構

```
 驅動（dma_map_*／dma_alloc_*）
        │
        ▼
 DMA API（kernel/dma/）──► dma-iommu 層（drivers/iommu/dma-iommu.c）
                                  │
                                  ├── IOVA 分配器（drivers/iommu/iova.c）
                                  ▼
                          IOMMU 核心（drivers/iommu/iommu.c）
                                  │  struct iommu_ops
                    ┌─────────────┼──────────────┐
                    ▼             ▼              ▼
               intel/dmar    arm-smmu(-v3)   rockchip-iommu …
```

| 結構／概念 | 意義 |
| --- | --- |
| `struct iommu_domain` | 一份位址轉換空間（一套頁表），IOVA→PA 的映射都掛在這 |
| `struct iommu_group` | **IOMMU 能隔離的最小單位**，同一 group 內的裝置共用 domain |
| `struct iommu_ops` | 硬體廠商驅動實作的 callback（attach、map、unmap、flush…） |
| Default domain 類型 | DMA（翻譯）、Identity（直通）、Blocked |

---

## 6. 驅動端怎麼用（透過 DMA API）

驅動**不直接操作** IOMMU，而是呼叫 DMA API，核心自動決定要不要走 IOMMU：

```c
/* 核心驅動範例（platform driver 的 probe 中） */

/* 1. 宣告裝置能定址的位元寬度，核心會據此分配 IOVA 範圍 */
dma_set_mask_and_coherent(dev, DMA_BIT_MASK(40));

/* 2. 一致性（coherent）記憶體：同時取得 CPU 虛擬位址與 IOVA */
dma_addr_t iova;                       /* 有 IOMMU 時，這是 IOVA */
void *cpu_va = dma_alloc_coherent(dev, size, &iova, GFP_KERNEL);
/* 把 iova 寫進裝置的暫存器，裝置就能 DMA 到這塊記憶體 */

/* 3. 串流（streaming）映射：把既有的 sg_table 映射給裝置 */
int nents = dma_map_sg(dev, sgt->sgl, sgt->orig_nents, DMA_BIDIRECTIONAL);
/* 映射後 sg_dma_address(sg) 才是裝置該用的位址 */

/* 4. 釋放 */
dma_unmap_sg(dev, sgt->sgl, sgt->orig_nents, DMA_BIDIRECTIONAL);
dma_free_coherent(dev, size, cpu_va, iova);
```

重點：
- `dma_set_mask_*` 一定要設，否則預設只有 32-bit，會限制 IOVA 範圍。
- 串流映射後 CPU 與裝置各自有快取，**必須做同步**（`dma_sync_*` 或使用者空間的 `DMA_BUF_IOCTL_SYNC`，見 [[ioctl]]）。

---

## 7. 與 dma-buf／dma-heap／zero-copy 的關係

dma-buf 的匯入流程正是 IOMMU 的典型應用：

```
Exporter（例：dma-heap）  分配實體頁（可能不連續）
        │  dma_buf_attach(dmabuf, importer_dev)
        │  dma_buf_map_attachment()  ──► 對 importer 的 IOMMU 建立 IOVA 映射
        ▼
Importer（例：VPU / RGA / GPU）  取得 sg_table，裡面的 dma_address 就是該裝置的 IOVA
```

- 同一個 dma-buf fd，**給 VPU 與給 RGA 的 DMA 位址通常不同**，因為各自有獨立的 IOMMU domain。
- heap 的選擇：
  - `system` heap：實體不連續，**需要 IOMMU** 才能讓裝置看到連續空間。
  - `cma` heap：實體連續，沒有 IOMMU 的 IP 也能用。
- IOMMU **不處理快取一致性**。CPU 寫完要給裝置讀，仍需 cache flush／sync。
- 零拷貝（[[zero_copy]]）能成立，就是因為各硬體單元透過 IOMMU 共享同一批實體頁，不必複製。
- 相關筆記：[[dma-heap]]、[[使用者空間中的DMA-BUF]]、[[DRM_PRIME]]、[[V4L2M2M]]、[[pinned_memory]]

---

## 8. 使用者空間：VFIO

VFIO 讓一般行程在 IOMMU 保護下，**安全地**直接操作裝置與 DMA（DPDK、SPDK、QEMU 直通都用它）。
架構：**Container**（一個 IOMMU 位址空間）→ **Group**（IOMMU group）→ **Device**。

前置：裝置要先從原驅動解除綁定，綁到 `vfio-pci`。

```c
/* vfio_demo.c — 示範 VFIO 的 ioctl 流程（省略完整錯誤處理）
 * 編譯：gcc vfio_demo.c -o vfio_demo
 * 邏輯分區：[A]開啟 container  [B]開啟 group  [C]綁定並啟用 IOMMU
 *          [D]建立 DMA 映射    [E]取得裝置 fd   [F]解除映射
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/vfio.h>

int main(void)
{
    /* [A] container：代表一個 IOMMU 位址空間 */
    int container = open("/dev/vfio/vfio", O_RDWR);
    if (container < 0) { perror("open container"); return 1; }

    if (ioctl(container, VFIO_GET_API_VERSION) != VFIO_API_VERSION) {
        fprintf(stderr, "VFIO API 版本不符\n"); return 1;
    }
    if (!ioctl(container, VFIO_CHECK_EXTENSION, VFIO_TYPE1_IOMMU)) {
        fprintf(stderr, "不支援 Type1 IOMMU\n"); return 1;
    }

    /* [B] group：編號請查 /sys/kernel/iommu_groups/ 或 readlink 裝置的 iommu_group */
    int group = open("/dev/vfio/42", O_RDWR);
    if (group < 0) { perror("open group"); return 1; }

    struct vfio_group_status status = { .argsz = sizeof(status) };
    ioctl(group, VFIO_GROUP_GET_STATUS, &status);
    if (!(status.flags & VFIO_GROUP_FLAGS_VIABLE)) {
        /* group 內還有裝置沒綁到 vfio，不能使用 */
        fprintf(stderr, "group 不可用\n"); return 1;
    }

    /* [C] 把 group 加入 container，再選擇 IOMMU 模型 */
    ioctl(group, VFIO_GROUP_SET_CONTAINER, &container);
    ioctl(container, VFIO_SET_IOMMU, VFIO_TYPE1_IOMMU);

    /* [D] 配置一塊使用者記憶體，映射到「裝置看到的 IOVA 0x100000」 */
    size_t len = 1 << 20;
    void *buf = mmap(NULL, len, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    struct vfio_iommu_type1_dma_map map = {
        .argsz = sizeof(map),
        .flags = VFIO_DMA_MAP_FLAG_READ | VFIO_DMA_MAP_FLAG_WRITE,
        .vaddr = (__u64)(uintptr_t)buf,   /* 行程虛擬位址 */
        .iova  = 0x100000,                /* 裝置端位址（自訂） */
        .size  = len,
    };
    ioctl(container, VFIO_IOMMU_MAP_DMA, &map);
    /* 核心會 pin 住這些頁（不可被換出），之後把 iova 0x100000 寫進裝置暫存器即可 DMA */

    /* [E] 取得裝置 fd，之後用它做 region（BAR）mmap、中斷設定 */
    int dev = ioctl(group, VFIO_GROUP_GET_DEVICE_FD, "0000:03:00.0");
    printf("device fd = %d\n", dev);

    /* [F] 解除映射 */
    struct vfio_iommu_type1_dma_unmap unmap = {
        .argsz = sizeof(unmap),
        .iova  = 0x100000,
        .size  = len,
    };
    ioctl(container, VFIO_IOMMU_UNMAP_DMA, &unmap);
    return 0;
}
```

---

## 9. 啟用與除錯

```bash
# 確認有沒有啟用
dmesg | grep -i -E "DMAR|IOMMU|SMMU"
ls /sys/kernel/iommu_groups/            # 有內容代表 IOMMU 已運作

# 查某個 PCIe 裝置屬於哪個 group
readlink /sys/bus/pci/devices/0000:03:00.0/iommu_group

# 列出 group 內所有裝置
ls /sys/kernel/iommu_groups/42/devices/
```

常用核心開機參數：

| 參數 | 作用 |
| --- | --- |
| `intel_iommu=on` / `amd_iommu=on` | 啟用 IOMMU（較新核心與平台可能預設已開） |
| `iommu=pt` | Pass-through：主機自己的裝置用 identity 映射，**降低開銷**，VFIO 仍然隔離 |
| `iommu.passthrough=1` | ARM 等平台對應的 passthrough 設定 |
| `iommu.strict=0` | 延遲（lazy）IOTLB invalidation，效能較好但安全性較低 |
| `iommu=off` | 完全關閉 |

ARM／嵌入式：看 Device Tree 裡裝置節點有沒有 `iommus = <...>`；沒有就代表該 IP 不經過 IOMMU，需要實體連續記憶體（CMA）。

---

## 10. 常見問題與陷阱

- **IOMMU fault**：log 類似 `DMAR: DRHD: handling fault status` 或 `arm-smmu: Unhandled context fault`。多半是「裝置 DMA 到已釋放／未映射的位址」，例如 buffer 先被釋放、裝置還在寫。
- **效能**：IOTLB miss 會多一次頁表遍歷；使用大頁（2MB／1GB）可大幅減少 miss。
- **IOMMU group 太大**：PCIe 交換器若不支援 **ACS**，多個裝置被迫同 group，無法分別直通。
- **安全 ≠ 一致性**：IOMMU 只管位址與權限，**不保證快取一致**。
- **IOVA 空間耗盡**：長時間大量映射／未釋放，會讓 IOVA 分配器失敗。
- **映射不等於 pin**：一般 DMA API 映射的是核心已持有的頁；VFIO 對使用者記憶體則會主動 pin，所以要注意 `ulimit -l`（locked memory）。

---

## 11. 日文／英文用語（學習用）

| 中文 | English | 日本語 |
| --- | --- | --- |
| 位址轉換 | address translation | アドレス変換 |
| 頁表 | page table | ページテーブル |
| 直接記憶體存取 | direct memory access | ダイレクトメモリアクセス（DMA） |
| 裝置驅動程式 | device driver | デバイスドライバ |
| 隔離 | isolation | 分離（ぶんり）／隔離 |
| 輸入輸出 | input/output | 入出力（にゅうしゅつりょく） |

> 例句（英）：The IOMMU translates device-visible I/O virtual addresses into physical addresses and enforces access permissions.
> 例句（日）：IOMMUはデバイスが使うI/O仮想アドレスを物理アドレスに変換し、アクセス権限をチェックします。

---

## 延伸閱讀

- [[ioctl]]：VFIO、dma-heap、DMA_BUF_IOCTL_SYNC 都是 ioctl 介面
- [[dma-heap]]、[[使用者空間中的DMA-BUF]]、[[DRM_PRIME]]
- [[Linux行程虛擬位址空間佈局]]、[[page_fault]]、[[CSAPP]]
- Linux 核心文件：`Documentation/driver-api/vfio.rst`、`Documentation/admin-guide/kernel-parameters.txt`
