---
title: GDS 1.20 nvidia-fs Kernel Driver Ch5 - Getting Started
source: https://docs.nvidia.com/gpudirect-storage/nvidia_fs/getting-started.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「nvidia-fs Kernel Driver」Ch5：Getting Started。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/NvidiaFS
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 5. Getting Started

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/nvidia_fs/getting-started.html>（GDS v1.20）；章號與官方 PDF `nvidia_fs.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

## 5.1. Hardware Requirements

- A supported NVIDIA data-center class GPU with compute capability 6.0 or later.
- An NVMe or NVMe-oF device, or a supported distributed filesystem with nvidia-fs integration.

## 5.2. Software Requirements

- NVIDIA open kernel driver 535 or later.
- CUDA Toolkit 12.2 or later as a packaging and build prerequisite.
- DOCA 3.2.x/MOFED 25.10 or later for NVMe, NVMe-oF, and NFS support.

The following table lists the minimum kernel version for each supported operating system distribution.

| Operating System Distribution | Minimum Kernel Version |
|---|---|
| Red Hat Enterprise Linux | 4.18.0-477 |
| Rocky Linux | 4.18.0-477 |
| Ubuntu | 5.15.0-67 |

## 5.3. Installation

### 5.3.1. Install NVIDIA Open Source Driver

To install the open kernel module flavor, follow the instructions in the NVIDIA Driver Installation Guide.

Install the NVIDIA driver before you install nvidia-fs. When the NVIDIA driver is subsequently upgraded, DKMS automatically rebuilds nvidia-fs.

### 5.3.2. Verify NVIDIA Driver

To verify that the NVIDIA Open Kernel Module driver is installed and loaded, run the following command:

```bash
$ cat /proc/driver/nvidia/version
```

On a system with the Open Kernel Module flavor, you should see output that is similar to the following:

```text
NVRM version: NVIDIA Open Kernel Module ...
GCC version:  gcc version 13.3.0
```

### 5.3.3. Install nvidia-fs

Follow the instructions on the nvidia-fs download page.

### 5.3.4. Verify nvidia-fs

After the package is installed, load the driver if it is not already present:

```bash
$ sudo modprobe nvidia_fs
```

To check that the driver is present, run the following command:

```bash
$ lsmod | grep nvidia_fs
nvidia_fs             274432  0
nvidia              16388096  8 nvidia_uvm,nvidia_fs,nvidia_modeset
```

To inspect the installed module metadata, run the following command:

```bash
$ modinfo nvidia_fs
```

Enable the peer-affinity counters only while you diagnose topology, and then inspect the affinity and distance tables:

```bash
$ echo 1 | sudo tee /sys/module/nvidia_fs/parameters/peer_stats_enabled
$ cat /proc/driver/nvidia-fs/peer_affinity
$ cat /proc/driver/nvidia-fs/peer_distance
```

To reset the driver counters, run the following command:

```bash
$ echo 1 | sudo tee /proc/driver/nvidia-fs/stats
```

Read and write counters are disabled by default because they can affect small-I/O performance. To check or disable these counters, run the following commands:

```bash
$ cat /sys/module/nvidia_fs/parameters/rw_stats_enabled
$ echo 0 | sudo tee /sys/module/nvidia_fs/parameters/rw_stats_enabled
```

---
上一篇：[[GDS120-FS-Ch04-KnownLimitations]]｜索引：[[GPUDirect_Storage/v1.20/NvidiaFS/_index|索引]]｜下一篇：[[GDS120-FS-Ch06-AdditionalPackageAvailabilityNotes]]
