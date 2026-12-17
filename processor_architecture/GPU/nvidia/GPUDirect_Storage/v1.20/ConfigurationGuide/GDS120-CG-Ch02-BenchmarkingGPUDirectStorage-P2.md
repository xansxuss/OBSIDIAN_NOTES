---
title: GDS 1.20 Benchmarking and Configuration Guide Ch2 - Benchmarking GPUDirect Storage（第 2/2 部分）
source: https://docs.nvidia.com/gpudirect-storage/configuration-guide/benchmarking-gpudirect-storage.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Benchmarking and Configuration Guide」Ch2：Benchmarking GPUDirect Storage（第 2/2 部分）。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/ConfigurationGuide
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 2. Benchmarking GPUDirect Storage（第 2/2 部分）

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/configuration-guide/benchmarking-gpudirect-storage.html>（GDS v1.20）；章號與官方 PDF `configuration-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

### 2.2.3. cuObject Client Configuration

Starting with cuObject client v1.4.0 in CUDA 13.5, cuObject provides a separate JSON configuration file and supported CUOBJ_* environment variables. These settings apply to the cuObject client.

Configuration file selection

| Client | Default Configuration file | Custom Configuration |
|---|---|---|
| cuFile | /etc/cufile.json | CUFILE_ENV_PATH_JSON specifies an additional file whose settings override those loaded from /etc/cufile.json. |
| cuObject | /etc/cuobj.json | A nonempty CUOBJ_ENV_PATH_JSON selects a custom file instead of /etc/cuobj.json. |

For cuObject, JSON and environment settings are applied in the following order:

1. Initialize built-in configuration defaults.
2. Load the file selected by CUOBJ_ENV_PATH_JSON, or /etc/cuobj.json if the variable is unset or empty.
3. Apply supported environment-variable overrides.

Only one cuObject JSON file is loaded. When a custom file is selected, /etc/cuobj.json is not loaded first. Settings omitted from the selected file retain their built-in values unless overridden by supported environment variables.

For supported environment-variable pairs, the CUOBJ_* variable takes precedence when present. If it is absent, the corresponding CUFILE_* variable is accepted as a migration fallback. For example, CUOBJ_LOGGING_LEVEL takes precedence over CUFILE_LOGGING_LEVEL, and CUOBJ_RDMA_DC_KEY takes precedence over CUFILE_RDMA_DC_KEY.

This fallback applies only to supported individual settings. cuObject does not use CUFILE_ENV_PATH_JSON or /etc/cufile.json to select its JSON configuration. Applications that previously supplied cuObject settings through those locations must move the settings to /etc/cuobj.json or a file selected by CUOBJ_ENV_PATH_JSON.

Set configuration environment variables before initializing the client.

cuObject JSON configuration parameters

The following table describes the active settings and commented examples in the supplied cuobj.json for cuObject client v1.4.0. Dotted parameter names identify nested JSON fields. Commented entries take effect only when enabled.

The values shown are values in the supplied file; they are not a complete list of built-in defaults or every setting accepted by the shared configuration parser.

| Parameter | Value in supplied cuobj.json | Description |
|---|---|---|
| logging.dir | Commented out | Directory for runtime log files. |
| logging.level | "ERROR" | Logging verbosity. |
| logging.max_file_size_mb | Commented example: 32 | Maximum log-file size in MB. A value of -1 disables the size limit. |
| profile.cufile_stats | 0 | Statistics collection level, from 0 through 3. A value of 0 disables collection. |
| properties.rdma_peer_type | "dmabuf" | GPU memory registration backend. Supported backends include dmabuf and nvidia_peermem. |
| properties.rdma_dev_addr_list | [] | Local RDMA device names or IP addresses. Configure this list for the client, for example, ["mlx5_0", "mlx5_1"]. |
| properties.rdma_load_balancing_policy | "RoundRobin" | Policy for distributing RDMA operations across configured devices. |
| properties.rdma_transport_type | "DC_V1" | RDMA transport configuration. |
| properties.rdma_dc_key | Commented example: "0xffeeddcc" | Nonzero 32-bit DC key, expressed as a hexadecimal string. |
| properties.rdma_access_mask | Commented example: "0x1f" | Hexadecimal RDMA access mask. Bits 0-4 control local write, remote write, remote read, remote atomic operations, and relaxed ordering, respectively. |
| properties.rdma_multipath_enabled | false | Enables RDMA multipath failover across configured devices. |
| properties.rdma_max_backup_devices | 2 | Maximum number of backup RDMA devices. |
| properties.rdma_io_retry_count | 3 | Number of retries for retryable RDMA I/O failures. |
| properties.rdma_io_retry_delay_ms | 100 | Delay between I/O retries, in milliseconds. |
| properties.rdma_failback_enabled | true | Enables automatic failback to the primary device after recovery. |
| properties.rdma_failback_delay_ms | 100 | Minimum delay after failover before attempting failback, in milliseconds. |
| properties.rdma_health_check_interval_ms | 100 | Interval between device health checks, in milliseconds. |
| properties.rdma_async_event_monitoring | true | Enables RDMA asynchronous-event monitoring for failure detection. |
| properties.rdma_unhealthy_threshold | 3 | Number of consecutive failed health checks before a device is considered unhealthy. |

The statistics field retains the name profile.cufile_stats for cuObject. The corresponding cuObject environment override is CUOBJ_STATS_LEVEL.

cuObject disables the cuFile parallel I/O thread pool during configuration. Setting execution.parallel_io to true in a cuObject JSON file does not enable that thread pool.

Configuration example

The following example sets logging, statistics collection, and RDMA device selection:

```text
{
  "logging": {
    "level": "WARN"
  },
  "profile": {
    "cufile_stats": 0
  },
  "properties": {
    "rdma_peer_type": "dmabuf",
    "rdma_dev_addr_list": ["mlx5_0"],
    "rdma_load_balancing_policy": "RoundRobin"
  }
}
```

Replace mlx5_0 with an appropriate local RDMA device. Save the configuration to a file and select it before starting the application:

```bash
export CUOBJ_ENV_PATH_JSON=/path/to/cuobj.json
```

Configuration errors

A missing selected JSON file does not, by itself, cause configuration loading to fail. Built-in settings and supported environment overrides are used. If a custom file is selected but missing, cuObject does not fall back to /etc/cuobj.json.

File-access errors other than a missing file, malformed JSON, and parameter values rejected by configuration validation cause initialization to fail. Check the client connection status and runtime logs when diagnosing initialization failures.

Shared-runtime limitation

In this release, cuFile and cuObject share a runtime within a process. Separate configuration files and environment variables do not provide independent runtime configurations.

The first successful initialization selects the configuration for the shared runtime. This may occur through an explicit initialization call or another operation that initializes the runtime implicitly. Subsequent initialization through either interface reuses the active configuration; it does not load another JSON file or reapply that interface’s environment settings. Configuration selection occurs again only after the shared runtime has been fully torn down and initialized again.

For example, if cuFile initializes first, a later cuObject initialization continues using the active cuFile configuration. If cuObject initializes first, a later cuFileDriverOpen() continues using the active cuObject configuration.

Mixed initialization can generate a warning, but implicit cuFile initialization does not always produce one. Applications must not rely on a warning to detect this condition.

Direct application use of both the cuFile and cuObject interfaces in the same process is unsupported in this release. Use separate processes when independent configurations are required. This restriction does not apply to cuObject’s internal use of cuFile functionality.

## 2.3. GPUDirect Storage Benchmarking Tools

There are several storage benchmarking tools and utilities for Linux systems, with varying degrees of features and functionality. The fio utility is one of the more popular and powerful tools that is used to generate storage IO loads and offers significant flexibility for tuning IO generation based on the desired IO load characteristics. For those familiar with fio on Linux systems, the use of gdsio will be very intuitive.

Since GDS is relatively new technology, with support dependencies and a specific set of libraries and APIs that fall outside standard POSIX IO APIs, none of the existing storage IO load generation utilities include GDS support. As a result, the installation of GDS includes the gdsio load generator which provides several command line options that enable generating various storage IO load characteristics via both the traditional CPU and the GDS data path.

### 2.3.1. gdsio Utility

The gdsio utility is similar to a number of disk/storage IO load generating tools. It supports a series of command line arguments to specify the target files, file sizes, IO sizes, number of IO threads, and so on. Additionally, gdsio includes built-in support for using the traditional IO path (CPU), as well as the GDS path - storage to/from GPU memory.

Starting 12.2, the tool also supports three new memory (-m <2, 3, 4>) types to exercise the host memory support option using cuFile APIs. The new memory type option is only supported with certain transfer modes such as -x (0, 5, 6, 7). Additionally support for non O_DIRECT file descriptors is also introduced. It can be specified by the option -O 1. By default the gdsio utility works with O_DIRECT file descriptors which is represented by -O 0, although that need not be specified explicitly.

```text
dgx2> ./gdsio --help
gdsio version :1.1
Usage [using config file]: gdsio rw-sample.gdsio
Usage [using cmd line options]:./gdsio
         -f <file name>
         -D <directory name>
         -d <gpu_index (refer nvidia-smi)>
         -n <numa node>
         -m <memory type(0 - (cudaMalloc), 1 - (cuMem), 2 - (cudaMallocHost), 3 - (malloc) 4 - (mmap))>
         -w <number of threads for a job>
         -s <file size(K|M|G)>
         -o <start offset(K|M|G)>
         -i <io_size(K|M|G)> <min_size:max_size:step_size>
         -p <enable nvlinks>
         -b <skip bufregister>
         -o <start file offset>
         -V <verify IO>
         -x <xfer_type>
         -I <(read) 0|(write)1| (randread) 2| (randwrite) 3>
         -T <duration in seconds>
         -k <random_seed> (number e.g. 3456) to be used with random read/write>
         -U <use unaligned(4K) random offsets>
         -R <fill io buffer with random data>
         -F <refill io buffer with random data during each write>
         -B

xfer_type:
0 - Storage->GPU (GDS)
1 - Storage->CPU
2 - Storage->CPU->GPU
3 - Storage->CPU->GPU_ASYNC
4 - Storage->PAGE_CACHE->CPU->GPU
5 - Storage->GPU_ASYNC_STREAM
6 - Storage->GPU_BATCH
7 - Storage->GPU_BATCH_STREAM

Note:
read test (-I 0) with verify option (-V) should be used with files written (-I 1) with -V option
read test (-I 2) with verify option (-V) should be used with files written (-I 3) with -V option, using same random seed (-k),
same number of threads(-w), offset(-o), and data size(-s)
write test (-I 1/3) with verify option (-V) will perform writes followed by read
```

These gdsio options provide the necessary flexibility to construct IO tests based on a specific set of requirements, and/or simply to assess performance for several different load types. Important to note that when using the -D flag to specify a target directory, gdsio must first execute write loads (-I 1 or -I 3) to create the files. The number of files created is based on the thread count (-w flag); 1 file is created for each thread. This is an alternative to using the-fflag where file pathnames are specified. The -D and-f flags cannot be used together.

The transfer types (-x flag) are further defined in the following table:

| x | Transfer Type | File Open O_DIRECT? | Host Memory Allocation Type | Device Memory Allocation Type | Copies |
|---|---|---|---|---|---|
| 0 | XFER_GPU_DIRECT | Yes | cudaMallocHost, malloc or mmap | cudaMalloc()/cuMemMap() | Zero copy |
| 1 | XFER_CPU_ONLY | Yes | Posix_mem_align (4k) | N/A | Zero copy |
| 2 | XFER_CPU_GPU | Yes | cudaMallocHost() | cudaMalloc() (use of multiple CUDA streams for cuMemcpyAsync() | One copy |
| 3 | XFER_CPU_ASYNC_GPU | Yes | cudaMallocManaged() | cudaMallocManaged() (use cuMemAdvise() to set hints for managed memory + cuMemcpyPrefetchAsync()) | One copy (streaming buffer) |
| 4 | XFER_CPU_CACHED_GPU | No (use page cache) | cudaMallocHost() | cudaMalloc() (use of multiple CUDA streams for cuMemcpyAsync()) | Two copies |
| 5 | XFER_GPU_DIRECT_ASYNC | Yes | cudaMallocHost, malloc or mmap | cudaMalloc()/cuMemMap() | Zero copy |
| 6 | XFER_GPU_BATCH | Yes | cudaMallocHost, malloc or mmap | cudaMalloc()/cuMemMap() | Zero copy |
| 7 | XFER_GPU_BATCH_STREAM | Yes | cudaMallocHost, malloc or mmap | cudaMalloc()/cuMemMap() | Zero copy |

* Starting from GDS 1.7 release, if the poll mode is enabled through cufile.json then it will use poll mode. Otherwise, the XFER_GPU_DIRECT_ASYNC option would exercise stream-based async I/O mechanism

Similar to the Linux fio storage load generator, gdsio supports the use of config files that contain the parameter values to use for a gdsio execution. This offers an alternative to lengthy command line strings, and the ability to build a collection of config files that can easily be reused for testing different configurations and workloads. The gdsio config file syntax supports global parameters, as well as individual job parameters. There are sample gdsio config files installed with GDS in /usr/local/cuda/gds/tools. The files with the .gdsio extension are sample gdsio config files, and the README included in the same directory provides additional information on the command line and config file syntax for gdsio.

With these options and the support of parameter config files, it is a relatively simple process to run gdsio and assess performance using different data paths to/from GPU/CPU memory.

### 2.3.2. gds-stats Tool

The gds_stats tool is used to extract per-process statistics on the GDS IO. It can be used in conjunction with other generic tools (Linux iostat), and GPU-specific tools (nvidia-smi, the Data Center GPU Manager (DCGM) command line tool, dcgmi) to get a complete picture of data flow on the target system.

To use gds_stats, the profile:cufile_stats attribute in /etc/cufile.json must be set to 1, 2 or 3.

> Note The default value of 0 disables statistics collection.

The different levels provide an increasing amount of statistical data. When profile:cufile_stats is set to 3 (max level), the gds_stats utility provides a -l (level) CLI flag. Even when GDS is collecting level 3 stats, only level 1 or level 2 stats can be displayed.

In the example below, a gdsio job is started in the background, and level 3 gds_stats are extracted:

```text
dgx2> gdsio -D /nvme23/gds_dir -d 2 -w 8 -s 1G -i 1M -x 0 -I 0 -T 300 &
[1] 850272
dgx2> gds_stats -p 850272 -l 3
cuFile STATS VERSION : 3
GLOBAL STATS:
Total Files: 8
Total Read Errors : 0
Total Read Size (MiB): 78193
Read BandWidth (GiB/s): 6.32129
Avg Read Latency (us): 1044
Total Write Errors : 0
Total Write Size (MiB): 0
Write BandWidth (GiB/s): 0
Avg Write Latency (us): 0
READ-WRITE SIZE HISTOGRAM :
0-4(KiB): 0  0
4-8(KiB): 0  0
8-16(KiB): 0  0
16-32(KiB): 0  0
32-64(KiB): 0  0
64-128(KiB): 0  0
128-256(KiB): 0  0
256-512(KiB): 0  0
512-1024(KiB): 0  0
1024-2048(KiB): 78193  0
2048-4096(KiB): 0  0
4096-8192(KiB): 0  0
8192-16384(KiB): 0  0
16384-32768(KiB): 0  0
32768-65536(KiB): 0  0
65536-...(KiB): 0  0
PER_GPU STATS:
GPU 0 Read: bw=0 util(%)=0 n=0 posix=0 unalign=0 r_sparse=0 r_inline=0 err=0 MiB=0 Write: bw=0 util(%)=0 n=0 posix=0 unalign=0 err=0 MiB=0 BufRegister: n=0 err=0 free=0 MiB=0
GPU 1 Read: bw=0 util(%)=0 n=0 posix=0 unalign=0 r_sparse=0 r_inline=0 err=0 MiB=0 Write: bw=0 util(%)=0 n=0 posix=0 unalign=0 err=0 MiB=0 BufRegister: n=0 err=0 free=0 MiB=0
GPU 2 Read: bw=6.32129 util(%)=797 n=78193 posix=0 unalign=0 r_sparse=0 r_inline=0 err=0 MiB=78193 Write: bw=0 util(%)=0 n=0 posix=0 unalign=0 err=0 MiB=0 BufRegister: n=8 err=0 free=0 MiB=8
GPU 3 Read: bw=0 util(%)=0 n=0 posix=0 unalign=0 r_sparse=0 r_inline=0 err=0 MiB=0 Write: bw=0 util(%)=0 n=0 posix=0 unalign=0 err=0 MiB=0 BufRegister: n=0 err=0 free=0 MiB=0
. . .
GPU 15 Read: bw=0 util(%)=0 n=0 posix=0 unalign=0 r_sparse=0 r_inline=0 err=0 MiB=0 Write: bw=0 util(%)=0 n=0 posix=0 unalign=0 err=0 MiB=0 BufRegister: n=0 err=0 free=0 MiB=0
PER_GPU POOL BUFFER STATS:
PER_GPU POSIX POOL BUFFER STATS:
GPU 0 4(KiB) :0/0 1024(KiB) :0/0 16384(KiB) :0/0
GPU 1 4(KiB) :0/0 1024(KiB) :0/0 16384(KiB) :0/0
GPU 2 4(KiB) :0/0 1024(KiB) :0/0 16384(KiB) :0/0
. . .
GPU 14 4(KiB) :0/0 1024(KiB) :0/0 16384(KiB) :0/0
GPU 15 4(KiB) :0/0 1024(KiB) :0/0 16384(KiB) :0/0

PER_GPU RDMA STATS:
GPU 0000:34:00.0 :
GPU 0000:36:00.0 :
. . .
GPU 0000:39:00.0 :
GPU 0000:e5:00.0 :
GPU 0000:e7:00.0 :

RDMA MRSTATS:
peer name   nr_mrs      mr_size(MiB)
```

Here are the levels of gds_stats that are captured and displayed:

- Level 3. Shown above, includes (tarting at the top), a summary section, GLOBAL STATS, followed by a READ-WRITE SIZE HISTOGRAM section, PER_GPU STATS, PER_GPU POOL BUFFER STATS, PER_GPU POSIX POOL BUFFER STATS, PER_GPU RDMA STATS and RDMA MRSTATS.
- Level 2 The GLOBAL STATS and READ-WRITE SIZE HISTOGRAM sections.
- Level 1 GLOBAL STATS.

These are described as:

- GLOBAL STATS - Summary data including read/write throughput and latency.
- READ-WRITE SIZE HISTOGRAM - Distribution of the size of read and write IOs.
- PER_GPU STATS - Various statistics for each GPU, including read and write throughput, counters for sparse IOs, POSIX IOs, errors, unaligned IOs and data on registered buffers.

The next two stats provide information on the buffer pool used for bounce buffers for both GDS IO and POSIX IO. These pools use fixed size 1MB buffers in a 128MB pool (See “max_device_cache_size_kb” : 131072 in the /etc/cufile.json parameters). This pool is used when buffers are not registered, unaligned buffer or file offsets, and when the storage and GPU cross NUMA nodes (typically CPU sockets).

- PER_GPU POOL BUFFER STATS - Bounce buffer stats when GDS is in use.
- PER_GPU POSIX POOL BUFFER STATS - System memory bounce buffer stats when compat mode (POSIX IO) is used.

These last two stats provide data related to RDMA traffic when GDS is configured with Network Attached Storage (NAS):

- PER_GPU RDMA STATS - RDMA traffic.
- PER_GPU RDMA MRSTATS - RDMA memory registration data.

The gds_stats are very useful for understanding important aspects of the IO load. Not just performance (BandWidth and Latency), but also the IO size distribution for understanding an important attribute of the workload, and PER_GPU STATS enable a view into which GPUs are reading/writing data to/from the storage.

There are various methods that you can use to monitor gds_stats data at regular intervals, such as shell wrappers that define intervals and extract the data of interest. Additionally, the Linux watch command can be used to monitor gds_stats data at regular intervals:

```text
Every 1.0s: gds_stats -p 951816 | grep 'BandWidth\|Latency'
psg-dgx2-g02: Fri Nov 20 13:16:36 2020

Read BandWidth (GiB/s): 6.38327
Avg Read Latency (us): 1261
Write BandWidth (GiB/s): 0
Avg Write Latency (us): 0
```

In the above example, gds_stats was started using the Linux watch command:

```text
watch -n 1 "gds_stats -p 31470 | grep 'BandWidth\|Latency'"
```

This command results in the bandwidth and latency stats being updated in your Command Prompt window every second.

---
上一篇：[[GDS120-CG-Ch02-BenchmarkingGPUDirectStorage]]｜索引：[[GPUDirect_Storage/v1.20/ConfigurationGuide/_index|索引]]｜下一篇：[[GDS120-CG-Ch03-GPUDirectStorageBenchmarkingOnDirectAttachedStorage]]
