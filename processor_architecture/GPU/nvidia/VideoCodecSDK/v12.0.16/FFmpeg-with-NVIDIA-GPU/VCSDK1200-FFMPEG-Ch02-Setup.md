---
title: Video Codec SDK 12.0 Using FFmpeg with NVIDIA GPU Hardware Acceleration Ch2 - Setup
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/ffmpeg-with-nvidia-gpu/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「Using FFmpeg with NVIDIA GPU Hardware Acceleration」Ch2：Setup。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/FFmpeg-with-NVIDIA-GPU
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVENC
  - v12-0
---

# 2. Setup

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `Using_FFmpeg_with_NVIDIA_GPU_Hardware_Acceleration.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-PG-Ch01-Introduction]]、[[VCSDK1200-NVDEC-PG-Ch01-Overview]]

### Hardware Setup

FFmpeg with NVIDIA GPU acceleration requires a system with Linux or Windows operating system and a supported NVIDIA GPU.

For a list of supported GPUs, refer to https://developer.nvidia.com/nvidia-video-codec-sdk .

For the rest of this document, it is assumed that the system being used has a GPU which has both NVENC and NVDEC.

### Software Setup

### Prerequisites

FFmpeg supports both Windows and Linux. FFmpeg has been compiled and tested with Microsoft Visual Studio 2013 SP2 and above (Windows), MinGW (msys2-x86_64-20161025) (Windows) and gcc 4.8 and above (Linux) compilers.

FFmpeg requires separate git repository nvcodec-headers for NV-accelerated ffmpeg build.

To compile FFmpeg, the CUDA toolkit must be installed on the system, though the CUDA toolkit is not needed to run the FFmpeg compiled binary.

Before using FFmpeg, it is recommended to refer to the FFmpeg documentation, note the version of the Video Codec SDK it uses, and ensure that the minimum driver required for that version of the Video Codec SDK is installed.

### Compiling FFmpeg

FFmpeg is an open-source project. Download the FFmpeg source code repository and compile it using an appropriate compiler.

More Information on building FFmpeg can be found at: https://trac.ffmpeg.org/wiki/CompilationGuide

### Compiling for Linux

FFmpeg with NVIDIA GPU acceleration is supported on all Linux platforms.

To compile FFmpeg on Linux, do the following:

- Clone ffnvcodec
- Install ffnvcodec
- Clone FFmpeg's public GIT repository.
- Install necessary packages.
- Configure
- Compile
- Install the libraries.

### Compiling for Windows

FFmpeg with NVIDIA GPU acceleration is supported on all Windows platforms, with compilation through Media Autobuild Suite

To compile FFmpeg on Windows, do the following:

- Clone Media Autobuild Suite GIT repository.
- Go to the folder media-autobuild_suite and run media-autobuild_suite.bat
- Select the 64 bit build system
- Select the non free license
- Choose the libraries that you want to include in your build (license restrictions may apply for some libraries)

After selecting all the options, the Media Autobuild Suite script will download the MingW environment and all the required dependencies. It will also clone the FFMPEG and other relevant repositories. The script will then compile all the components and build the final executable that can be found in the build\ffmpeg-git subfolder.

### Compiling for Windows Subsystem for Linux (WSL)

FFmpeg with NVIDIA GPU acceleration is supported on WSL. To compile FFmpeg on WSL, follow the steps as specified in Compiling for Linux.

### Commonly faced issues and tips to resolve them

- Common compilation issues
- FFmpeg TOT may be broken at times. Please check out a release version if it is broken, or use an older snapshot.
- Make sure you are using mingw64 for a 64-bit system. Using mingw32 would result in errors such as - “Relocation truncated to fit - R_X86_64_32”.
- Msys (and not Msys2) cannot launch the mingw64 command shell. It can only launch the mingw32 shell.
- Make sure cuda.h is available in /usr/local/cuda/include along with SDK header files. It is required for enabling NVCUVID, otherwise the configuration will lead to an error - “CUDA Not found”.
- Not specifying --extra-ldflags in the correct format will lead to error - argument not recognized.
- nvcc from CUDA toolkit version 11.0 or higher does not support compiling for 'compute_30'. This will cause the configure script to fail with the message 'ERROR: failed checking for nvcc.'. To work around this error, use --nvccflags=&quot;-gencode arch=compute_52,code=sm_52 -O2&quot; which overrides the default nvcc flags.
- Common run-time issues
- Use -vsync 0 option with decode to prevent FFmpeg from creating output YUV with duplicate and extra frames.
- Msys2 gives errors such as - "Libbz2-1.dll missing from your computer” while running FFmpeg. Workaround for this error - Copy all DLLs under C:\msys64\mingw64\bin in the folder where ffmpeg.exe is present.

---
上一篇：[[VCSDK1200-FFMPEG-Ch01-Introduction]]｜索引：[[VideoCodecSDK/v12.0.16/FFmpeg-with-NVIDIA-GPU/_index|索引]]｜下一篇：[[VCSDK1200-FFMPEG-Ch03-BasicTesting]]
