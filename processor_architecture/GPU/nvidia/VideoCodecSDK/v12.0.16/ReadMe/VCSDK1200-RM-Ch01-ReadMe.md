---
title: Video Codec SDK 12.0 Read Me Ch1 - Read Me
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/read-me/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「Read Me」Ch1：Read Me。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/ReadMe
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - VideoCodec
  - v12-0
---

# 1. Read Me

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `Read_Me.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-AN-Ch01-NVIDIAHardwareVideoEncoder]]、[[VCSDK1200-NVDEC-AN-Ch01-NVIDIAHardwareVideoDecoder]]

### Release Notes

### What's new in Video Codec SDK 12.0

Encode Features:

- Fully accelerated AV1 encode.
- Support for 8K@60 FPS encode for AV1 and HEVC.

### Package Contents

This package contains the following:

- Sample applications demonstrating various encoding/decoding/transcoding capabilities
- [.\Samples\]
- NVIDIA video encoder API header
- [.\Interface\nvEncodeAPI.h]
- NVIDIA video decoder API headers
- [.\Interface\cuviddec.h]
- [.\Interface\nvcuvid.h]
- NVIDIA video decoder and encoder stub libraries
- [.\Lib\linux\stubs\x86_64\libnvcuvid.so]
- [.\Lib\linux\stubs\x86_64\libnvidia-encode.so]
- [.\Lib\linux\stubs\ppc64le\libnvcuvid.so]
- [.\Lib\linux\stubs\ppc64le\libnvidia-encode.so]
- [.\Lib\linux\stubs\aarch64\libnvcuvid.so]
- [.\Lib\linux\stubs\aarch64\libnvidia-encode.so]
- [.\Lib\Win32\nvcuvid.lib]
- [.\Lib\Win32\nvencodeapi.lib]
- [.\Lib\x64\nvcuvid.lib]
- [.\Lib\x64\nvencodeapi.lib]

The sample applications provided in the package are for demonstration purposes only and may not be fully tuned for quality and performance. Hence the users are advised to do their independent evaluation for quality and/or performance.

### System Requirements

- NVIDIA Maxwell/Pascal/Volta/Turing/Ampere/Ada GPU with hardware video accelerators
- Refer to the NVIDIA Video SDK developer zone web page (https://developer.nvidia.com/nvidia-video-codec-sdk) for GPUs which support video encoding and decoding acceleration.
- Video Codec SDK can be downloaded from https://developer.nvidia.com/nvidia-video-codec-sdk
- Video Codec SDK is available in GitLab at https://gitlab.com/nvidia/video/video-codec-sdk
- Documents can be browsed online at https://docs.nvidia.com/video-technologies/video-codec-sdk/index.html
- Windows: Driver version 522.25 or higher
- Linux: Driver version 520.56.06 or higher
- CUDA 11.0 or higher Toolkit
- Visual Studio Solution and Linux Makefiles can now be generated using CMake. CMake 3.9 or later is required for SDK 10.0 and higher. Self-extracting scripts or installers for CMake can be downloaded from https://cmake.org/download/.

Note: NVIDIA Video Codec SDK is now supported on IBM Power9 class server with NVIDIA Tesla V100 (SXM2) GPU.

### Windows Configuration Requirements

- DirectX SDK is needed. You can download the latest SDK from Microsoft's DirectX website.
- The Vulkan SDK needs to be installed in order to build and run the AppMotionEstimationVkCuda sample application.
- In order to build and run AppEncD3D12 sample application, Windows 20H1 or later is required. Visual Studio 2017 and above should be used for building and running this application. This application also requires Agility SDK. To configure Agility SDK :
- Download Agility SDK (D3D12SDKVersion 606 or later) and set the following cmake variables while generating the projects
 AppEncD3D12 project will not be generated if the above cmake variables are not set.
- AGILITY_SDK_BIN : to point to the directory containing the D3D12Core.dll for the platform.
- AGILITY_SDK_VER : D3D12SDKVersion of the Agility SDK version used.

AppEncD3D12 project will not be generated if the above cmake variables are not set.

- On building AppEncD3D12, D3D12 directory which contains the required dlls from Agility SDK is created along with AppEncD3D12.exe. Make sure to copy the D3D12 directory along with AppEncD3D12.exe if the executable is moved to some other location
- In Windows, the following environment variables must be set to build the sample applications included with the SDK
- DXSDK_DIR: pointing to the DirectX SDK root directory.
- VULKAN_SDK: pointing to Vulkan SDK install directory.
- The CUDA Toolkit and the related environment variables are optional to install if the client has Video Codec SDK 8.0. However, they are mandatory if client has Video Codec SDK 8.1 or above on his/her machine.
- Plus all the requirements under System Requirements and Common to all OS platforms

### Linux Configuration Requirements

- X11 and OpenGL, GLUT, GLEW libraries for video playback and display
- CUDA Toolkit is mandatory if client has Video Codec SDK 8.1 or above on his/her machine.
- Libraries and headers from the FFmpeg project which can be downloaded and installed using the distribution's package manager or compiled from source.
- The sample applications have been compiled and tested against the libraries and headers from FFmpeg- 4.4. The source code of FFmpeg- 4.4 has been included in this SDK package. While configuring FFmpeg on Linux, it is recommended not to use 'disable-decoders' option. This configuration is known to have a channel error (XID 31) while executing sample applications with certain clips and/or result in an unexpected behavior.
- To build/use sample applications that depend on FFmpeg, users may need to
- Add the directory (/usr/local/lib/pkgconfig by default) to the PKG_CONFIG_PATH environment variable. This is required by the Makefile to determine the include paths for the FFmpeg headers.
- Add the directory where the FFmpeg libraries are installed to the LD_LIBRARY_PATH environment variable. This is required for resolving runtime dependencies on FFmpeg libraries.
- Stub libraries (libnvcuvid.so and libnvidia-encode.so) have been included as part of the SDK package, in order to aid development of applications on systems where the NVIDIA driver has not been installed. The sample applications in the SDK will link against these stub libraries as part of the build process. However, users need to ensure that the stub libraries are not referenced when running the sample applications. A driver compatible with this SDK needs to be installed in order for the sample applications to work correctly.
- The Vulkan SDK needs to be installed in order to build and run the AppMotionEstimationVkCuda sample application.
- Plus all the requirements under System Requirements and Common to all OS platforms

### Windows Subsystem for Linux (WSL) Configuration Requirements

- CUDA Toolkit is mandatory to use Video Codec SDK 8.1 and higher".
- Add the directory /usr/lib/wsl/lib to PATH environment variable, if not added by default. This is required to include path for the WSL libraries.
- Libraries and headers from the FFmpeg project which can be downloaded and installed using the distribution's package manager or compiled from source.
- The sample applications have been compiled and tested against the libraries and headers from FFmpeg- 4.4. The source code of FFmpeg- 4.4 has been included in this SDK package. While configuring FFmpeg on WSL, it is recommended not to use 'disable-decoders' option. This configuration is known to have a channel error (XID 31) while executing sample applications with certain clips and/or result in an unexpected behavior.
- To build/use sample applications that depend on FFmpeg, users may need to
- Add the directory (/usr/local/lib/pkgconfig by default) to the PKG_CONFIG_PATH environment variable. This is required by the Makefile to determine the include paths for the FFmpeg headers.
- Add the directory where the FFmpeg libraries are installed to the LD_LIBRARY_PATH environment variable. This is required for resolving runtime dependencies on FFmpeg libraries.
- Plus all the requirements under System Requirements and Common to all OS platforms

### Common to all OS platforms

- CUDA toolkit can be downloaded from http://developer.nvidia.com/cuda/cuda-toolkit
- Vulkan SDK can be downloaded from https://vulkan.lunarg.com/sdk/home. Alternatively, it can be installed by using the distribution's package manager.

### Building Samples

Video Codec SDK uses CMake for building the samples. To build the samples, follow these steps:

### Windows:

- Install all dependencies for Windows, as specified in Windows Configuration Requirements
- Extract the contents of the SDK into a folder.
- Create a subfolder named "build" in Video_Codec_SDK_x.y.z/Samples
- Open a command prompt in the "build" folder and run the following command, depending upon the version of Visual Studio on your computer.
 For AppEncD3D12 project to be generated, cmake variables AGILITY_SDK_BIN and AGILITY_SDK_VER has to be set as mentioned in Windows Configuration Requirements. Add the following options to the above commands to set this cmake variables.
 AppEncD3D12 project will not be generated if the above options are omitted.
- Visual Studio 2019: cmake -G"Visual Studio 16 2019" -A"x64" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=. ..
- Visual Studio 2017: cmake -G"Visual Studio 15 2017" -A"x64" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=. ..
- Visual Studio 2015: cmake -G"Visual Studio 14 2015" -A"x64" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=. ..

For AppEncD3D12 project to be generated, cmake variables AGILITY_SDK_BIN and AGILITY_SDK_VER has to be set as mentioned in Windows Configuration Requirements. Add the following options to the above commands to set this cmake variables.

- -DAGILITY_SDK_BIN=<Path to Agility SDK folder containing D3D12Core.dll> -DAGILITY_SDK_VER=<D3D12SDKVersion of Agility SDK>

AppEncD3D12 project will not be generated if the above options are omitted.

This command will generate the necessary Visual Studio project files in the "build" folder. You can open NvCodec.sln file in Visual Studio and build. Alternatively, following command can be used to build the solution:

cmake --build . --target install --config Release

The application binaries will be available in Samples/build. Please note that the applications are validated only for x64 platform.

### Linux:

- Install all dependencies for Linux, as specified in Linux Configuration Requirements.
- Extract the contents of the SDK into a folder.
- Create a subfolder named "build" in Video_Codec_SDK_x.y.z/Samples
- Use the following command to build samples in release mode.
- cmake -DCMAKE_BUILD_TYPE=Release ..
- make
- make install

This will build and install the binaries of the sample applications. The application binaries will be available in the folder Samples/build.

### Windows Subsystem for Linux:

- Install all dependencies for Windows Subsystem for Linux, as specified in Windows Subsystem for Linux (WSL) Configuration Requirements.
- Follow the build and installation steps provided above for Linux. Applications using OpenGL and Vulkan will not be built.

---
上一篇：（首篇）｜索引：[[VideoCodecSDK/v12.0.16/ReadMe/_index|索引]]｜下一篇：[[VCSDK1200-RM-Notices]]
