---
title: cuDNN 8.9.7 Installation Guide Ch02 - Installing cuDNN on Windows
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/install-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Installation Guide 第 2 章：Installing cuDNN on Windows
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/InstallGuide
tags:
  - cuDNN
  - install
  - nvidia
  - GPU
---

# 第 2 章 Installing cuDNN on Windows

> 官方章節：2. Installing cuDNN on Windows

- Windows 流程與 Linux 類似：驅動、CUDA Toolkit、下載 zip、複製 bin／include／lib 並設定環境變數、升級與疑難排解。

## 官方內容（節錄）

## 2.1. Prerequisites

### 2.1.1. Installing NVIDIA Graphic Drivers

- Go to: NVIDIA download drivers
- Select the GPU and OS version from the drop-down menus.
- Download and install the NVIDIA driver as indicated on that web page. For more information, select the ADDITIONAL INFORMATION tab for step-by-step instructions for installing a driver.
- Restart your system to ensure that the graphics driver takes effect.

### 2.1.2. Installing the CUDA Toolkit for Windows

## 2.2. Downloading cuDNN for Windows

In order to download cuDNN, ensure you are registered for the NVIDIA Developer Program.

- Go to: NVIDIA cuDNN home page.
- Click Download.
- Complete the short survey and click Submit.
- Accept the Terms and Conditions. A list of available download versions of cuDNN displays.
- Select the cuDNN version that you want to install. A list of available resources displays.
- Download the cuDNN package for Windows (zip).

## 2.3. Installing on Windows

You must replace 8.x and 8.x.y.z with your specific cuDNN version.

Package installation (zip)

In the following steps, the package directory path is referred to as <packagepath>.

- Navigate to your <packagepath> directory containing the cuDNN package.
- Unzip the cuDNN package.cudnn-windows-x86_64-*-archive.zip
```c
cudnn-windows-x86_64-*-archive.zip
```

- Copy the following files from the unzipped package into the NVIDIA cuDNN directory. Copy bin\cudnn*.dll to C:\Program Files\NVIDIA\CUDNN\v8.x\bin. Copy include\cudnn*.h to C:\Program Files\NVIDIA\CUDNN\v8.x\include. Copy lib\cudnn*.lib to C:\Program Files\NVID…
- Copy bin\cudnn*.dll to C:\Program Files\NVIDIA\CUDNN\v8.x\bin.
- Copy include\cudnn*.h to C:\Program Files\NVIDIA\CUDNN\v8.x\include.
- Copy lib\cudnn*.lib to C:\Program Files\NVIDIA\CUDNN\v8.x\lib.
- Set the following environment variable to point to where cuDNN is located. To access the value of the $(PATH) environment variable, perform the following steps: Open a command prompt from the Start menu. Type Run and hit Enter. Issue the control sysdm.cpl comm…
- Open a command prompt from the Start menu.
- Type Run and hit Enter.
- Issue the control sysdm.cpl command.
- Select the Advanced tab at the top of the window.
- Click Environment Variables at the bottom of the window.
- Add the NVIDIA cuDNN bin directory path to the PATH variable:Variable Name: PATH Value to Add: C:\Program Files\NVIDIA\CUDNN\v8.x\bin
```c
Variable Name: PATH 
Value to Add: C:\Program Files\NVIDIA\CUDNN\v8.x\bin
```

- Add cuDNN to your Visual Studio project. Open the Visual Studio project, right-click on the project name in Solution Explorer, and choose Properties. Click VC++ Directories and append C:\Program Files\NVIDIA\CUDNN\v8.x\include to the Include Directories field.…
- Open the Visual Studio project, right-click on the project name in Solution Explorer, and choose Properties.
- Click VC++ Directories and append C:\Program Files\NVIDIA\CUDNN\v8.x\include to the Include Directories field.
- Click Linker > General and append C:\Program Files\NVIDIA\CUDNN\v8.x\lib to the Additional Library Directories field.
- Click Linker > Input and append cudnn.lib to the Additional Dependencies field and click OK.

## 2.4. Upgrading cuDNN

## 2.5. Troubleshooting


---
上一章：[[cuDNN897-IG-Ch01-InstallOnLinux]]｜索引：[[cuDNN/v8.9.7/InstallGuide/_index|索引]]｜下一章：[[cuDNN897-IG-Ch03-BuildCudnnProgram]]
