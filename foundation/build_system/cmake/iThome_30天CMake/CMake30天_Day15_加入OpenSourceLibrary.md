---
title: CMake30天 Day 15 加入 Open source library
source: https://ithelp.ithome.com.tw/articles/10318831
author: erichung0404
published: 2023-09-15
created: 2026-11-04
description: 用 FetchContent 直接從 GitHub 以 tag 下載 fmt 與 googletest，並以 gtest 與 add_test 寫出第一個 ctest 測試。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - FetchContent
  - googletest
  - ctest
  - add_test
  - ithome-ironman
---

# CMake30天 Day 15 加入 Open source library

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day14_加入SystemLibrary]]｜下一篇：[[CMake30天_Day16_管理Library版本]]

## 本日重點

- Day 14 需先手動下載、build、安裝才能引入；今天改用 `FetchContent_Declare(Git)` 直接下載 GitHub 專案並指定 tag。
- 搭配 Day 12 的 Link Seams（[[CMake30天_Day12_寫出我的第一個Library]]）：把使用 fmt 的功能拆成獨立 static library，測試時 mock 掉。

## FetchContent 下載 fmt 與 googletest

```cmake
include(FetchContent)
set(FETCHCONTENT_QUIET OFF)          # 關閉 quiet，才看得到下載與 populate 的過程

FetchContent_Declare(fmt
  GIT_REPOSITORY  https://github.com/fmtlib/fmt.git
  GIT_REMOTE_NAME origin
  GIT_TAG         10.1.1             # 指定 tag（也可用 commit hash）
  GIT_SHALLOW     TRUE               # 只抓最新一層，加快下載
)
FetchContent_Declare(googletest
  GIT_REPOSITORY  https://github.com/google/googletest.git
  GIT_REMOTE_NAME origin
  GIT_TAG         v1.14.0
  GIT_SHALLOW     TRUE
)
FetchContent_MakeAvailable(fmt googletest)   # 一次加入，順序問題見 Day 13
```

- log 會顯示 `Populating fmt`、`Performing download step (git clone)`，最後 `Completed ...-populate`。
- 先 Declare 全部再一起 MakeAvailable 的原因見 [[CMake30天_Day13_更多Library]]。

## Link External Targets

- 需要知道 googletest 提供哪些 targets：查官方文件，範例要 link `GTest::gtest_main`。

## 寫第一個測試

```cpp
// src/test/test_main.cpp
#include <gtest/gtest.h>

namespace {
TEST(UsageTest, CanUseGoogleTest) {
  SUCCEED();                       // 直接通過
}
}  // anonymous namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);   // 初始化 gtest
  return RUN_ALL_TESTS();                   // 執行所有測試
}
```

```cmake
# src/test/CMakeLists.txt
add_executable(TestMain test_main.cpp)
target_link_libraries(TestMain PRIVATE GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(TestMain)     # 自動把 gtest 的 test cases 註冊給 ctest
```

執行：`ctest --test-dir build`，會看到 `UsageTest.CanUseGoogleTest ... Passed`。如何使用 GoogleTest 不在本系列範圍。

## 不用 googletest：`add_test()`

```cmake
add_test(NAME <name> COMMAND <command> [<arg>...]
         [CONFIGURATIONS <config>...]
         [WORKING_DIRECTORY <dir>]
         [COMMAND_EXPAND_LISTS])
```

| 參數 | 說明 |
|---|---|
| `NAME` | 測試名稱 |
| `COMMAND` | 若是 executable 名稱，路徑在 build directory（`CMAKE_CURRENT_BINARY_DIR`） |
| `CONFIGURATIONS` | 搭配 `ctest -C <build-config>` 指定 build type |
| `WORKING_DIRECTORY` | 指定 COMMAND 執行的路徑 |
| `COMMAND_EXPAND_LISTS` | 先展開 COMMAND 的 list 引數 |

```cmake
add_executable(TestMain test_main.cpp)
target_link_libraries(TestMain PRIVATE GTest::gtest_main)
add_test(NAME TestMain COMMAND TestMain)    # 結果與 gtest_discover_tests 相同
```

- 補充（非原文）：`add_test()` 通常需要先在最上層呼叫 `enable_testing()`，ctest 才找得到；原文範例以 googletest 流程為主。

## 下一步

- 外部套件引入方式介紹完，接著要管理自己 library 的版本，見 [[CMake30天_Day16_管理Library版本]]。
