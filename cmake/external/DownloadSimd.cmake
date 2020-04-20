cmake_minimum_required(VERSION 2.8.12)

project(simd-download NONE)

include(ExternalProject)

ExternalProject_Add(simd
                    GIT_REPOSITORY "https://gitlab+deploy-token-69:uHrPm8X-x4JAq-n5hB6Q@git.supremind.info/algorithmteam/supreinfer/simd.git"
                    GIT_TAG "slim"
                    SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/simd"
                    BINARY_DIR "${CMAKE_BINARY_DIR}/simd-build"
                    CMAKE_ARGS "-DCMAKE_INSTALL_PREFIX=${PROJECT_SOURCE_DIR}/third_party/simd/build"
                               "-DCMAKE_BUILD_TYPE=Release"
                               "-DSIMD_TEST=OFF"
                               "-DSIMD_INFO=OFF"
                    BUILD_COMMAND "${CMAKE_COMMAND}" --build . --target install
                    INSTALL_COMMAND ""
                    TEST_COMMAND ""
                    )
