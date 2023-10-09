cmake_minimum_required(VERSION 2.8.12)

project(smcv-download NONE)

include(ExternalProject)

ExternalProject_Add(smcv
                    GIT_REPOSITORY "https://gitlab+deploy-token-86:UYBrs4gyxqfP5zBzeAx2@git.supremind.info/algorithmteam/supreinfer/download-smcv.git"
                    GIT_TAG "master"
                    SOURCE_DIR "@PROJECT_SOURCE_DIR@/third_party/smcv"
                    BINARY_DIR "@CMAKE_BINARY_DIR@/smcv-build"
                    CMAKE_ARGS "-DCMAKE_INSTALL_PREFIX=@PROJECT_SOURCE_DIR@/third_party/smcv"
                               "-DUSE_CUDA=@SMCV_USE_CUDA@"
                               "-DUSE_CANN=@USE_CANN@"
                               "-DUSE_MetaX=@USE_MetaX@"
                               "-DSMCV_VERSION=0.2.0"
                               "-DSMCV_PLATFORM=@CMAKE_SYSTEM_NAME@"
                               "-DSMCV_ARCH=@CMAKE_SYSTEM_PROCESSOR@"
                    BUILD_COMMAND ""
                    INSTALL_COMMAND ""
                    TEST_COMMAND ""
                    )
