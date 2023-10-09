cmake_minimum_required(VERSION 2.8.12)

project(shadow-download NONE)

include(ExternalProject)

ExternalProject_Add(shadow
                    GIT_REPOSITORY "https://gitlab+deploy-token-42:q5-x_K9T-mPtF4HwNjts@git.supremind.info/algorithmteam/supreinfer/download-shadow.git"
                    GIT_TAG "master"
                    SOURCE_DIR "@PROJECT_SOURCE_DIR@/third_party/shadow"
                    BINARY_DIR "@CMAKE_BINARY_DIR@/shadow-build"
                    CMAKE_ARGS "-DCMAKE_INSTALL_PREFIX=@PROJECT_SOURCE_DIR@/third_party/shadow"
                               "-DUSE_CUDA=@USE_CUDA@"
                               "-DUSE_CANN=@USE_CANN@"
                               "-DUSE_MetaX=@USE_MetaX@"
                               "-DSHADOW_VERSION=0.5.0"
                               "-DSHADOW_PLATFORM=@CMAKE_SYSTEM_NAME@"
                               "-DSHADOW_ARCH=@CMAKE_SYSTEM_PROCESSOR@"
                    BUILD_COMMAND ""
                    INSTALL_COMMAND ""
                    TEST_COMMAND ""
                    )
