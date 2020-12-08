cmake_minimum_required(VERSION 2.8.12)

project(shadow-download NONE)

include(ExternalProject)

ExternalProject_Add(shadow
                    GIT_REPOSITORY "https://gitlab+deploy-token-42:q5-x_K9T-mPtF4HwNjts@git.supremind.info/algorithmteam/supreinfer/download-shadow.git"
                    GIT_TAG "master"
                    SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/shadow"
                    BINARY_DIR "${CMAKE_BINARY_DIR}/shadow-build"
                    CMAKE_ARGS "-DCMAKE_INSTALL_PREFIX=${PROJECT_SOURCE_DIR}/third_party/shadow/build"
                               "-DUSE_CUDA=${USE_CUDA}"
                               "-DUSE_CUDNN=${USE_CUDNN}"
                               "-DUSE_TensorRT=${USE_TensorRT}"
                               "-DSHADOW_VERSION=${SHADOW_VERSION}"
                    BUILD_COMMAND ""
                    INSTALL_COMMAND ""
                    TEST_COMMAND ""
                    )
