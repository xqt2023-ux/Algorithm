#!/bin/bash

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../" && pwd)"
BUILD_ROOT=$PROJECT_ROOT/build

######################### Building Project #########################
echo "============================================================"
echo "Building project ... "
echo "Building directory $BUILD_ROOT"
echo "============================================================"

mkdir -p "$BUILD_ROOT" && cd "$BUILD_ROOT"

CMAKE_ARGS=()

if [ -x "$(command -v ninja)" ]; then
  CMAKE_ARGS+=("-GNinja")
fi

CMAKE_ARGS+=("-DCMAKE_INSTALL_PREFIX=$BUILD_ROOT")
CMAKE_ARGS+=("-DCMAKE_BUILD_TYPE=Release")
CMAKE_ARGS+=("-DSHADOW_VERSION=0.2.0")
CMAKE_ARGS+=("-DUSE_CUDA=ON")
CMAKE_ARGS+=("-DUSE_CUDNN=ON")
CMAKE_ARGS+=("-DUSE_TensorRT=ON")
CMAKE_ARGS+=("-DUSE_Protobuf=ON")
CMAKE_ARGS+=("-DUSE_OpenCV=ON")
CMAKE_ARGS+=("-DBUILD_EXAMPLES=ON")
CMAKE_ARGS+=("-DBUILD_SHARED_LIBS=ON")

CMAKE_ARGS+=("$@")

cmake .. ${CMAKE_ARGS[*]}

if [ "$(uname)" == "Darwin" ]; then
    cmake --build . --target install -- "-j$(sysctl -n hw.ncpu)"
else
    cmake --build . --target install -- "-j$(nproc)"
fi
