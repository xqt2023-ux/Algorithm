cmake_minimum_required(VERSION 2.8.12)

project(tbb-download NONE)

include(ExternalProject)

ExternalProject_Add(tbb
                    GIT_REPOSITORY "https://github.com/oneapi-src/oneTBB.git"
                    GIT_TAG "v2021.3.0"
                    SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/tbb"
                    BINARY_DIR "${CMAKE_BINARY_DIR}/tbb-build"
                    CMAKE_ARGS "-DCMAKE_INSTALL_PREFIX=${PROJECT_SOURCE_DIR}/third_party/tbb/build"
                               "-DCMAKE_BUILD_TYPE=Release"
                               "-DTBB_TEST=OFF"
                    BUILD_COMMAND "${CMAKE_COMMAND}" --build . --target install
                    INSTALL_COMMAND ""
                    TEST_COMMAND ""
                    )
