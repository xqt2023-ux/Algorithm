cmake_minimum_required(VERSION 2.8.12)

project(pybind11-download NONE)

include(ExternalProject)

ExternalProject_Add(pybind11
                    GIT_REPOSITORY "https://github.com/pybind/pybind11.git"
                    GIT_TAG "v2.10.1"
                    SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/pybind11"
                    BINARY_DIR "${CMAKE_BINARY_DIR}/pybind11-build"
                    CMAKE_ARGS "-DCMAKE_INSTALL_PREFIX=${PROJECT_SOURCE_DIR}/third_party/pybind11/build"
                               "-DCMAKE_BUILD_TYPE=Release"
                               "-DPYBIND11_TEST=OFF"
                               "-DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}"
                    BUILD_COMMAND "${CMAKE_COMMAND}" --build . --target install
                    INSTALL_COMMAND ""
                    TEST_COMMAND ""
                    )
