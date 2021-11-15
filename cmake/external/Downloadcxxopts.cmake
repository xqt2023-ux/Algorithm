cmake_minimum_required(VERSION 2.8.12)

project(cxxopts-download NONE)

include(ExternalProject)

ExternalProject_Add(cxxopts
                    GIT_REPOSITORY "https://github.com/jarro2783/cxxopts"
                    GIT_TAG "master"
                    SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/cxxopts"
                    BINARY_DIR "${CMAKE_BINARY_DIR}/cxxopts-build"
                    CONFIGURE_COMMAND ""
                    BUILD_COMMAND ""
                    INSTALL_COMMAND ""
                    TEST_COMMAND ""
                    )
