cmake_minimum_required(VERSION 3.8)
project(algorithm)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-declarations")
add_definitions(-DUSE_Protobuf)
add_definitions(-DUSE_OpenCV)

if (NOT CMAKE_INSTALL_PREFIX)
    message(STATUS "CMake install prefix not set - defaulting to ${CMAKE_BINARY_DIR}/distribute")
    set(CMAKE_INSTALL_PREFIX ${CMAKE_BINARY_DIR}/distribute)
endif ()

if (NOT CMAKE_BUILD_TYPE)
    message(STATUS "Build type not set - defaulting to Release")
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build from: Release Debug." FORCE)
endif ()

if (NOT MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -fPIC")
else ()
    set(CMAKE_CONFIGURATION_TYPES "Release;Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /MP /wd4005 /wd4018 /wd4244 /wd4267 /wd4291 /wd4305 /wd4309 /wd4800 /wd4819 /wd4996")
endif ()

set(OpenCV_DIR "/usr/local/Cellar/opencv@2/2.4.13.6_2/share/OpenCV" CACHE PATH "OpenCV root directory")

include(cmake/Utils.cmake)
include(cmake/Dependencies.cmake)
include_directories(src)

add_subdirectory(src)
include_directories(/root/my/analyzer/third_party/shadow/build/include)
include_DIRECTORIES(/root/my/analyzer/third_party/rapidjson)
add_library(${PROJECT_NAME} SHARED ${${PROJECT_NAME}_lib_src})
target_link_libraries(${PROJECT_NAME} ${${PROJECT_NAME}_LINKER_LIBS})
install(TARGETS ${PROJECT_NAME} DESTINATION ${${PROJECT_NAME}_INSTALL_LIB_PREFIX})
add_executable(main /root/my/analyzer/analyzer/tools/algorithm/example/classify/main.cpp)
target_link_libraries(main ${PROJECT_NAME} /root/my/analyzer/third_party/shadow/build/lib/libshadow.so /usr/local/lib/libprotobuf.so)
