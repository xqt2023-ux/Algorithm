include(FindPackageHandleStandardArgs)

set(Simd_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/simd/build CACHE PATH "Folder contains Simd")

set(Simd_DIR ${Simd_ROOT_DIR})

find_path(Simd_INCLUDE_DIRS
          NAMES Simd/SimdLib.h
          PATHS ${Simd_DIR}
          PATH_SUFFIXES include
          NO_DEFAULT_PATH)

find_library(Simd_LIBRARIES
             NAMES Simd
             PATHS ${Simd_DIR}
             PATH_SUFFIXES lib
             NO_DEFAULT_PATH)

find_package_handle_standard_args(Simd DEFAULT_MSG Simd_INCLUDE_DIRS Simd_LIBRARIES)

if (Simd_FOUND)
  if (NOT Simd_FIND_QUIETLY)
    message(STATUS "Found Simd: ${Simd_INCLUDE_DIRS}, ${Simd_LIBRARIES}")
  endif ()
  mark_as_advanced(Simd_ROOT_DIR Simd_INCLUDE_DIRS Simd_LIBRARIES)
else ()
  if (Simd_FIND_REQUIRED)
    message(FATAL_ERROR "Could not find Simd")
  endif ()
endif ()
