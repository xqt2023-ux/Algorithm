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

set(__looked_for Simd_INCLUDE_DIRS Simd_LIBRARIES)

mark_as_advanced(Simd_ROOT_DIR ${__looked_for})
unset(Simd_DIR)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Simd
                                  REQUIRED_VARS ${__looked_for})
