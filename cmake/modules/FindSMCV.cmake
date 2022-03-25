set(SMCV_USE_LIBS_TYPE "static" CACHE STRING "Use specified SMCV libraries")

set(SMCV_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/smcv CACHE PATH "Folder contains SMCV")

set(SMCV_DIR ${SMCV_ROOT_DIR})

find_path(SMCV_INCLUDE_DIRS
          NAMES smcv/smcv.hpp
          PATHS ${SMCV_DIR}
          PATH_SUFFIXES include
          NO_DEFAULT_PATH)

find_library(SMCV_STUB_LIBRARY
             NAMES smcv
             PATHS ${SMCV_DIR}
             PATH_SUFFIXES lib/stub
             NO_DEFAULT_PATH)

find_library(SMCV_SHARED_LIBRARY
             NAMES smcv
             PATHS ${SMCV_DIR}
             PATH_SUFFIXES lib
             NO_DEFAULT_PATH)

find_library(SMCV_STATIC_LIBRARY
             NAMES smcv_static
             PATHS ${SMCV_DIR}
             PATH_SUFFIXES lib
             NO_DEFAULT_PATH)

set(__looked_for SMCV_INCLUDE_DIRS SMCV_STUB_LIBRARY SMCV_SHARED_LIBRARY SMCV_STATIC_LIBRARY)

mark_as_advanced(SMCV_ROOT_DIR ${__looked_for})
unset(SMCV_DIR)

if ("${SMCV_USE_LIBS_TYPE}" STREQUAL "static")
  add_whole_archive_flag(${SMCV_STATIC_LIBRARY} SMCV_LIBRARIES)
  set(SMCV_LINK_LIBRARIES_KEYWORD PRIVATE)
elseif ("${SMCV_USE_LIBS_TYPE}" STREQUAL "shared")
  set(SMCV_LIBRARIES ${SMCV_SHARED_LIBRARY})
  set(SMCV_LINK_LIBRARIES_KEYWORD PUBLIC)
else ()
  set(SMCV_LIBRARIES ${SMCV_STUB_LIBRARY})
  set(SMCV_LINK_LIBRARIES_KEYWORD PUBLIC)
endif ()

if (SMCV_INCLUDE_DIRS)
  parse_header_single_define(${SMCV_INCLUDE_DIRS}/smcv/version.hpp
                             SMCV_VERSION_STRING
                             "[0-9]+\\.[0-9]+\\.[0-9]+")
  if (SMCV_VERSION_STRING)
    set(SMCV_VERSION ${SMCV_VERSION_STRING})
  else ()
    set(SMCV_VERSION "?")
  endif ()
endif ()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(SMCV
                                  REQUIRED_VARS ${__looked_for}
                                  VERSION_VAR SMCV_VERSION)
