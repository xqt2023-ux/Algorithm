include(FindPackageHandleStandardArgs)

set(Shadow_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/shadow/build CACHE PATH "Folder contains Shadow")

set(Shadow_DIR ${Shadow_ROOT_DIR})

find_path(Shadow_INCLUDE_DIRS
          NAMES core/network.hpp
          PATHS ${Shadow_DIR}
          PATH_SUFFIXES include
          NO_DEFAULT_PATH)

find_library(Shadow_LIBRARIES
             NAMES shadow
             PATHS ${Shadow_DIR}
             PATH_SUFFIXES lib
             NO_DEFAULT_PATH)

find_package_handle_standard_args(Shadow DEFAULT_MSG Shadow_INCLUDE_DIRS Shadow_LIBRARIES)

if (Shadow_FOUND)
  parse_header_single_define(${Shadow_INCLUDE_DIRS}/core/config.hpp
                             SHADOW_VERSION_STRING
                             "[0-9]+\\.[0-9]+\\.[0-9]+")
  if (NOT SHADOW_VERSION_STRING)
    set(Shadow_VERSION "?")
  else ()
    set(Shadow_VERSION ${SHADOW_VERSION_STRING})
  endif ()
  if (NOT Shadow_FIND_QUIETLY)
    message(STATUS "Found Shadow: ${Shadow_INCLUDE_DIRS}, ${Shadow_LIBRARIES}")
  endif ()
  mark_as_advanced(Shadow_ROOT_DIR Shadow_INCLUDE_DIRS Shadow_LIBRARIES)
else ()
  if (Shadow_FIND_REQUIRED)
    message(FATAL_ERROR "Could not find Shadow")
  endif ()
endif ()
