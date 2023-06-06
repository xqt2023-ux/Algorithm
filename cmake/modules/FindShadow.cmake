set(Shadow_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/shadow CACHE PATH "Folder contains Shadow")

set(Shadow_DIR ${Shadow_ROOT_DIR})

find_path(Shadow_INCLUDE_DIRS
          NAMES shadow/shadow.hpp
          PATHS ${Shadow_DIR}
          PATH_SUFFIXES include
          NO_DEFAULT_PATH)

find_library(Shadow_LIBRARIES
             NAMES shadow
             PATHS ${Shadow_DIR}
             PATH_SUFFIXES lib
             NO_DEFAULT_PATH)

set(__looked_for Shadow_INCLUDE_DIRS Shadow_LIBRARIES)

mark_as_advanced(Shadow_ROOT_DIR ${__looked_for})
unset(Shadow_DIR)

if (Shadow_INCLUDE_DIRS)
  parse_header_single_define(${Shadow_INCLUDE_DIRS}/shadow/version.hpp
                             SHADOW_VERSION_STRING
                             "[0-9]+\\.[0-9]+\\.[0-9]+")
  if (SHADOW_VERSION_STRING)
    set(Shadow_VERSION ${SHADOW_VERSION_STRING})
  else ()
    set(Shadow_VERSION "?")
  endif ()
endif ()

if (Shadow_LIBRARIES)
  set(Shadow_BACKEND_LIBRARIES)
  get_filename_component(fil_dir ${Shadow_LIBRARIES} DIRECTORY)
  file(GLOB backends "${fil_dir}/libshadow_*.so" "${fil_dir}/shadow_*.dll")
  foreach (backend ${backends})
    if (NOT IS_DIRECTORY ${backend})
      list(APPEND Shadow_BACKEND_LIBRARIES ${backend})
    endif ()
  endforeach ()
endif ()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Shadow
                                  REQUIRED_VARS ${__looked_for}
                                  VERSION_VAR Shadow_VERSION)
