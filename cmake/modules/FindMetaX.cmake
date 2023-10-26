set(MetaX_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/metax CACHE PATH "Folder contains MetaX")

set(MetaX_DIR ${MetaX_ROOT_DIR} /opt/mxn100)

find_path(MetaX_INCLUDE_DIRS
          NAMES mxsdk/mx.h
          PATHS ${MetaX_DIR}
          PATH_SUFFIXES include
          NO_DEFAULT_PATH)

find_library(MetaX_MXKW_LIBRARY
             NAMES mxkw
             PATHS ${MetaX_DIR}
             PATH_SUFFIXES lib
             NO_DEFAULT_PATH)

find_library(MetaX_MXC_LIBRARY
             NAMES mxc-runtime64
             PATHS ${MetaX_DIR}
             PATH_SUFFIXES lib
             NO_DEFAULT_PATH)

set(MetaX_LIBRARIES)

set(__looked_for MetaX_INCLUDE_DIRS MetaX_MXKW_LIBRARY MetaX_MXC_LIBRARY)

add_library(mxkw::mxkw SHARED IMPORTED)
set_target_properties(mxkw::mxkw PROPERTIES
                      IMPORTED_LOCATION ${MetaX_MXKW_LIBRARY})

add_library(mxc-runtime64::mxc-runtime64 SHARED IMPORTED)
set_target_properties(mxc-runtime64::mxc-runtime64 PROPERTIES
                      IMPORTED_LOCATION ${MetaX_MXC_LIBRARY})

find_package(mxsdk REQUIRED PATHS ${MetaX_DIR})
list(APPEND MetaX_LIBRARIES mxsdk::mxsdk)

mark_as_advanced(MetaX_ROOT_DIR ${__looked_for})
unset(MetaX_DIR)

if (mxsdk_VERSION)
  set(MetaX_VERSION "${mxsdk_VERSION}")
else ()
  set(MetaX_VERSION "?")
endif ()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(MetaX
                                  REQUIRED_VARS ${__looked_for}
                                  VERSION_VAR MetaX_VERSION)
