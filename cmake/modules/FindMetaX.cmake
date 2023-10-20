set(MetaX_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/metax CACHE PATH "Folder contains MetaX")

set(MetaX_DIR ${MetaX_ROOT_DIR} ${MetaX_ROOT_DIR} /opt/mxn100 /usr/local /usr)

find_path(MetaX_INCLUDE_DIRS
          NAMES mxsdk/mx.h
          PATHS ${MetaX_DIR}
          PATH_SUFFIXES include
          NO_DEFAULT_PATH)

find_library(MetaX_LIBRARIES
             NAMES mxsdk
             PATHS ${MetaX_DIR}
             PATH_SUFFIXES lib
             NO_DEFAULT_PATH)

set(__looked_for MetaX_INCLUDE_DIRS MetaX_LIBRARIES)

mark_as_advanced(MetaX_ROOT_DIR ${__looked_for})
unset(MetaX_DIR)

# set(MetaX_VERSION "${PACKAGE_VERSION}" CACHE STRING "")

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(MetaX
                                  REQUIRED_VARS ${__looked_for})
