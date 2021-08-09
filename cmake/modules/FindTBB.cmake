set(TBB_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/tbb CACHE PATH "Folder contains TBB")

set(TBB_DIR ${TBB_ROOT_DIR} ${TBB_ROOT_DIR}/build /usr /usr/local)

find_path(TBB_INCLUDE_DIRS
          NAMES tbb/parallel_for.h
          PATHS ${TBB_DIR}
          PATH_SUFFIXES include include/x86_64-linux-gnu include/aarch64-linux-gnu
          NO_DEFAULT_PATH)

find_library(TBB_LIBRARIES
             NAMES tbb
             PATHS ${TBB_DIR}
             PATH_SUFFIXES lib lib/x86_64-linux-gnu lib/aarch64-linux-gnu
             NO_DEFAULT_PATH)

set(__looked_for TBB_INCLUDE_DIRS TBB_LIBRARIES)

mark_as_advanced(TBB_ROOT_DIR ${__looked_for})
unset(TBB_DIR)

if (TBB_INCLUDE_DIRS)
  set(__version_files "oneapi/tbb/version.h")
  foreach (__version_file ${__version_files})
    if (NOT TBB_VERSION_MAJOR AND EXISTS ${TBB_INCLUDE_DIRS}/${__version_file})
      parse_header(${TBB_INCLUDE_DIRS}/${__version_file}
                   TBB_VERSION_MAJOR TBB_VERSION_MINOR TBB_VERSION_PATCH)
    endif ()
  endforeach ()
  if (TBB_VERSION_MAJOR)
    set(TBB_VERSION "${TBB_VERSION_MAJOR}.${TBB_VERSION_MINOR}.${TBB_VERSION_PATCH}")
  else ()
    set(TBB_VERSION "?")
  endif ()
endif ()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(TBB
                                  REQUIRED_VARS ${__looked_for}
                                  VERSION_VAR TBB_VERSION)
