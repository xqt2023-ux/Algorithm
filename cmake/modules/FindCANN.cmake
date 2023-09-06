set(CANN_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/cann CACHE PATH "Folder contains CANN")

set(CANN_DIR ${CANN_ROOT_DIR} /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/nnrt/latest)

find_path(CANN_ACLLIB_INCLUDE_DIRS
          NAMES acl/acl.h
          PATHS ${CANN_DIR}
          PATH_SUFFIXES include
          NO_DEFAULT_PATH)

set(CANN_INCLUDE_DIRS ${CANN_ACLLIB_INCLUDE_DIRS})
set(CANN_LIBRARIES)

set(__looked_for CANN_ACLLIB_INCLUDE_DIRS)

foreach (__cann_library "ascendcl" "acl_dvpp" "acl_dvpp_mpi")
  string(TOUPPER "${__cann_library}" __cann_library_upper)
  find_library(CANN_${__cann_library_upper}_LIBRARY
               NAMES ${__cann_library}
               PATHS ${CANN_DIR}
               PATH_SUFFIXES devlib x86_64-linux/devlib aarch64-linux/devlib lib64
               NO_DEFAULT_PATH)
  list(APPEND CANN_LIBRARIES ${CANN_${__cann_library_upper}_LIBRARY})
  list(APPEND __looked_for CANN_${__cann_library_upper}_LIBRARY)
endforeach ()

foreach (__cann_dir ${CANN_DIR})
  if (${CANN_ACLLIB_INCLUDE_DIRS} MATCHES ${__cann_dir})
    set(CANN_ROOT_DIR ${__cann_dir})
  endif ()
endforeach ()

mark_as_advanced(CANN_ROOT_DIR ${__looked_for})
unset(CANN_DIR)

if (CANN_ACLLIB_INCLUDE_DIRS)
  set(__version_files "version.cfg" "ascend_toolkit_install.info" "ascend_nnrt_install.info")
  foreach (__version_file ${__version_files})
    if (NOT CANN_VERSION AND EXISTS ${CANN_ROOT_DIR}/${__version_file})
      file(STRINGS ${CANN_ROOT_DIR}/${__version_file} INFO_CONTENTS REGEX "^(runtime_running_)?version=.+")
      if (INFO_CONTENTS MATCHES ".+=.+:(.+)\\]")
        set(CANN_VERSION "${CMAKE_MATCH_1}")
      elseif (INFO_CONTENTS MATCHES ".+=(.+)")
        set(CANN_VERSION "${CMAKE_MATCH_1}")
      endif ()
    endif ()
  endforeach ()
  if (NOT CANN_VERSION)
    set(CANN_VERSION "?")
  endif ()
endif ()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(CANN
                                  REQUIRED_VARS ${__looked_for}
                                  VERSION_VAR CANN_VERSION)
