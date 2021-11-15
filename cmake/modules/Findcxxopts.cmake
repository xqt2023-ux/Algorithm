set(cxxopts_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/cxxopts CACHE PATH "Folder contains cxxopts")

set(cxxopts_DIR ${cxxopts_ROOT_DIR} /usr /usr/local)

find_path(cxxopts_INCLUDE_DIRS
          NAMES cxxopts.hpp
          PATHS ${cxxopts_DIR}
          PATH_SUFFIXES include include/x86_64-linux-gnu include/aarch64-linux-gnu
          NO_DEFAULT_PATH)

mark_as_advanced(cxxopts_ROOT_DIR cxxopts_INCLUDE_DIRS)
unset(cxxopts_DIR)

if (cxxopts_INCLUDE_DIRS)
  parse_header(${cxxopts_INCLUDE_DIRS}/cxxopts.hpp
               CXXOPTS__VERSION_MAJOR CXXOPTS__VERSION_MINOR CXXOPTS__VERSION_PATCH)
  if (CXXOPTS__VERSION_MAJOR)
    set(cxxopts_VERSION "${CXXOPTS__VERSION_MAJOR}.${CXXOPTS__VERSION_MINOR}.${CXXOPTS__VERSION_PATCH}")
  else ()
    set(cxxopts_VERSION "?")
  endif ()
endif ()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(cxxopts
                                  REQUIRED_VARS cxxopts_INCLUDE_DIRS
                                  VERSION_VAR cxxopts_VERSION)
