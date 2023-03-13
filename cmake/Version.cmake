find_package(Git)
if (Git_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} log -n 1 --format=%H
                  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                  RESULT_VARIABLE RESULT
                  OUTPUT_VARIABLE PROJECT_VERSION_HASH
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
endif ()

if (NOT Git_FOUND OR RESULT)
  set(PROJECT_VERSION_HASH "None")
endif ()

configure_file("${PROJECT_SOURCE_DIR}/src/algorithm/version.hpp.in"
               "${CMAKE_BINARY_DIR}/generated/version.hpp"
               @ONLY)
