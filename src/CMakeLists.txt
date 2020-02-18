set(algorithm_lib_src)
set(algorithm_examples_src)

add_subdirectory(algorithm)
add_subdirectory(common)
add_subdirectory(examples)

include_directories(".")

add_library(algorithm ${algorithm_public_hdr} ${algorithm_lib_src})
target_link_libraries(algorithm ${Algorithm_LINKER_LIBS})
install(TARGETS algorithm DESTINATION ${Algorithm_INSTALL_LIB_PREFIX})
install(FILES algorithm/algorithm.hpp algorithm/version.hpp
        DESTINATION ${Algorithm_INSTALL_INCLUDE_PREFIX}/algorithm)

if (${BUILD_EXAMPLES})
  foreach (algorithm_example_src ${algorithm_examples_src})
    get_filename_component(algorithm_example_fil_we ${algorithm_example_src} NAME_WE)
    add_executable(${algorithm_example_fil_we} ${algorithm_example_src})
    target_link_libraries(${algorithm_example_fil_we} algorithm)
    install(TARGETS ${algorithm_example_fil_we} DESTINATION ${Algorithm_INSTALL_BIN_PREFIX})
  endforeach ()
endif ()

if (${BUILD_LINT})
  find_program(ClangFormat "clang-format")
  if (ClangFormat)
    set(algorithm_src ${algorithm_lib_src} ${algorithm_examples_src})
    add_custom_target(algorithm_lint ${ClangFormat} -style="Google" -i ${algorithm_src})
  else ()
    message(WARNING "Could not find clang-format executable")
  endif ()
endif ()
