#file(GLOB_RECURSE tmp "extract/*.cpp" "extract/*.hpp" "extract.cpp" "extract.hpp")

file(GLOB_RECURSE tmp "*.cpp" "*.hpp")
set(algorithm_lib_src ${algorithm_lib_src} ${tmp})

set(algorithm_lib_src ${algorithm_lib_src} PARENT_SCOPE)
