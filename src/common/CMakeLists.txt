file(GLOB_RECURSE tmp "*.cpp" "*.hpp")
set(algorithm_lib_src ${algorithm_lib_src} ${tmp})

set(algorithm_lib_src ${algorithm_lib_src} PARENT_SCOPE)
