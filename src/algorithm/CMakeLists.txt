file(GLOB config_src_in "version.hpp.in")
string(REPLACE "hpp.in" "hpp" config_src ${config_src_in})
configure_file(${config_src_in} ${config_src} @ONLY)

file(GLOB_RECURSE tmp "*.cpp" "*.hpp")
set(algorithm_lib_src ${algorithm_lib_src} ${tmp})

set(algorithm_lib_src ${algorithm_lib_src} PARENT_SCOPE)
