file(GLOB_RECURSE tmp *.cpp *.hpp)
set(analyzer_core_src ${analyzer_core_src} ${tmp})

set(analyzer_core_src ${analyzer_core_src} PARENT_SCOPE)
