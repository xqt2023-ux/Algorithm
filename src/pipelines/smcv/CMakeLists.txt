if (${USE_SMCV})
  file(GLOB_RECURSE tmp "*.cpp" "*.hpp")
  set(algorithm_lib_src ${algorithm_lib_src} ${tmp})

  if (${USE_CUDA})
    file(GLOB_RECURSE tmp "*.cu")
    set(algorithm_lib_src ${algorithm_lib_src} ${tmp})
  endif ()

  set(algorithm_lib_src ${algorithm_lib_src} PARENT_SCOPE)
endif ()
