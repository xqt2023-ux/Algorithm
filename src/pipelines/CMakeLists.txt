file(GLOB pipelines_dir "*")

foreach (pipeline_dir ${pipelines_dir})
  if (IS_DIRECTORY ${pipeline_dir} AND EXISTS ${pipeline_dir}/CMakeLists.txt)
    add_subdirectory(${pipeline_dir})
  endif ()
endforeach ()

set(algorithm_lib_src ${algorithm_lib_src} PARENT_SCOPE)
