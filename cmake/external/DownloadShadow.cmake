cmake_minimum_required(VERSION 2.8.12)

project(shadow-download NONE)

set(shadow_name "libshadow-0.5.0-linux-@CMAKE_SYSTEM_PROCESSOR@")
string(REPLACE "aarch64" "arm64" shadow_name ${shadow_name})

if ("@USE_CUDA@" STREQUAL "ON")
  find_package(CUDA QUIET)
  set(shadow_name "${shadow_name}-cuda-${CUDA_VERSION}-cudnn-8")
elseif ("@USE_CANN@" STREQUAL "ON")
  set(shadow_name "${shadow_name}-cann")
elseif ("@USE_MetaX@" STREQUAL "ON")
  set(shadow_name "${shadow_name}-metax")
endif ()

set(shadow_name "${shadow_name}.tar.gz")

function (download_runner runner_bin_path)
  set(runner_bin_name "runner_linux_${CMAKE_HOST_SYSTEM_PROCESSOR}")
  string(REPLACE "aarch64" "arm64" runner_bin_name ${runner_bin_name})
  set(bin_path "${CMAKE_BINARY_DIR}/${runner_bin_name}")
  file(DOWNLOAD "https://git.supremind.info/api/v4/projects/4053/packages/generic/runner/0.1.0/${runner_bin_name}"
                ${bin_path} USERPWD "deploy:x5Dm2hmrznemxrs5MVTL")
  set(${runner_bin_path} ${bin_path} PARENT_SCOPE)
endfunction ()

download_runner(runner_bin_path)

execute_process(COMMAND "chmod" "+x" "${runner_bin_path}")
execute_process(COMMAND "${runner_bin_path}" "shadow" "load" "--name=${shadow_name}" "--dir=@PROJECT_SOURCE_DIR@/third_party/shadow")
