set(pybind11_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/pybind11 CACHE PATH "Folder contains pybind11")

set(pybind11_DIR ${pybind11_ROOT_DIR}/build /usr /usr/local)

set(PYBIND11_CPP_STANDARD -std=c++11)

find_package(pybind11 QUIET PATHS ${pybind11_DIR})
