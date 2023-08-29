set(pybind11_ROOT_DIR ${PROJECT_SOURCE_DIR}/third_party/pybind11/build CACHE PATH "Folder contains pybind11")

set(pybind11_DIR ${pybind11_ROOT_DIR} ${Python_ROOT_DIR} /usr /usr/local)

find_package(pybind11 QUIET PATHS ${pybind11_DIR})

mark_as_advanced(pybind11_ROOT_DIR)
unset(pybind11_DIR)
