cmake_minimum_required(VERSION 3.4)

project(franka_therapist)

list(INSERT CMAKE_MODULE_PATH 0 ${CMAKE_CURRENT_LIST_DIR}/../cmake)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(Franka REQUIRED)
find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Poco REQUIRED COMPONENTS Foundation)
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZMQ REQUIRED libzmq)

include_directories(${ZMQ_INCLUDE_DIRS})
link_directories(${ZMQ_LIBRARY_DIRS})
add_definitions(${ZMQ_CFLAGS_OTHER})

set(pybind11_DIR "/home/"Usrname"/miniconda3/envs/tele/lib/python3.9/site-packages/pybind11/share/cmake/pybind11") # Change the usrname
find_package(pybind11 CONFIG REQUIRED)
add_subdirectory(examples)

# Create pybind11 module target
pybind11_add_module(franka_therapist franka_therapist.cpp)

# Link the required libs explicitly to the target (after target creation!)
target_link_libraries(franka_therapist PRIVATE
    examples_common_lib
    Franka::Franka
    zmq
    Eigen3::Eigen
    ${ZMQ_LIBRARIES}
)

# Optional: If you want verbose compile flags uncomment below
# add_compile_options(-Wall -Wextra)

