cmake_minimum_required(VERSION 3.16)
project(uq_checkpoint_a100 LANGUAGES CXX)

find_package(MFEM REQUIRED CONFIG)
find_package(CUDAToolkit REQUIRED)

add_executable(uq_checkpoint_a100 uq_checkpoint_a100.cpp)
target_link_libraries(uq_checkpoint_a100 PRIVATE mfem CUDA::cudart)
set_target_properties(uq_checkpoint_a100 PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF)
