cmake_minimum_required(VERSION 3.18)
project(disk_amr_a100 LANGUAGES CXX)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(MFEM CONFIG REQUIRED)
add_executable(disk_amr disk_amr.cpp)
target_compile_features(disk_amr PRIVATE cxx_std_17)
target_link_libraries(disk_amr PRIVATE mfem MPI::MPI_CXX)

