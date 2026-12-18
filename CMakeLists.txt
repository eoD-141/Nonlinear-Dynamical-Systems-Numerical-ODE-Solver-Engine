cmake_minimum_required(VERSION 3.20)
project(NonlinearDynamicsEngine VERSION 0.2.0 LANGUAGES CXX)

option(NDS_BUILD_TESTS    "Build unit tests (fetches Catch2 v3)" ON)
option(NDS_BUILD_EXAMPLES "Build example/benchmark executables"  ON)
option(NDS_USE_OPENMP     "Enable OpenMP parallel loops"         ON)
option(NDS_NATIVE         "GCC/Clang: compile with -march=native" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerWarnings)

# ---- header-only library -------------------------------------------------
add_library(nds INTERFACE)
add_library(nds::nds ALIAS nds)
target_include_directories(nds INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(nds INTERFACE cxx_std_20)

if(NDS_USE_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(nds INTERFACE OpenMP::OpenMP_CXX)
    target_compile_definitions(nds INTERFACE NDS_HAS_OPENMP=1)
    message(STATUS "NDS: OpenMP ${OpenMP_CXX_VERSION} enabled")
  else()
    message(STATUS "NDS: OpenMP not found, building serial")
  endif()
endif()

# ---- examples ------------------------------------------------------------
if(NDS_BUILD_EXAMPLES)
  add_executable(lorenz_and_vanderpol examples/lorenz_and_vanderpol.cpp)
  target_link_libraries(lorenz_and_vanderpol PRIVATE nds::nds)
  nds_set_project_options(lorenz_and_vanderpol)

  add_executable(energy_drift examples/energy_drift.cpp)
  target_link_libraries(energy_drift PRIVATE nds::nds)
  nds_set_project_options(energy_drift)

  add_executable(stability_demo examples/stability_demo.cpp)
  target_link_libraries(stability_demo PRIVATE nds::nds)
  nds_set_project_options(stability_demo)
endif()

# ---- tests ---------------------------------------------------------------
if(NDS_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.7.1
    GIT_SHALLOW    TRUE)
  FetchContent_MakeAvailable(Catch2)
  list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
  include(CTest)
  include(Catch)

  add_executable(nds_tests
    tests/test_autodiff.cpp
    tests/test_convergence.cpp
    tests/test_stiff.cpp
    tests/test_symplectic.cpp
    tests/test_eigen.cpp
    tests/test_stability.cpp
    tests/test_expr.cpp)
  target_link_libraries(nds_tests PRIVATE nds::nds Catch2::Catch2WithMain)
  nds_set_project_options(nds_tests)
  catch_discover_tests(nds_tests)
endif()

# ---- command-line runner for typed-in models (v0.3) ------------------------
option(NDS_BUILD_APPS "Build the nds_run command-line tool" ON)
if(NDS_BUILD_APPS)
  add_executable(nds_run apps/nds_run/main.cpp)
  target_link_libraries(nds_run PRIVATE nds::nds)
  nds_set_project_options(nds_run)
endif()
