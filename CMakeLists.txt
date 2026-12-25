cmake_minimum_required(VERSION 3.20)
project(NonlinearDynamicsEngine VERSION 0.8.0 LANGUAGES CXX)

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

  add_executable(duffing_chaos examples/duffing_chaos.cpp)
  target_link_libraries(duffing_chaos PRIVATE nds::nds)
  nds_set_project_options(duffing_chaos)

  add_executable(swing_up examples/swing_up.cpp)
  target_link_libraries(swing_up PRIVATE nds::nds)
  nds_set_project_options(swing_up)

  add_executable(mpc_swing_up examples/mpc_swing_up.cpp)
  target_link_libraries(mpc_swing_up PRIVATE nds::nds)
  nds_set_project_options(mpc_swing_up)

  add_executable(mpc_adaptive examples/mpc_adaptive.cpp)
  target_link_libraries(mpc_adaptive PRIVATE nds::nds)
  nds_set_project_options(mpc_adaptive)

  add_executable(typed_in_speed examples/typed_in_speed.cpp)
  target_link_libraries(typed_in_speed PRIVATE nds::nds)
  nds_set_project_options(typed_in_speed)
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
    tests/test_expr.cpp
    tests/test_lyapunov.cpp
    tests/test_poincare.cpp
    tests/test_bifurcation.cpp
    tests/test_controlled_systems.cpp
    tests/test_box_qp.cpp
    tests/test_ilqr.cpp
    tests/test_dare.cpp
    tests/test_mpc.cpp
    tests/test_estimator.cpp
    tests/test_runtime_opt.cpp
    tests/test_runtime_mpc.cpp)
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

# ---- NDS Studio GUI (v0.3): Dear ImGui + ImPlot + GLFW/OpenGL 3 --------------
option(NDS_BUILD_STUDIO "Build the NDS Studio GUI (fetches Dear ImGui, ImPlot, GLFW)" OFF)
if(NDS_BUILD_STUDIO)
  include(FetchContent)
  FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.93.1
    GIT_SHALLOW    TRUE)
  FetchContent_Declare(implot
    GIT_REPOSITORY https://github.com/epezent/implot.git
    GIT_TAG        v1.1
    GIT_SHALLOW    TRUE)
  FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
    GIT_SHALLOW    TRUE)
  set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_WAYLAND  OFF CACHE BOOL "" FORCE)   # X11 only on Linux: fewer build dependencies
  FetchContent_MakeAvailable(imgui implot glfw)
  find_package(OpenGL REQUIRED)

  # Dear ImGui + ImPlot as one static library (neither ships a CMake build)
  add_library(nds_imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/misc/cpp/imgui_stdlib.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_null.cpp
    ${implot_SOURCE_DIR}/implot.cpp
    ${implot_SOURCE_DIR}/implot_items.cpp)
  target_include_directories(nds_imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends ${implot_SOURCE_DIR})
  target_compile_features(nds_imgui PUBLIC cxx_std_20)
  # 32-bit draw indices: dense plots can exceed 64k vertices (ImPlot README recommendation)
  target_compile_definitions(nds_imgui PUBLIC ImDrawIdx=unsigned\ int)

  add_library(nds_studio_ui STATIC apps/studio/studio.cpp)
  target_link_libraries(nds_studio_ui PUBLIC nds::nds nds_imgui)
  target_include_directories(nds_studio_ui PUBLIC apps/studio)
  nds_set_project_options(nds_studio_ui)

  add_executable(nds_studio apps/studio/main.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
  target_link_libraries(nds_studio PRIVATE nds_studio_ui glfw OpenGL::GL)
  if(WIN32)
    set_target_properties(nds_studio PROPERTIES WIN32_EXECUTABLE ON)   # no console window
    if(MSVC)
      target_link_options(nds_studio PRIVATE /ENTRY:mainCRTStartup)
    endif()
  endif()

  add_executable(nds_studio_smoke apps/studio/smoke_test.cpp)
  target_link_libraries(nds_studio_smoke PRIVATE nds_studio_ui)
  if(NDS_BUILD_TESTS)
    add_test(NAME nds_studio_smoke COMMAND nds_studio_smoke)
  endif()
endif()
