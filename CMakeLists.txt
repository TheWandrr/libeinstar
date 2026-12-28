cmake_minimum_required(VERSION 3.20)
project(libeinstar VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(EINSTAR_BUILD_TOOLS "Build command-line tools" ON)
option(EINSTAR_BUILD_TESTS "Build unit tests" ON)
option(EINSTAR_WITH_OPENCV "Build einstar::depth (IR-stereo depth, needs OpenCV)" ON)
option(EINSTAR_BUILD_RTABMAP "Build the out-of-tree RTAB-Map camera and tools" OFF)
if(APPLE)
  option(EINSTAR_WITH_METAL "GPU stereo matching on Apple silicon (Metal)" ON)
else()
  set(EINSTAR_WITH_METAL OFF)
endif()
option(EINSTAR_WITH_CUDA "Stereo matching on an NVIDIA GPU (MatchBackend::CudaSgbm, and ::Cuda if libSGM is found)" OFF)

find_path(LIBUSB_INCLUDE_DIR libusb.h PATH_SUFFIXES libusb-1.0 REQUIRED)
find_library(LIBUSB_LIBRARY NAMES usb-1.0 libusb-1.0 REQUIRED)

if(MSVC)
  set(EINSTAR_WARNINGS /W3)
  # /utf-8: the sources are; the others: names and functions as elsewhere
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/permissive->)
  add_compile_definitions(NOMINMAX _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
else()
  set(EINSTAR_WARNINGS -Wall -Wextra -Wpedantic)
endif()

# Pure protocol code: no I/O, unit-testable without hardware.
add_library(einstar_core STATIC
  src/protocol.cpp
  src/stream.cpp
  src/calibration.cpp
  src/exposure.cpp)
target_include_directories(einstar_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_options(einstar_core PRIVATE ${EINSTAR_WARNINGS})
set_target_properties(einstar_core PROPERTIES POSITION_INDEPENDENT_CODE ON EXPORT_NAME core)
add_library(einstar::core ALIAS einstar_core)

add_library(einstar STATIC src/device.cpp)
target_link_libraries(einstar PUBLIC einstar_core PRIVATE ${LIBUSB_LIBRARY})
target_include_directories(einstar SYSTEM PRIVATE ${LIBUSB_INCLUDE_DIR})
target_compile_options(einstar PRIVATE ${EINSTAR_WARNINGS})
set_target_properties(einstar PROPERTIES POSITION_INDEPENDENT_CODE ON EXPORT_NAME einstar)
add_library(einstar::einstar ALIAS einstar)
set(EINSTAR_EXPORTED_TARGETS einstar_core einstar)
set(EINSTAR_HAS_DEPTH OFF)

if(EINSTAR_WITH_OPENCV)
  set(EINSTAR_OPENCV_COMPONENTS core imgproc calib3d)
  find_package(OpenCV QUIET COMPONENTS ${EINSTAR_OPENCV_COMPONENTS})
  if(NOT OpenCV_FOUND)
    # OpenCV 5 split calib3d into calib, stereo and geometry
    set(EINSTAR_OPENCV_COMPONENTS core imgproc calib stereo geometry)
    find_package(OpenCV 5 QUIET COMPONENTS ${EINSTAR_OPENCV_COMPONENTS})
  endif()
  if(OpenCV_FOUND)
    if(EINSTAR_WITH_CUDA)
      # Before the target, which takes its CUDA settings from here.
      # CMAKE_CUDA_ARCHITECTURES picks the GPU generations; nvcc's default
      # also runs on newer GPUs.
      set(CMAKE_CUDA_STANDARD 17)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
      enable_language(CUDA)
    endif()
    add_library(einstar_depth STATIC src/board.cpp src/color.cpp src/depth.cpp src/light.cpp src/lone_spots.cpp src/opening.cpp src/refine.cpp src/sgbm.cpp src/match_tiled.cpp)
    target_link_libraries(einstar_depth PUBLIC einstar_core ${OpenCV_LIBS})
    target_include_directories(einstar_depth SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
    target_compile_options(einstar_depth PRIVATE "$<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:${EINSTAR_WARNINGS}>")
    if(EINSTAR_WITH_METAL)
      # The shaders are compiled at run time from source embedded here, so
      # building needs no Metal toolchain.
      enable_language(OBJCXX)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/sgbm.metal)
      file(READ ${CMAKE_CURRENT_SOURCE_DIR}/src/sgbm.metal EINSTAR_METAL_SOURCE)
      file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/generated/sgbm_metal_source.h
           "// Generated from src/sgbm.metal\nstatic const char kSgbmMetalSource[] = R\"METAL(${EINSTAR_METAL_SOURCE})METAL\";\n")
      target_sources(einstar_depth PRIVATE src/sgbm_metal.mm)
      set_source_files_properties(src/sgbm_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
      target_include_directories(einstar_depth PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
      target_compile_definitions(einstar_depth PRIVATE EINSTAR_WITH_METAL)
      target_link_libraries(einstar_depth PRIVATE "-framework Metal" "-framework Foundation")
      message(STATUS "einstar::depth: Metal GPU matching enabled")
    endif()
    set_target_properties(einstar_depth PROPERTIES POSITION_INDEPENDENT_CODE ON EXPORT_NAME depth)
    add_library(einstar::depth ALIAS einstar_depth)
    list(APPEND EINSTAR_EXPORTED_TARGETS einstar_depth)
    set(EINSTAR_HAS_DEPTH ON)
    if(EINSTAR_WITH_CUDA)
      find_package(CUDAToolkit REQUIRED)
      target_sources(einstar_depth PRIVATE src/sgbm_cuda.cpp src/sgbm_cuda.cu src/refine_cuda.cu)
      # The same arithmetic as the CPU code, for the same result.
      set_source_files_properties(src/refine_cuda.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
      target_compile_definitions(einstar_depth PRIVATE EINSTAR_WITH_CUDA)
      target_link_libraries(einstar_depth PRIVATE CUDA::cudart_static)
      message(STATUS "einstar::depth: CUDA GPU matching enabled")
      # Optional second matcher: libSGM (https://github.com/fixstars/libSGM),
      # installed under LIBSGM_ROOT and built for this GPU's architecture.
      find_path(LIBSGM_INCLUDE_DIR libsgm.h HINTS ${LIBSGM_ROOT} PATH_SUFFIXES include)
      find_library(LIBSGM_LIBRARY sgm HINTS ${LIBSGM_ROOT} PATH_SUFFIXES lib lib64)
      if(LIBSGM_INCLUDE_DIR AND LIBSGM_LIBRARY)
        target_sources(einstar_depth PRIVATE src/match_cuda.cpp)
        target_compile_definitions(einstar_depth PRIVATE EINSTAR_WITH_LIBSGM)
        target_include_directories(einstar_depth SYSTEM PRIVATE ${LIBSGM_INCLUDE_DIR})
        target_link_libraries(einstar_depth PRIVATE ${LIBSGM_LIBRARY})
      else()
        message(STATUS "libSGM not found: MatchBackend::Cuda disabled")
      endif()
    endif()
  else()
    message(STATUS "OpenCV not found: einstar::depth disabled")
  endif()
endif()

if(EINSTAR_BUILD_TOOLS)
  add_executable(einstar-probe tools/einstar-probe.cpp)
  target_link_libraries(einstar-probe PRIVATE einstar)
  add_executable(einstar-calib tools/einstar-calib.cpp)
  target_link_libraries(einstar-calib PRIVATE einstar_core)
  install(TARGETS einstar-probe einstar-calib RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  if(TARGET einstar_depth)
    find_package(OpenCV REQUIRED COMPONENTS imgcodecs)
    add_executable(einstar-depth tools/einstar-depth.cpp)
    target_link_libraries(einstar-depth PRIVATE einstar_depth ${OpenCV_LIBS})
    add_executable(einstar-rgbd tools/einstar-rgbd.cpp)
    target_link_libraries(einstar-rgbd PRIVATE einstar einstar_depth ${OpenCV_LIBS})
    add_executable(einstar-calibrate tools/einstar-calibrate.cpp)
    target_link_libraries(einstar-calibrate PRIVATE einstar einstar_depth ${OpenCV_LIBS})
    # The live view needs OpenCV's windows; without them the lamp guides.
    find_package(OpenCV QUIET COMPONENTS highgui)
    if(TARGET opencv_highgui)
      target_link_libraries(einstar-calibrate PRIVATE opencv_highgui)
      target_compile_definitions(einstar-calibrate PRIVATE EINSTAR_HAS_WINDOWS)
    endif()
    install(TARGETS einstar-rgbd einstar-calibrate einstar-depth RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()
endif()

if(EINSTAR_BUILD_TESTS)
  enable_testing()
  add_executable(einstar-tests tests/test_main.cpp tests/test_protocol.cpp tests/test_stream.cpp
                               tests/test_calibration.cpp tests/test_device.cpp)
  target_link_libraries(einstar-tests PRIVATE einstar)
  add_test(NAME einstar-tests COMMAND einstar-tests)
  if(TARGET einstar_depth)
    find_package(OpenCV REQUIRED COMPONENTS imgcodecs)
    add_executable(einstar-depth-test tests/test_depth.cpp)
    target_include_directories(einstar-depth-test PRIVATE src)
    target_link_libraries(einstar-depth-test PRIVATE einstar_depth ${OpenCV_LIBS})
    add_test(NAME einstar-depth-test COMMAND einstar-depth-test)
    add_executable(einstar-sgbm-test tests/test_sgbm.cpp)
    target_include_directories(einstar-sgbm-test PRIVATE src)
    target_link_libraries(einstar-sgbm-test PRIVATE einstar_depth ${OpenCV_LIBS})
    add_test(NAME einstar-sgbm-test COMMAND einstar-sgbm-test)
    add_executable(einstar-match-tiled-test tests/test_match_tiled.cpp)
    target_include_directories(einstar-match-tiled-test PRIVATE src)
    target_link_libraries(einstar-match-tiled-test PRIVATE einstar_depth ${OpenCV_LIBS})
    add_test(NAME einstar-match-tiled-test COMMAND einstar-match-tiled-test)
    add_executable(einstar-faint-markers-test tests/test_faint_markers.cpp)
    target_link_libraries(einstar-faint-markers-test PRIVATE einstar_depth ${OpenCV_LIBS})
    add_test(NAME einstar-faint-markers-test COMMAND einstar-faint-markers-test)
    add_executable(einstar-edges-test tests/test_edges.cpp)
    target_link_libraries(einstar-edges-test PRIVATE einstar_depth ${OpenCV_LIBS})
    add_test(NAME einstar-edges-test COMMAND einstar-edges-test)
    add_executable(einstar-opening-test tests/test_opening.cpp)
    target_include_directories(einstar-opening-test PRIVATE src)
    target_link_libraries(einstar-opening-test PRIVATE einstar_depth ${OpenCV_LIBS})
    add_test(NAME einstar-opening-test COMMAND einstar-opening-test)
    add_executable(einstar-color-test tests/test_color.cpp)
    target_link_libraries(einstar-color-test PRIVATE einstar_depth)
    add_test(NAME einstar-color-test COMMAND einstar-color-test)
    add_executable(einstar-light-test tests/test_light.cpp)
    target_link_libraries(einstar-light-test PRIVATE einstar_depth)
    add_test(NAME einstar-light-test COMMAND einstar-light-test)
    add_executable(einstar-board-test tests/test_board.cpp)
    target_link_libraries(einstar-board-test PRIVATE einstar_depth ${OpenCV_LIBS})
    add_test(NAME einstar-board-test COMMAND einstar-board-test)
  endif()
endif()

if(EINSTAR_BUILD_RTABMAP)
  add_subdirectory(integrations/rtabmap)
endif()

# Installable CMake package: find_package(einstar) -> einstar::einstar,
# einstar::core and (when built) einstar::depth.
install(TARGETS ${EINSTAR_EXPORTED_TARGETS} EXPORT einstarTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/einstar DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT einstarTargets NAMESPACE einstar:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/einstar)
configure_package_config_file(cmake/einstarConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/einstarConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/einstar)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/einstarConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/einstarConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/einstarConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/einstar)
