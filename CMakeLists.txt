cmake_minimum_required(VERSION 3.16)
project(fast_livo VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(livox_ros_driver2 REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters io)
find_package(OpenMP REQUIRED)
find_package(Boost REQUIRED COMPONENTS thread)

set(VIKIT_SOURCE_DIR "" CACHE PATH "Root of the xuankuzcr/rpg_vikit checkout")
set(SOPHUS_SOURCE_DIR "" CACHE PATH "Root of the Sophus a621ff checkout")
set(ONNXRUNTIME_ROOT "" CACHE PATH "Root of an unpacked ONNX Runtime C/C++ distribution")
find_path(ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES include include/onnxruntime onnxruntime)
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES lib lib64)
if(NOT ONNXRUNTIME_INCLUDE OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR "Install the ONNX Runtime C/C++ distribution or set ONNXRUNTIME_ROOT.")
endif()
if(NOT EXISTS "${VIKIT_SOURCE_DIR}/vikit_common/src/pinhole_camera.cpp")
  message(FATAL_ERROR "Set VIKIT_SOURCE_DIR to the pinned rpg_vikit checkout from the README.")
endif()
if(NOT EXISTS "${SOPHUS_SOURCE_DIR}/sophus/se3.cpp")
  message(FATAL_ERROR "Set SOPHUS_SOURCE_DIR to the pinned Sophus checkout from the README.")
endif()

set(vikit "${VIKIT_SOURCE_DIR}/vikit_common")
add_library(fast_livo_camera STATIC
  "${SOPHUS_SOURCE_DIR}/sophus/se3.cpp"
  "${SOPHUS_SOURCE_DIR}/sophus/so3.cpp"
  "${vikit}/src/atan_camera.cpp"
  "${vikit}/src/equidistant_camera.cpp"
  "${vikit}/src/math_utils.cpp"
  "${vikit}/src/omni_camera.cpp"
  "${vikit}/src/performance_monitor.cpp"
  "${vikit}/src/pinhole_camera.cpp"
  "${vikit}/src/polynomial_camera.cpp"
  "${vikit}/src/robust_cost.cpp"
  "${vikit}/src/vision.cpp"
)
target_include_directories(fast_livo_camera PUBLIC "${vikit}/include" "${SOPHUS_SOURCE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fast_livo_camera PUBLIC Eigen3::Eigen ${OpenCV_LIBS})

add_executable(fastlivo_mapping
  src/main.cpp src/LIVMapper.cpp src/IMU_Processing.cpp src/feature_factory.cpp
  src/frame.cpp src/lightglue_detector.cpp src/onnx/OrtSessionHandler.cpp
  src/onnx/SuperPoint.cpp src/onnx/transform.cpp src/orb_detector.cpp src/preprocess.cpp
  src/superglue_detector.cpp src/vio.cpp src/visual_point.cpp src/voxel_map.cpp src/xfeat_detector.cpp
)
target_include_directories(fastlivo_mapping PRIVATE
  include include/onnx include/onnx/ort_utility src/onnx
  "${ONNXRUNTIME_INCLUDE}" ${PCL_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fastlivo_mapping
  fast_livo_camera Eigen3::Eigen OpenMP::OpenMP_CXX Boost::thread
  ${PCL_LIBRARIES} ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")
# Optional CUDA host buffers. The inference worker reuses page-locked host input.
find_path(XFEAT_CUDA_INCLUDE cuda_runtime_api.h HINTS /usr/local/cuda/include)
find_library(XFEAT_CUDART cudart HINTS /usr/local/cuda/lib64)
if(XFEAT_CUDA_INCLUDE AND XFEAT_CUDART)
  target_compile_definitions(fastlivo_mapping PRIVATE XFEAT_PINNED_HOST)
  target_include_directories(fastlivo_mapping PRIVATE "${XFEAT_CUDA_INCLUDE}")
  target_link_libraries(fastlivo_mapping "${XFEAT_CUDART}")
endif()
ament_target_dependencies(fastlivo_mapping
  ament_index_cpp cv_bridge geometry_msgs livox_ros_driver2 nav_msgs pcl_conversions
  rclcpp sensor_msgs std_msgs tf2 tf2_ros visualization_msgs)

include(ProcessorCount)
ProcessorCount(processors)
if(processors GREATER 1)
  if(processors GREATER 4)
    set(processors 4)
  endif()
  target_compile_definitions(fastlivo_mapping PRIVATE MP_EN MP_PROC_NUM=${processors})
else()
  target_compile_definitions(fastlivo_mapping PRIVATE MP_PROC_NUM=1)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm|ARM)")
  target_compile_definitions(fastlivo_mapping PRIVATE ARM_ARCH)
else()
  target_compile_definitions(fastlivo_mapping PRIVATE X86_ARCH)
endif()

get_filename_component(onnxruntime_library_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
set_property(TARGET fastlivo_mapping PROPERTY INSTALL_RPATH "${onnxruntime_library_dir}")
install(TARGETS fastlivo_mapping DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch rviz_cfg DESTINATION share/${PROJECT_NAME})
install(DIRECTORY weights DESTINATION share/${PROJECT_NAME} OPTIONAL FILES_MATCHING PATTERN "*.onnx")
ament_package()
