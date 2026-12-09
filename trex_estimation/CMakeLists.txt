# CMakeLists.txt for trex_estimation, as of step 4 (complete: replace the whole file with this).
# CMake = the build recipe for C++: what to compile, what to link, what to install.
cmake_minimum_required(VERSION 3.8)
project(trex_estimation)

# Compiler warnings: C++ lets many mistakes compile; warnings catch some of them.
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Dependencies (each must also be in package.xml).
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(Eigen3 REQUIRED)          # header-only linear algebra library

# ---- NEW in step 4: the EKF as a library ----
# src/ekf.cpp is compiled once into "trex_ekf"; the tests (now) and the ROS node (step 5)
# both link it, so they run exactly the same filter code.
add_library(trex_ekf src/ekf.cpp)
target_include_directories(trex_ekf PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(trex_ekf PUBLIC Eigen3::Eigen)

# ---- From step 3: the imu_echo node ----
add_executable(imu_echo src/imu_echo_node.cpp)
target_include_directories(imu_echo PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
ament_target_dependencies(imu_echo rclcpp sensor_msgs)

# Install: ros2 run looks in install/trex_estimation/lib/trex_estimation/.
install(TARGETS imu_echo DESTINATION lib/${PROJECT_NAME})
install(TARGETS trex_ekf
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)

# Unit tests: built and run only by `colcon test`.
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  # step 3: the Kalman update on its own (header-only, needs only Eigen)
  ament_add_gtest(test_kalman_update test/test_kalman_update.cpp)
  target_include_directories(test_kalman_update PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_kalman_update Eigen3::Eigen)

  # NEW in step 4: the EKF (links the trex_ekf library, which brings Eigen and the headers)
  ament_add_gtest(test_ekf test/test_ekf.cpp)
  target_link_libraries(test_ekf trex_ekf)
endif()

ament_package()
