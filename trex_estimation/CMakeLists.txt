# CMakeLists.txt for trex_estimation (complete: replace the generated one with this).
# CMake = the build recipe for C++: what to compile, what to link, what to install.
cmake_minimum_required(VERSION 3.8)
project(trex_estimation)

# Turn on compiler warnings: C++ lets many mistakes compile, warnings catch some of them.
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Dependencies (each must also be in package.xml).
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(Eigen3 REQUIRED)          # header-only linear algebra library

# The node: compile src/imu_echo_node.cpp into an executable called imu_echo.
add_executable(imu_echo src/imu_echo_node.cpp)
target_include_directories(imu_echo PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
ament_target_dependencies(imu_echo rclcpp sensor_msgs)

# Install: ros2 run looks in install/trex_estimation/lib/trex_estimation/.
install(TARGETS imu_echo DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

# Unit tests: built and run only by `colcon test`.
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_kalman_update test/test_kalman_update.cpp)
  target_include_directories(test_kalman_update PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_kalman_update Eigen3::Eigen)
endif()

ament_package()
