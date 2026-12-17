# CMakeLists.txt for trex_estimation, as of step 8 (complete: replace the whole file with this).
cmake_minimum_required(VERSION 3.8)
project(trex_estimation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)        # NEW in step 5: Odometry in and out
find_package(Eigen3 REQUIRED)
find_package(geometry_msgs REQUIRED)

# The EKF maths as a library (step 4): used by the tests and by ekf_node.
add_library(trex_ekf src/ekf.cpp src/ukf.cpp)
target_include_directories(trex_ekf PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(trex_ekf PUBLIC Eigen3::Eigen)

# imu_echo node (step 3).
add_executable(imu_echo src/imu_echo_node.cpp)
target_include_directories(imu_echo PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
ament_target_dependencies(imu_echo rclcpp sensor_msgs)

# NEW in step 5: the EKF node = ROS plumbing (ekf_node.cpp) + the trex_ekf library.
add_executable(ekf_node src/ekf_node.cpp)
target_link_libraries(ekf_node trex_ekf)
ament_target_dependencies(ekf_node rclcpp sensor_msgs nav_msgs geometry_msgs)

install(TARGETS imu_echo ekf_node DESTINATION lib/${PROJECT_NAME})
install(TARGETS trex_ekf
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_kalman_update test/test_kalman_update.cpp)
  target_include_directories(test_kalman_update PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  target_link_libraries(test_kalman_update Eigen3::Eigen)

  ament_add_gtest(test_ekf test/test_ekf.cpp)
  target_link_libraries(test_ekf trex_ekf)

  ament_add_gtest(test_ukf test/test_ukf.cpp)
  target_link_libraries(test_ukf trex_ekf)
endif()

ament_package()
