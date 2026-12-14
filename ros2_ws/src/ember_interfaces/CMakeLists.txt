# ember_interfaces CMakeLists: ExcavateEmber.action, CaptureVerify.srv ROS 2 인터페이스 생성.
# 연동: PC A/PC B 2차 굴착(/excavate_ember) 및 검증(/vision/capture_verify) 공통 메시지 패키지.
cmake_minimum_required(VERSION 3.8)
project(ember_interfaces)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(action_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/ExcavateEmber.action"
  "srv/CaptureVerify.srv"
  DEPENDENCIES geometry_msgs action_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
