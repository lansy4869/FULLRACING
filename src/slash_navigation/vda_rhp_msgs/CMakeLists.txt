cmake_minimum_required(VERSION 3.5)

project(vda_rhp_msgs)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/CorridorSample.msg"
  "msg/TemporalCorridor.msg"
  "msg/PlannerDebug.msg"
  "msg/PlannerProfiling.msg"
  "msg/ExperimentStatus.msg"
  DEPENDENCIES builtin_interfaces geometry_msgs std_msgs
)

ament_package()
