#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <geometry_msgs/msg/quaternion.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Quaternion.h>

namespace fast_livo
{
template <typename T>
T parameter(rclcpp::Node &node, const std::string &name, const T &fallback)
{
  if (!node.has_parameter(name))
  {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.dynamic_typing = true;
    descriptor.read_only = true;
    if constexpr (std::is_same_v<T, std::vector<int>>)
    {
      node.declare_parameter(name, rclcpp::ParameterValue(std::vector<int64_t>(fallback.begin(), fallback.end())),
                             descriptor);
    }
    else if constexpr (std::is_same_v<T, float>)
    {
      node.declare_parameter(name, rclcpp::ParameterValue(static_cast<double>(fallback)), descriptor);
    }
    else
    {
      node.declare_parameter(name, rclcpp::ParameterValue(fallback), descriptor);
    }
  }

  const auto value = node.get_parameter(name);
  if constexpr (std::is_same_v<T, std::vector<int>>)
  {
    const auto &array = value.as_integer_array();
    return {array.begin(), array.end()};
  }
  else if constexpr (std::is_same_v<T, std::vector<double>>)
  {
    if (value.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER_ARRAY)
    {
      const auto &array = value.as_integer_array();
      return {array.begin(), array.end()};
    }
    return value.as_double_array();
  }
  else if constexpr (std::is_floating_point_v<T>)
  {
    return static_cast<T>(value.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER
        ? static_cast<double>(value.as_int()) : value.as_double());
  }
  else
  {
    return value.get_value<T>();
  }
}

template <typename T>
void parameter(rclcpp::Node &node, const std::string &name, T &value, const T &fallback)
{
  value = parameter<T>(node, name, fallback);
}

inline double seconds(const builtin_interfaces::msg::Time &stamp)
{
  return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) / 1e9;
}

inline builtin_interfaces::msg::Time stamp(double seconds)
{
  return rclcpp::Time(static_cast<int64_t>(std::llround(seconds * 1e9)));
}

inline geometry_msgs::msg::Quaternion quaternion(double roll, double pitch, double yaw)
{
  tf2::Quaternion rotation;
  rotation.setRPY(roll, pitch, yaw);
  geometry_msgs::msg::Quaternion result;
  result.x = rotation.x();
  result.y = rotation.y();
  result.z = rotation.z();
  result.w = rotation.w();
  return result;
}
}  // namespace fast_livo
