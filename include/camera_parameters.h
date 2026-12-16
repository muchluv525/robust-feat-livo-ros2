#pragma once

#include "ros2_parameters.h"

#include <vikit/atan_camera.h>
#include <vikit/equidistant_camera.h>
#include <vikit/omni_camera.h>
#include <vikit/pinhole_camera.h>
#include <vikit/polynomial_camera.h>

namespace fast_livo
{
inline std::unique_ptr<vk::AbstractCamera> load_camera(rclcpp::Node &node)
{
  const auto model = parameter<std::string>(node, "cam_model", "");
  if (model == "Ocam")
    return std::make_unique<vk::OmniCamera>(parameter<std::string>(node, "cam_calib_file", ""));

  const int width = parameter<int>(node, "cam_width", 0);
  const int height = parameter<int>(node, "cam_height", 0);
  auto number = [&node](const char *name, double fallback = 0.0) {
    return parameter<double>(node, name, fallback);
  };
  const double fx = number("cam_fx");
  const double fy = number("cam_fy");
  const double cx = number("cam_cx");
  const double cy = number("cam_cy");
  if (width <= 0 || height <= 0 || fx <= 0 || fy <= 0)
    throw std::invalid_argument("Camera calibration requires positive dimensions and focal lengths");

  if (model == "Pinhole")
    return std::make_unique<vk::PinholeCamera>(
        width, height, number("scale", 1.0), fx, fy, cx, cy,
        number("cam_d0"), number("cam_d1"), number("cam_d2"), number("cam_d3"));
  if (model == "EquidistantCamera")
    return std::make_unique<vk::EquidistantCamera>(
        width, height, number("scale", 1.0), fx, fy, cx, cy,
        number("k1"), number("k2"), number("k3"), number("k4"));
  if (model == "PolynomialCamera")
    return std::make_unique<vk::PolynomialCamera>(
        width, height, fx, fy, cx, cy, number("cam_skew"), number("k2"),
        number("k3"), number("k4"), number("k5"), number("k6"), number("k7"));
  if (model == "ATAN")
    return std::make_unique<vk::ATANCamera>(width, height, fx, fy, cx, cy, number("cam_d0"));
  throw std::invalid_argument("Unsupported cam_model: " + model);
}
}  // namespace fast_livo
