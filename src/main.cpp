#include "LIVMapper.h"

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  const auto node = std::make_shared<rclcpp::Node>("laserMapping");
  int result = 0;
  try
  {
    LIVMapper mapper(node);
    mapper.initializeSubscribersAndPublishers();
    mapper.run();
  }
  catch (const std::exception &error)
  {
    RCLCPP_FATAL(node->get_logger(), "%s", error.what());
    result = 1;
  }
  rclcpp::shutdown();
  return result;
}
