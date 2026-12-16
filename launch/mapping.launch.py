from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml


def read_config(config_dir, filename):
    path = config_dir / filename
    with path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return values


def flatten_parameters(values, prefix=""):
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from flatten_parameters(value, f"{name}.")
        elif isinstance(value, str):
            yield name, ParameterValue(value, value_type=str)
        elif isinstance(value, list) and value and all(type(item) in (int, float) for item in value):
            yield name, [float(item) for item in value] if any(type(item) is float for item in value) else value
        else:
            yield name, value


def launch_nodes(context):
    share = Path(get_package_share_directory("fast_livo"))

    def argument(name):
        return LaunchConfiguration(name).perform(context)

    configs = {}
    for option in ("dataset_cfg", "camera_cfg", "feature_cfg"):
        configs.update(read_config(share / "config", argument(option)))
    params = dict(flatten_parameters(configs))
    params.update({
        "evo.seq_name": ParameterValue(argument("seq_name"), value_type=str),
        "evo.pose_output_en": ParameterValue(LaunchConfiguration("pose_output"), value_type=bool),
        "output_directory": ParameterValue(argument("output_directory"), value_type=str),
        "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
        "model_root": ParameterValue(argument("model_root") or str(share), value_type=str),
    })
    device = argument("device")
    if device:
        for method in ("lightglue", "superglue", "xfeat"):
            params[f"{method}.device"] = ParameterValue(device, value_type=str)

    return [
        Node(package="fast_livo", executable="fastlivo_mapping", name="laserMapping",
             parameters=[params], output="screen", emulate_tty=True),
        Node(package="rviz2", executable="rviz2", name="rviz2",
             arguments=["-d", str(share / "rviz_cfg" / "fast_livo2.rviz")],
             parameters=[{"use_sim_time": params["use_sim_time"]}],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("dataset_cfg", default_value="subtmrs/subtmrs_cave02.yaml"),
        DeclareLaunchArgument("camera_cfg", default_value="subtmrs/camera_subtmrs_cave.yaml"),
        DeclareLaunchArgument("feature_cfg", default_value="features/orb.yaml"),
        DeclareLaunchArgument("seq_name", default_value="cave02_orb"),
        DeclareLaunchArgument("pose_output", default_value="true"),
        DeclareLaunchArgument("output_directory", default_value="Log"),
        DeclareLaunchArgument("model_root", default_value=""),
        DeclareLaunchArgument("device", default_value="", choices=["", "cpu", "cuda"]),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="false"),
        OpaqueFunction(function=launch_nodes),
    ])
