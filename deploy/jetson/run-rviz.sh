#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
root="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "$DISPLAY" ]]; then
  export DISPLAY=:0
  export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
exec rviz2 -d "$root/config/robustfeat-live.rviz" --ros-args -r /tf:=/robustfeat_live/tf -r /tf_static:=/robustfeat_live/tf_static
