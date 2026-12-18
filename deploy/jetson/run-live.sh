#!/usr/bin/env bash
set -eo pipefail

root="$(cd -- "$(dirname -- "$0")" && pwd)"
device="${1:-cpu}"
frontend="${2:-superpoint_superglue}"
if [[ "$device" == cuda && "$frontend" == xfeat ]]; then
    export XFEAT_PIPELINE=early
fi
case "$device" in
    cpu) install="$root/ws/install-gpu" ;;
    cuda)
        install="$root/ws/install-gpu"
        export LD_LIBRARY_PATH="$root/deps/cudnn-offline/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
        ;;
    *) echo 'Select cpu or cuda.' >&2; exit 2 ;;
esac
case "$frontend" in
    direct|orb|superpoint_lightglue|superpoint_superglue|xfeat) ;;
    *) echo 'Unknown frontend.' >&2; exit 2 ;;
esac
source /opt/ros/humble/setup.bash
source "$HOME/livox_ros_ws/install/local_setup.bash"
source "$install/local_setup.bash"

stamp="$(date +%Y%m%d_%H%M%S)"
log="$root/runs/${stamp}_${frontend}_$device"
mkdir -p "$log"
printf 'RUN_DIR=%s\n' "$log"
python3 - "$root" "$log" "$frontend" "$device" <<'PY'
from pathlib import Path
import sys
import yaml

root, run = map(Path, sys.argv[1:3])
frontend, device = sys.argv[3:]
params = {}
for file in (root / "config/dataset.yaml", root / "config/camera.yaml",
             root / f"ws/src/robust-feat-livo/config/features/{frontend}.yaml"):
    params.update(yaml.safe_load(file.read_text()))
for key in ("lightglue", "superglue", "xfeat"):
    params[key]["device"] = device
params["evo"].update(seq_name="live_robustfeat", pose_output_en=True)
params.update(output_directory=str(run), model_root=str(root), use_sim_time=False)
(run / "parameters.yaml").write_text(
    yaml.safe_dump({"robustfeat_live": {"ros__parameters": params}}, sort_keys=False))
PY

remap=()
for topic in /cloud_registered /cloud_visual_sub_map_before /cloud_effected /Laser_map \
    /aft_mapped_to_init /path /planner_normal /voxels /dyn_obj /dyn_obj_removed /dyn_obj_dbg_hist \
    /mavros/vision_pose/pose /rgb_img /LIVO2/imu_propagate /planes /tf /tf_static; do
    remap+=(-r "$topic:=/robustfeat_live$topic")
done
exec stdbuf -oL -eL "$install/fast_livo/lib/fast_livo/fastlivo_mapping" \
    --ros-args --params-file "$log/parameters.yaml" \
    -r __node:=robustfeat_live -r visualization_marker:=/robustfeat_live/visualization_marker \
    "${remap[@]}" --log-level warn >"$log/mapper.log" 2>&1
