<h1 align="center">RobustFeat-LIVO: Benchmarking Visual Feature Representations for LiDAR-Inertial-Visual Odometry Under Challenging Conditions</h1>

<div align="center">
    <a href="https://ieeexplore.ieee.org/abstract/document/11408136"><img src="https://img.shields.io/badge/-IEEE%20Access-00629B?style=flat-square&logo=ieee&logoColor=white" alt="IEEE Access"></a>
    <a href="https://arxiv.org/abs/2603.18589"><img src="https://img.shields.io/badge/-arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
    <a href="https://doi.org/10.1109/ACCESS.2026.3667112"><img src="https://img.shields.io/badge/DOI-10.1109%2FACCESS.2026.3667112-blue?style=flat-square" alt="DOI"></a>
</div>

<div align="center">
    <img src="assets/demo.gif" width =80% >
    <p><i>NarrowWide Tracked-01 (×2), same configuration for all methods: in a narrow corridor, FAST-LIVO2 and FAST-LIVO2 (LIO-only) diverge while the XFeat variant follows the ground truth.</i></p>
</div>


## 1. Introduction

This repository is the code of the paper *Benchmarking Visual Feature Representations for LiDAR-Inertial-Visual Odometry Under Challenging Conditions*.
It is built on [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2) and replaces its visual front-end with interchangeable feature representations, so that they can be compared inside the same LiDAR-inertial-visual odometry pipeline.

| Method | `feature_type` | Config |
|---|---|---|
| Direct (FAST-LIVO2) | `DIRECT` | `config/features/direct.yaml` |
| ORB | `ORB` | `config/features/orb.yaml` |
| SuperPoint + LightGlue | `LIGHTGLUE` | `config/features/superpoint_lightglue.yaml` |
| SuperPoint + SuperGlue | `SUPERGLUE` | `config/features/superpoint_superglue.yaml` |
| XFeat | `XFEAT` | `config/features/xfeat.yaml` |

- `DIRECT` runs the original FAST-LIVO2 photometric update.
- The feature methods select the map points that enter the same photometric update by descriptor matching with PnP + RANSAC verification.
The LiDAR update and the voxel map settings are the same for every method.


## ROS 2 environment

This port targets ROS 2 Humble on Ubuntu 22.04. The package and executable are
`fast_livo` and `fastlivo_mapping`. Livox bags use
`livox_ros_driver2/msg/CustomMsg`. The existing PointCloud2 LiDAR modes use
`sensor_msgs/msg/PointCloud2`.

Install the [ROS 2 Humble desktop distribution](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
and the ROS 2 version of [Livox ROS Driver 2](https://github.com/Livox-SDK/livox_ros_driver2).
Build and source the Livox package before building RobustFeat-LIVO. Additional
system dependencies for the mapper are available through apt.

```bash
sudo apt install python3-colcon-common-extensions python3-yaml libeigen3-dev \
  libopencv-dev libpcl-dev libboost-thread-dev ros-humble-cv-bridge \
  ros-humble-pcl-conversions ros-humble-tf2-ros ros-humble-rosbag2
```

## Build

The camera models and geometry use the same pinned Vikit and Sophus sources as
the upstream mapper. Keep those checkouts outside the ROS 2 workspace's `src`
directory because their original manifests target ROS 1.

```bash
mkdir -p ~/robustfeat_ws/src ~/robustfeat_deps
git clone https://github.com/muchluv525/robust-feat-livo-ros2.git \
  ~/robustfeat_ws/src/robust-feat-livo-ros2
git clone https://github.com/xuankuzcr/rpg_vikit.git ~/robustfeat_deps/rpg_vikit
git -C ~/robustfeat_deps/rpg_vikit checkout 6c886c8e5d83997806e00294826d528cea3581dd
git clone https://github.com/strasdat/Sophus.git ~/robustfeat_deps/Sophus
git -C ~/robustfeat_deps/Sophus checkout a621ff2e
```

Download and unpack the [ONNX Runtime C/C++ release](https://github.com/microsoft/onnxruntime/releases/tag/v1.20.1)
for your architecture. The examples use the CPU release. For CUDA, install the
GPU release and its matching CUDA and cuDNN runtime libraries, then select
`device:=cuda` when launching.

```bash
source /opt/ros/humble/setup.bash
source ~/livox_ws/install/setup.bash
cd ~/robustfeat_ws
colcon build --packages-select fast_livo --cmake-args \
  -DCMAKE_BUILD_TYPE=Release \
  -DVIKIT_SOURCE_DIR="$HOME/robustfeat_deps/rpg_vikit" \
  -DSOPHUS_SOURCE_DIR="$HOME/robustfeat_deps/Sophus" \
  -DONNXRUNTIME_ROOT="$HOME/robustfeat_deps/onnxruntime-linux-x64-1.20.1"
source install/setup.bash
```

## Model weights

The ONNX models are distributed separately. Download `weights.zip` from
[the upstream release location](https://postechackr-my.sharepoint.com/:u:/r/personal/eunseon103_postech_ac_kr/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Feunseon103%5Fpostech%5Fac%5Fkr%2FDocuments%2Fweights%2Ezip&parent=%2Fpersonal%2Feunseon103%5Fpostech%5Fac%5Fkr%2FDocuments&share=cQrwHDSATKXcRYkp1nMXVlYlEgUD3u6luzt2O%2DDAGqnCdWw1TA).
Extract the files into `weights/` under the directory passed as `model_root`.
If `weights/` is present in the source checkout when building, the files are
also installed under the package share directory, which is the default model root.
Direct and ORB run without model files.

| File | Used by |
|---|---|
| `xfeat.onnx`, `xfeat_matcher.onnx` | XFeat |
| `superpoint.onnx`, `lightglue.onnx` | SuperPoint + LightGlue |
| `superpoint.onnx`, `superglue.onnx` | SuperPoint + SuperGlue |

## Run

### Jetson live profile

The Jetson deployment uses the low-latency CUDA XFeat profile. Start the
camera and Livox drivers, then run the mapper from the deployment directory.

```bash
cd ~/robustfeat-ros2
./run-live.sh cuda xfeat
```

The deployment reads `config/dataset.yaml` for sensor topics and extrinsics,
`config/camera.yaml` for intrinsics, and `config/features/xfeat.yaml` in the
source package for XFeat settings. It uses `xfeat.top_k: 0` and a
`common.camera_queue_limit` of 8. The live odometry topic is
`/robustfeat_live/aft_mapped_to_init`. The site profile enables gravity
alignment and initial forward-left-up heading alignment.

The mapper queues the decoded camera image directly and uses the same sensor
synchronization and state estimation. Image and registered-cloud message
conversion and path publication are skipped when those outputs have no
subscribers. Subscribe with RViz when you need those outputs. Frequent
synchronization warnings are throttled and detailed VIO traces use debug
logging.

In one 1× Jetson replay of 7,005 recorded sensor messages, the median
sensor-to-publish latency went from 455.7 to 174.7 ms and P95 went from 891.4
to 207.4 ms. The low-latency run produced 9.32 Hz odometry. Separate 1× replays
of the candidate measured roughly 779–891 ms P95. A paced comparison that
processed the same 76 pose timestamps produced identical logged poses.

### Standard ROS 2 launch

Pass the dataset, camera, and frontend YAMLs to the launch file. Paths may be
absolute or relative to the installed `config/` directory. The launch file
also accepts `output_directory`, `seq_name`, `pose_output` and `rviz`. For
live sensors, leave `use_sim_time` at its default of `false`.

```bash
ros2 launch fast_livo mapping.launch.py \
  dataset_cfg:=/absolute/path/to/dataset.yaml \
  camera_cfg:=/absolute/path/to/camera.yaml \
  feature_cfg:=features/superpoint_superglue.yaml \
  model_root:=/absolute/path/to/model-root device:=cpu \
  seq_name:=run_superglue output_directory:=./Log use_sim_time:=true rviz:=true
```

In a second terminal, source the workspace and play the ROS 2 bag with the
simulation clock.

```bash
source ~/robustfeat_ws/install/setup.bash
ros2 bag play /absolute/path/to/rosbag2_recording --clock 40
```

Set `common.img_topic`, `common.lid_topic` and `common.imu_topic` in the dataset
YAML to match the bag or driver. An image topic ending in `/compressed` is
decoded as `sensor_msgs/msg/CompressedImage`. For other topic names,
`common.image_transport` can explicitly select `raw` or `compressed`.
For CUDA XFeat, use `feature_cfg:=features/xfeat.yaml device:=cuda`.
The mapper publishes `/path`, `/aft_mapped_to_init`, `/cloud_registered`,
`/rgb_img` and the `camera_init` to `aft_mapped` TF transform. With pose output
enabled, the mapper also writes a TUM trajectory and a visual timing CSV under
`output_directory`. For PCD export, configure the `pcd_save` section of the
dataset YAML and let the node shut down with Ctrl+C.

| Dataset | Sequence | `dataset_cfg` | `camera_cfg` |
|---|---|---|---|
| [SubT-MRS](https://superodometry.com/datasets) | Cave01 | `subtmrs/subtmrs_cave01.yaml` | `subtmrs/camera_subtmrs_cave.yaml` |
| [SubT-MRS](https://superodometry.com/datasets) | Cave02 | `subtmrs/subtmrs_cave02.yaml` | `subtmrs/camera_subtmrs_cave.yaml` |
| [NarrowWide](https://github.com/cocel-postech/NarrowWide) | Tracked-01 | `narrowwide/narrowwide_tracked.yaml` | `narrowwide/camera_narrowwide_tracked.yaml` |
| [NarrowWide](https://github.com/cocel-postech/NarrowWide) | Handheld-B-01 | `narrowwide/narrowwide_handheld_b.yaml` | `narrowwide/camera_narrowwide_handheld_b.yaml` |

For a dataset supplied as a ROS 1 `.bag`, convert it to ROS 2 first and use the
Livox ROS Driver 2 type for Livox custom messages. The legacy
`scripts/prepare_narrowwide_handheld_b.py` script can prepare the original
NarrowWide ROS 1 inputs before conversion. Its camera stream is decoded and
resized to match the supplied calibration.

### Evaluation

The estimated poses use TUM format. For example, after launching with
`seq_name:=cave02_orb`, compare the trajectory with the ground truth using
[evo](https://github.com/MichaelGrupp/evo).

```bash
evo_ape tum cave02_gt.tum Log/cave02/cave02_orb.txt -a
```


## Citation

If you use this code, please cite our paper:

```bibtex
@article{choi2026benchmarking,
  title   = {Benchmarking Visual Feature Representations for LiDAR-Inertial-Visual Odometry Under Challenging Conditions},
  author  = {Choi, Eunseon and Hong, Junwoo and Lee, Daehan and Park, Sanghyun and Jo, Hyunyoung and Kim, Sunyoung and Kang, Changho and Kim, Seongsam and Jung, Yonghan and Park, Jungwook and Koo, Seul and Han, Soohee},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {30186--30199},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3667112}
}
```

This work is built on FAST-LIVO2:

```bibtex
@article{zheng2024fast,
  title   = {FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry},
  author  = {Zheng, Chunran and Xu, Wei and Zou, Zuhao and Hua, Tong and Yuan, Chongjian and He, Dongjiao and Zhou, Bingyang and Liu, Zheng and Lin, Jiarong and Zhu, Fangcheng and Ren, Yunfan and Wang, Rong and Meng, Fanle and Zhang, Fu},
  journal = {IEEE Transactions on Robotics},
  year    = {2024}
}
```

## License

RobustFeat-LIVO is released under the [GNU General Public License v2.0](LICENSE). It is built on [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2), which is GPL-2.0 licensed. The ONNX inference code is adapted from [LightGlue-OnnxRunner](https://github.com/letterso/LightGlue-OnnxRunner), and the model weights of [XFeat](https://github.com/verlab/accelerated_features), [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork), [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork) and [LightGlue](https://github.com/cvg/LightGlue) are distributed separately and keep their own licenses; the SuperPoint and SuperGlue weights are for non-commercial research use only.

Copyright (c) 2026 Eunseon Choi, POSTECH.
