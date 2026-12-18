/* 
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "LIVMapper.h"
#include "camera_parameters.h"
#include "XFeatPipeline.h"

LIVMapper::LIVMapper(rclcpp::Node::SharedPtr node)
    : node_(std::move(node)), extT(0, 0, 0),
      extR(M3D::Identity())
{
  extrinT.assign(3, 0.0);
  extrinR.assign(9, 0.0);
  cameraextrinT.assign(3, 0.0);
  cameraextrinR.assign(9, 0.0);

  p_pre.reset(new Preprocess());
  p_imu.reset(new ImuProcess());

  readParameters(*node_);
  VoxelMapConfig voxel_config;
  loadVoxelConfig(*node_, voxel_config);

  visual_sub_map.reset(new PointCloudXYZI());
  feats_undistort.reset(new PointCloudXYZI());
  feats_down_body.reset(new PointCloudXYZI());
  feats_down_world.reset(new PointCloudXYZI());
  pcl_w_wait_pub.reset(new PointCloudXYZI());
  pcl_wait_pub.reset(new PointCloudXYZI());
  pcl_wait_save.reset(new PointCloudXYZRGB());
  pcl_wait_save_intensity.reset(new PointCloudXYZI());
  voxelmap_manager.reset(new VoxelMapManager(voxel_config, voxel_map));
  vio_manager.reset(new VIOManager());
  p_imu->output_directory = output_directory;
  vio_manager->output_directory = output_directory;
  initializeFiles();
  initializeComponents();
  path.header.stamp = node_->now();
  path.header.frame_id = "camera_init";
}

LIVMapper::~LIVMapper() {}

void LIVMapper::readParameters(rclcpp::Node &nh)
{
  fast_livo::parameter<string>(nh, "common.lid_topic", lid_topic, "/livox/lidar");
  fast_livo::parameter<string>(nh, "common.imu_topic", imu_topic, "/livox/imu");
  fast_livo::parameter<bool>(nh, "common.ros_driver_bug_fix", ros_driver_fix_en, false);
  fast_livo::parameter<int>(nh, "common.img_en", img_en, 1);
  fast_livo::parameter<int>(nh, "common.lidar_en", lidar_en, 1);
  fast_livo::parameter<string>(nh, "common.img_topic", img_topic, "/left_camera/image");
  image_transport = fast_livo::parameter<string>(nh, "common.image_transport", "auto");
  output_directory = fast_livo::parameter<string>(nh, "output_directory", "Log");
  camera_queue_limit = fast_livo::parameter<int>(nh, "common.camera_queue_limit", 0);
  memory_stats_period = fast_livo::parameter<double>(nh, "debug.memory_stats_period", 0.0);
  if (camera_queue_limit < 0 || camera_queue_limit == 1)
    throw std::invalid_argument("common.camera_queue_limit must be 0 or at least 2");
  if (image_transport != "auto" && image_transport != "raw" && image_transport != "compressed")
    throw std::invalid_argument("common.image_transport must be auto, raw, or compressed");

  fast_livo::parameter<double>(nh, "lio.voxel_size", voxel_size, 0.5);

  fast_livo::parameter<bool>(nh, "vio.normal_en", normal_en, true);
  fast_livo::parameter<bool>(nh, "vio.inverse_composition_en", inverse_composition_en, false);
  fast_livo::parameter<int>(nh, "vio.max_iterations", max_iterations, 5);
  fast_livo::parameter<double>(nh, "vio.reproj_threshold", reproj_threshold, 0.5);
  fast_livo::parameter<double>(nh, "vio.img_point_cov", IMG_POINT_COV, 100);
  fast_livo::parameter<bool>(nh, "vio.raycast_en", raycast_en, false);
  fast_livo::parameter<bool>(nh, "vio.exposure_estimate_en", exposure_estimate_en, true);
  fast_livo::parameter<double>(nh, "vio.inv_expo_cov", inv_expo_cov, 0.2);
  fast_livo::parameter<int>(nh, "vio.grid_size", grid_size, 5);
  fast_livo::parameter<int>(nh, "vio.grid_n_height", grid_n_height, 17);
  fast_livo::parameter<int>(nh, "vio.patch_pyrimid_level", patch_pyrimid_level, 3);
  fast_livo::parameter<int>(nh, "vio.patch_size", patch_size, 8);
  fast_livo::parameter<double>(nh, "vio.outlier_threshold", outlier_threshold, 1000);
  fast_livo::parameter<int>(nh, "vio.map_descriptor_size", map_descriptor_size, 3000);
  // fast_livo::parameter<string>(nh, "vio.logfile_name", vio_logfilename, std::string("vio_log.csv"));

  fast_livo::parameter<double>(nh, "time_offset.exposure_time_init", exposure_time_init, 0.0);
  fast_livo::parameter<double>(nh, "time_offset.img_time_offset", img_time_offset, 0.0);
  fast_livo::parameter<double>(nh, "time_offset.imu_time_offset", imu_time_offset, 0.0);
  fast_livo::parameter<double>(nh, "time_offset.lidar_time_offset", lidar_time_offset, 0.0);
  fast_livo::parameter<bool>(nh, "uav.imu_rate_odom", imu_prop_enable, false);
  fast_livo::parameter<bool>(nh, "uav.gravity_align_en", gravity_align_en, false);
  fast_livo::parameter<bool>(nh, "uav.align_initial_heading", align_initial_heading, false);

  fast_livo::parameter<string>(nh, "evo.seq_name", seq_name, "01");
  fast_livo::parameter<bool>(nh, "evo.pose_output_en", pose_output_en, false);
  fast_livo::parameter<double>(nh, "imu.gyr_cov", gyr_cov, 1.0);
  fast_livo::parameter<double>(nh, "imu.acc_cov", acc_cov, 1.0);
  fast_livo::parameter<int>(nh, "imu.imu_int_frame", imu_int_frame, 3);
  fast_livo::parameter<bool>(nh, "imu.imu_en", imu_en, false);
  if (align_initial_heading && (!imu_en || !gravity_align_en))
    throw std::invalid_argument("uav.align_initial_heading requires IMU and gravity alignment");
  fast_livo::parameter<bool>(nh, "imu.gravity_est_en", gravity_est_en, true);
  fast_livo::parameter<bool>(nh, "imu.ba_bg_est_en", ba_bg_est_en, true);

  fast_livo::parameter<double>(nh, "preprocess.blind", p_pre->blind, 0.01);
  fast_livo::parameter<double>(nh, "preprocess.filter_size_surf", filter_size_surf_min, 0.5);
  fast_livo::parameter<bool>(nh, "preprocess.hilti_en", hilti_en, false);
  fast_livo::parameter<int>(nh, "preprocess.lidar_type", p_pre->lidar_type, AVIA);
  fast_livo::parameter<int>(nh, "preprocess.scan_line", p_pre->N_SCANS, 6);
  fast_livo::parameter<int>(nh, "preprocess.point_filter_num", p_pre->point_filter_num, 3);
  fast_livo::parameter<bool>(nh, "preprocess.feature_extract_enabled", p_pre->feature_enabled, false);
  fast_livo::parameter<double>(nh, "preprocess.velo_time_scale", p_pre->velo_time_scale, 1e-3);

  fast_livo::parameter<int>(nh, "pcd_save.interval", pcd_save_interval, -1);
  fast_livo::parameter<bool>(nh, "pcd_save.pcd_save_en", pcd_save_en, false);
  fast_livo::parameter<bool>(nh, "pcd_save.colmap_output_en", colmap_output_en, false);
  fast_livo::parameter<double>(nh, "pcd_save.filter_size_pcd", filter_size_pcd, 0.5);
  fast_livo::parameter<vector<double>>(nh, "extrin_calib.extrinsic_T", extrinT, vector<double>());
  fast_livo::parameter<vector<double>>(nh, "extrin_calib.extrinsic_R", extrinR, vector<double>());
  fast_livo::parameter<vector<double>>(nh, "extrin_calib.Pcl", cameraextrinT, vector<double>());
  fast_livo::parameter<vector<double>>(nh, "extrin_calib.Rcl", cameraextrinR, vector<double>());
  fast_livo::parameter<double>(nh, "debug.plot_time", plot_time, -10);
  fast_livo::parameter<int>(nh, "debug.frame_cnt", frame_cnt, 6);

  fast_livo::parameter<double>(nh, "publish.blind_rgb_points", blind_rgb_points, 0.01);
  fast_livo::parameter<int>(nh, "publish.pub_scan_num", pub_scan_num, 1);
  fast_livo::parameter<bool>(nh, "publish.pub_effect_point_en", pub_effect_point_en, false);
  fast_livo::parameter<bool>(nh, "publish.dense_map_en", dense_map_en, false);

  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;34m|                         Set voxel_size: %f                         |\033[0m\n", voxel_size);

  p_pre->blind_sqr = p_pre->blind * p_pre->blind;
}

void LIVMapper::initializeComponents() 
{
  downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
  if (extrinT.size() != 3 || extrinR.size() != 9 ||
      cameraextrinT.size() != 3 || cameraextrinR.size() != 9)
    throw std::invalid_argument("extrin_calib requires translations of length 3 and rotations of length 9");
  extT << VEC_FROM_ARRAY(extrinT);
  extR << MAT_FROM_ARRAY(extrinR);

  voxelmap_manager->extT_ << VEC_FROM_ARRAY(extrinT);
  voxelmap_manager->extR_ << MAT_FROM_ARRAY(extrinR);

  vio_manager->cam = fast_livo::load_camera(*node_).release();

  vio_manager->grid_size = grid_size;
  vio_manager->patch_size = patch_size;
  vio_manager->outlier_threshold = outlier_threshold;
  vio_manager->setImuToLidarExtrinsic(extT, extR);
  vio_manager->setLidarToCameraExtrinsic(cameraextrinR, cameraextrinT);
  vio_manager->state = &_state;
  vio_manager->state_propagat = &state_propagat;
  vio_manager->max_iterations = max_iterations;
  vio_manager->reproj_threshold = reproj_threshold;
  vio_manager->img_point_cov = IMG_POINT_COV;
  vio_manager->voxel_size = voxel_size;
  vio_manager->normal_en = normal_en;
  vio_manager->inverse_composition_en = inverse_composition_en;
  vio_manager->raycast_en = raycast_en;
  vio_manager->grid_n_width = grid_n_width;
  vio_manager->grid_n_height = grid_n_height;
  vio_manager->patch_pyrimid_level = patch_pyrimid_level;
  vio_manager->exposure_estimate_en = exposure_estimate_en;
  vio_manager->colmap_output_en = colmap_output_en;
  vio_manager->vio_logfilepath = vio_logfilepath;
  vio_manager->map_descriptor_size = map_descriptor_size;
  vio_manager->initializeVIO(*node_);

  p_imu->set_extrinsic(extT, extR);
  p_imu->set_gyr_cov_scale(V3D(gyr_cov, gyr_cov, gyr_cov));
  p_imu->set_acc_cov_scale(V3D(acc_cov, acc_cov, acc_cov));
  p_imu->set_inv_expo_cov(inv_expo_cov);
  p_imu->set_gyr_bias_cov(V3D(0.0001, 0.0001, 0.0001));
  p_imu->set_acc_bias_cov(V3D(0.0001, 0.0001, 0.0001));
  p_imu->set_imu_init_frame_num(imu_int_frame);

  if (!imu_en) p_imu->disable_imu();
  if (!gravity_est_en) p_imu->disable_gravity_est();
  if (!ba_bg_est_en) p_imu->disable_bias_est();
  if (!exposure_estimate_en) p_imu->disable_exposure_est();

  slam_mode_ = (img_en && lidar_en) ? LIVO : imu_en ? ONLY_LIO : ONLY_LO;

}

void LIVMapper::initializeFiles() 
{
  const std::filesystem::path directory(output_directory);
  std::filesystem::create_directories(directory);
  if (pcd_save_en) std::filesystem::create_directories(directory / "PCD");
  if (colmap_output_en)
  {
    std::filesystem::create_directories(directory / "Colmap" / "images");
    std::filesystem::create_directories(directory / "Colmap" / "sparse" / "0");
    fout_points.open(directory / "Colmap" / "sparse" / "0" / "points3D.txt");
  }
  if (pcd_save_en && pcd_save_interval > 0)
    fout_pcd_pos.open(directory / "PCD" / "scans_pos.json");
  fout_pre.open(directory / "mat_pre.txt");
  fout_out.open(directory / "mat_out.txt");

  const auto separator = seq_name.rfind('_');
  logpath = separator == std::string::npos ? "" : seq_name.substr(0, separator);
  std::filesystem::create_directories(directory / logpath);
  vio_logfilepath = (directory / logpath / (seq_name + "_log.csv")).string();
}

void LIVMapper::initializeSubscribersAndPublishers()
{
  auto &nh = *node_;
  using std::placeholders::_1;
  if (p_pre->lidar_type == AVIA)
    sub_livox = nh.create_subscription<livox_ros_driver2::msg::CustomMsg>(
       lid_topic, rclcpp::SensorDataQoS().keep_last(1), std::bind(&LIVMapper::livox_pcl_cbk, this, _1));
  else
    sub_pcl = nh.create_subscription<sensor_msgs::msg::PointCloud2>(
        lid_topic, rclcpp::SensorDataQoS().keep_last(1), std::bind(&LIVMapper::standard_pcl_cbk, this, _1));
  if (imu_en)
    sub_imu = nh.create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, rclcpp::SensorDataQoS().keep_last(2000), std::bind(&LIVMapper::imu_cbk, this, _1));
  if (img_en)
  {
    const bool compressed = image_transport == "compressed" ||
        (image_transport == "auto" && img_topic.size() >= 11 && img_topic.substr(img_topic.size() - 11) == "/compressed");
    if (compressed)
      sub_compressed_img = nh.create_subscription<sensor_msgs::msg::CompressedImage>(
          img_topic, rclcpp::SensorDataQoS().keep_last(1),
          [this](const sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) {
            try
            {
              cv::Mat image = cv::imdecode(msg->data, cv::IMREAD_COLOR);
              if (image.empty()) throw std::runtime_error("invalid compressed image");
              enqueueImage(msg->header.stamp, std::move(image));
            }
            catch (const std::exception &error)
            {
              RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000,
                                  "Camera frame dropped: %s", error.what());
            }
          });
    else
      sub_img = nh.create_subscription<sensor_msgs::msg::Image>(
          img_topic, rclcpp::SensorDataQoS().keep_last(1), std::bind(&LIVMapper::img_cbk, this, _1));
  }

  pubLaserCloudFullRes = nh.create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered", 10);
  pubNormal = nh.create_publisher<visualization_msgs::msg::MarkerArray>("visualization_marker", 10);
  pubSubVisualMap = nh.create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_visual_sub_map_before", 10);
  pubLaserCloudEffect = nh.create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_effected", 10);
  pubLaserCloudMap = nh.create_publisher<sensor_msgs::msg::PointCloud2>("/Laser_map", 10);
  pubOdomAftMapped = nh.create_publisher<nav_msgs::msg::Odometry>("/aft_mapped_to_init", 10);
  pubPath = nh.create_publisher<nav_msgs::msg::Path>("/path", 10);
  plane_pub = nh.create_publisher<visualization_msgs::msg::Marker>("/planner_normal", 1);
  voxel_pub = nh.create_publisher<visualization_msgs::msg::MarkerArray>("/voxels", 1);
  pubLaserCloudDyn = nh.create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj", 10);
  pubLaserCloudDynRmed = nh.create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj_removed", 10);
  pubLaserCloudDynDbg = nh.create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj_dbg_hist", 10);
  mavros_pose_publisher = nh.create_publisher<geometry_msgs::msg::PoseStamped>("/mavros/vision_pose/pose", 10);
  pubImage = nh.create_publisher<sensor_msgs::msg::Image>("/rgb_img", 1);
  pubImuPropOdom = nh.create_publisher<nav_msgs::msg::Odometry>("/LIVO2/imu_propagate", 20);
  if (imu_prop_enable)
    imu_prop_timer = nh.create_wall_timer(std::chrono::milliseconds(4), std::bind(&LIVMapper::imu_prop_callback, this));
  voxelmap_manager->voxel_map_pub_ = nh.create_publisher<visualization_msgs::msg::MarkerArray>("/planes", 10);
  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(node_);
}

void LIVMapper::handleFirstFrame() 
{
  if (!is_first_frame)
  {
    _first_lidar_time = LidarMeasures.last_lio_update_time;
    p_imu->first_lidar_time = _first_lidar_time; // Only for IMU data log
    is_first_frame = true;
    cout << "FIRST LIDAR FRAME!" << endl;
  }
}

void LIVMapper::gravityAlignment() 
{
  if (!p_imu->imu_need_init && !gravity_align_finished) 
  {
    std::cout << "Gravity Alignment Starts" << std::endl;
    const V3D down(0, 0, -1);
    const M3D G_R_I0 = align_initial_heading
        ? GravityAlignedFluRotation(_state.rot_end, _state.gravity)
        : Quaterniond::FromTwoVectors(_state.gravity, down).toRotationMatrix();

    _state.pos_end = G_R_I0 * _state.pos_end;
    _state.rot_end = G_R_I0 * _state.rot_end;
    _state.vel_end = G_R_I0 * _state.vel_end;
    _state.gravity = G_R_I0 * _state.gravity;

    // Position, velocity and gravity errors are expressed in the world frame.
    auto covariance_transform = Eigen::Matrix<double, DIM_STATE, DIM_STATE>::Identity().eval();
    covariance_transform.block<3, 3>(3, 3) = G_R_I0;
    covariance_transform.block<3, 3>(7, 7) = G_R_I0;
    covariance_transform.block<3, 3>(16, 16) = G_R_I0;
    _state.cov = covariance_transform * _state.cov * covariance_transform.transpose();

    gravity_align_finished = true;
    std::cout << (align_initial_heading ? "Gravity and initial FLU heading aligned"
                                        : "Gravity Alignment Finished") << std::endl;
  }
}

void LIVMapper::processImu() 
{
  // double t0 = omp_get_wtime();

  p_imu->Process2(LidarMeasures, _state, feats_undistort);

  if (gravity_align_en) gravityAlignment();

  state_propagat = _state;
  voxelmap_manager->state_ = _state;
  voxelmap_manager->feats_undistort_ = feats_undistort;

  // double t_prop = omp_get_wtime();

  // std::cout << "[ Mapping ] feats_undistort: " << feats_undistort->size() << std::endl;
  // std::cout << "[ Mapping ] predict cov: " << _state.cov.diagonal().transpose() << std::endl;
  // std::cout << "[ Mapping ] predict sta: " << state_propagat.pos_end.transpose() << state_propagat.vel_end.transpose() << std::endl;
}

void LIVMapper::stateEstimationAndMapping()
{
  switch (LidarMeasures.lio_vio_flg) 
  {
    case VIO:
      handleVIO();
      break;
    case LIO:
    case LO:
      handleLIO();
      break;
  }
}

void LIVMapper::handleVIO() 
{
  euler_cur = RotMtoEuler(_state.rot_end);
  fout_pre << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " " << euler_cur.transpose() * 57.3 << " "
            << _state.pos_end.transpose() << " " << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
            << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose() << std::endl;
    
  if (pcl_w_wait_pub->empty() || (pcl_w_wait_pub == nullptr)) 
  {
    std::cout << "[ VIO ] No point!!!" << std::endl;
    return;
  }
    
  std::cout << "[ VIO ] Raw feature num: " << pcl_w_wait_pub->points.size() << std::endl;

  if (fabs((LidarMeasures.last_lio_update_time - _first_lidar_time) - plot_time) < (frame_cnt / 2 * 0.1)) 
  {
    vio_manager->plot_flag = true;
  } 
  else 
  {
    vio_manager->plot_flag = false;
  }

  const double wait_start = omp_get_wtime();
  if (pipeline_) pipeline_->consume(*vio_manager, LidarMeasures.measures.back().img);
  const double before_vio = omp_get_wtime();
  vio_manager->processFrame(LidarMeasures.measures.back().img, _pv_list, voxelmap_manager->voxel_map_,
                            LidarMeasures.last_lio_update_time - _first_lidar_time, bool(pipeline_));
  printf("PIPE_VIO %.6f %.3f %.3f\n",LidarMeasures.last_lio_update_time,
         (before_vio-wait_start)*1000.,(omp_get_wtime()-before_vio)*1000.);

  const double now = omp_get_wtime();
  if (memory_stats_period > 0 && now - last_memory_stats_time >= memory_stats_period)
  {
    const auto reference = vio_manager->referenceMemory();
    std::lock_guard<std::mutex> buffer_lock(mtx_buffer);
    std::size_t queued_image_bytes = 0;
    for (const auto &image : img_buffer) queued_image_bytes += image.total() * image.elemSize();
    std::cout << "MEMORY_STATS frame=" << vio_manager->frame_count
              << " visual_voxels=" << vio_manager->feat_map.size()
              << " visual_points=" << reference.points
              << " observations=" << reference.observations
              << " reference_images=" << reference.images
              << " reference_image_bytes=" << reference.image_bytes
              << " image_queue=" << img_buffer.size()
              << " image_queue_bytes=" << queued_image_bytes
              << " camera_dropped=" << dropped_camera_frames
              << " imu_queue=" << imu_buffer.size()
              << " lidar_queue=" << lid_raw_data_buffer.size()
              << " lidar_voxels=" << voxelmap_manager->voxel_map_.size()
              << " path_poses=" << path.poses.size() << std::endl;
    last_memory_stats_time = now;
  }

  if (imu_prop_enable) 
  {
    ekf_finish_once = true;
    latest_ekf_state = _state;
    latest_ekf_time = LidarMeasures.last_lio_update_time;
    state_update_flg = true;
  }

  // int size_sub_map = vio_manager->visual_sub_map_cur.size();
  // visual_sub_map->reserve(size_sub_map);
  // for (int i = 0; i < size_sub_map; i++) 
  // {
  //   PointType temp_map;
  //   temp_map.x = vio_manager->visual_sub_map_cur[i]->pos_[0];
  //   temp_map.y = vio_manager->visual_sub_map_cur[i]->pos_[1];
  //   temp_map.z = vio_manager->visual_sub_map_cur[i]->pos_[2];
  //   temp_map.intensity = 0.;
  //   visual_sub_map->push_back(temp_map);
  // }

  publish_frame_world(pubLaserCloudFullRes, vio_manager);
  publish_img_rgb(pubImage, vio_manager);

  euler_cur = RotMtoEuler(_state.rot_end);
  fout_out << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " " << euler_cur.transpose() * 57.3 << " "
            << _state.pos_end.transpose() << " " << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
            << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose() << " " << feats_undistort->points.size() << std::endl;
}

void LIVMapper::handleLIO() 
{ 
  std::remove("est.txt");
  euler_cur = RotMtoEuler(_state.rot_end);
  fout_pre << setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " " << euler_cur.transpose() * 57.3 << " "
           << _state.pos_end.transpose() << " " << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
           << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose() << endl;
           
  if (feats_undistort->empty() || (feats_undistort == nullptr)) 
  {
    std::cout << "[ LIO ]: No point!!!" << std::endl;
    return;
  }

  double t0 = omp_get_wtime();

  downSizeFilterSurf.setInputCloud(feats_undistort);
  downSizeFilterSurf.filter(*feats_down_body);
  
  double t_down = omp_get_wtime();

  feats_down_size = feats_down_body->points.size();
  voxelmap_manager->feats_down_body_ = feats_down_body;
  transformLidar(_state.rot_end, _state.pos_end, feats_down_body, feats_down_world);
  voxelmap_manager->feats_down_world_ = feats_down_world;
  voxelmap_manager->feats_down_size_ = feats_down_size;
  
  if (!lidar_map_inited) 
  {
    lidar_map_inited = true;
    voxelmap_manager->BuildVoxelMap();
  }

  double t1 = omp_get_wtime();

  voxelmap_manager->StateEstimation(state_propagat);
  _state = voxelmap_manager->state_;
  _pv_list = voxelmap_manager->pv_list_;

  double t2 = omp_get_wtime();

  if (imu_prop_enable) 
  {
    ekf_finish_once = true;
    latest_ekf_state = _state;
    latest_ekf_time = LidarMeasures.last_lio_update_time;
    state_update_flg = true;
  }

  if (pose_output_en) 
  {
    static bool pos_opend = false;
    static int ocount = 0;
    std::ofstream outFile, evoFile;
    std::string evo_path = output_directory + "/" + logpath + "/" + seq_name + ".txt";
    // printf("Trying to open evo log: %s\n", evo_path.c_str());
    // printf("################## evo");

    if (!pos_opend) 
    {
      evoFile.open(evo_path, std::ios::out);
      pos_opend = true;
      if (!evoFile.is_open()) RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "!!open fail\n");
    } 
    else 
    {
      evoFile.open(evo_path, std::ios::app);
      if (!evoFile.is_open()) RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "open fail\n");
    }
    Eigen::Matrix4d outT;
    Eigen::Quaterniond q(_state.rot_end);
    evoFile << std::fixed;
    evoFile << LidarMeasures.last_lio_update_time << " " << _state.pos_end[0] << " " << _state.pos_end[1] << " " << _state.pos_end[2] << " "
            << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
  }
  
  publish_odometry(pubOdomAftMapped);

  double t3 = omp_get_wtime();

  PointCloudXYZI::Ptr world_lidar(new PointCloudXYZI());
  transformLidar(_state.rot_end, _state.pos_end, feats_down_body, world_lidar);
  for (size_t i = 0; i < world_lidar->points.size(); i++) 
  {
    voxelmap_manager->pv_list_[i].point_w << world_lidar->points[i].x, world_lidar->points[i].y, world_lidar->points[i].z;
    M3D point_crossmat = voxelmap_manager->cross_mat_list_[i];
    M3D var = voxelmap_manager->body_cov_list_[i];
    var = (_state.rot_end * extR) * var * (_state.rot_end * extR).transpose() +
          (-point_crossmat) * _state.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose() + _state.cov.block<3, 3>(3, 3);
    voxelmap_manager->pv_list_[i].var = var;
  }
  voxelmap_manager->UpdateVoxelMap(voxelmap_manager->pv_list_);
  std::cout << "[ LIO ] Update Voxel Map" << std::endl;
  _pv_list = voxelmap_manager->pv_list_;
  
  double t4 = omp_get_wtime();

  if(voxelmap_manager->config_setting_.map_sliding_en)
  {
    voxelmap_manager->mapSliding();
  }
  
  PointCloudXYZI::Ptr laserCloudFullRes(dense_map_en ? feats_undistort : feats_down_body);
  int size = laserCloudFullRes->points.size();
  PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(size, 1));

  for (int i = 0; i < size; i++) 
  {
    RGBpointBodyToWorld(&laserCloudFullRes->points[i], &laserCloudWorld->points[i]);
  }
  *pcl_w_wait_pub = *laserCloudWorld;

  if (!img_en) publish_frame_world(pubLaserCloudFullRes, vio_manager);
  if (pub_effect_point_en) publish_effect_world(pubLaserCloudEffect, voxelmap_manager->ptpl_list_);
  if (voxelmap_manager->config_setting_.is_pub_plane_map_) voxelmap_manager->pubVoxelMap();
  publish_path(pubPath);
  publish_mavros(mavros_pose_publisher);

  frame_num++;
  aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t4 - t0) / frame_num;

  // aver_time_icp = aver_time_icp * (frame_num - 1) / frame_num + (t2 - t1) / frame_num;
  // aver_time_map_inre = aver_time_map_inre * (frame_num - 1) / frame_num + (t4 - t3) / frame_num;
  // aver_time_solve = aver_time_solve * (frame_num - 1) / frame_num + (solve_time) / frame_num;
  // aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1) / frame_num + solve_const_H_time / frame_num;
  // printf("[ mapping time ]: per scan: propagation %0.6f downsample: %0.6f match: %0.6f solve: %0.6f  ICP: %0.6f  map incre: %0.6f total: %0.6f \n"
  //         "[ mapping time ]: average: icp: %0.6f construct H: %0.6f, total: %0.6f \n",
  //         t_prop - t0, t1 - t_prop, match_time, solve_time, t3 - t1, t5 - t3, t5 - t0, aver_time_icp, aver_time_const_H_time, aver_time_consu);

  // printf("\033[1;36m[ LIO mapping time ]: current scan: icp: %0.6f secs, map incre: %0.6f secs, total: %0.6f secs.\033[0m\n"
  //         "\033[1;36m[ LIO mapping time ]: average: icp: %0.6f secs, map incre: %0.6f secs, total: %0.6f secs.\033[0m\n",
  //         t2 - t1, t4 - t3, t4 - t0, aver_time_icp, aver_time_map_inre, aver_time_consu);
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;34m|                         LIO Mapping Time                    |\033[0m\n");
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;34m| %-29s | %-27s |\033[0m\n", "Algorithm Stage", "Time (secs)");
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "DownSample", t_down - t0);
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "ICP", t2 - t1);
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "updateVoxelMap", t4 - t3);
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "Current Total Time", t4 - t0);
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "Average Total Time", aver_time_consu);
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");

  euler_cur = RotMtoEuler(_state.rot_end);
  fout_out << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " " << euler_cur.transpose() * 57.3 << " "
            << _state.pos_end.transpose() << " " << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
            << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose() << " " << feats_undistort->points.size() << std::endl;
}

void LIVMapper::savePCD() 
{
  if (pcd_save_en && (pcl_wait_save->points.size() > 0 || pcl_wait_save_intensity->points.size() > 0) && pcd_save_interval < 0) 
  {
    std::string raw_points_dir = output_directory + "/PCD/all_raw_points.pcd";
    std::string downsampled_points_dir = output_directory + "/PCD/all_downsampled_points.pcd";
    pcl::PCDWriter pcd_writer;

    if (img_en)
    {
      pcl::PointCloud<pcl::PointXYZRGB>::Ptr downsampled_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
      pcl::VoxelGrid<pcl::PointXYZRGB> voxel_filter;
      voxel_filter.setInputCloud(pcl_wait_save);
      voxel_filter.setLeafSize(filter_size_pcd, filter_size_pcd, filter_size_pcd);
      voxel_filter.filter(*downsampled_cloud);
  
      pcd_writer.writeBinary(raw_points_dir, *pcl_wait_save); // Save the raw point cloud data
      std::cout << GREEN << "Raw point cloud data saved to: " << raw_points_dir 
                << " with point count: " << pcl_wait_save->points.size() << RESET << std::endl;
      
      pcd_writer.writeBinary(downsampled_points_dir, *downsampled_cloud); // Save the downsampled point cloud data
      std::cout << GREEN << "Downsampled point cloud data saved to: " << downsampled_points_dir 
                << " with point count after filtering: " << downsampled_cloud->points.size() << RESET << std::endl;

      if(colmap_output_en)
      {
        fout_points << "# 3D point list with one line of data per point\n";
        fout_points << "#  POINT_ID, X, Y, Z, R, G, B, ERROR\n";
        for (size_t i = 0; i < downsampled_cloud->size(); ++i) 
        {
            const auto& point = downsampled_cloud->points[i];
            fout_points << i << " "
                        << std::fixed << std::setprecision(6)
                        << point.x << " " << point.y << " " << point.z << " "
                        << static_cast<int>(point.r) << " "
                        << static_cast<int>(point.g) << " "
                        << static_cast<int>(point.b) << " "
                        << 0 << std::endl;
        }
      }
    }
    else
    {      
      pcd_writer.writeBinary(raw_points_dir, *pcl_wait_save_intensity);
      std::cout << GREEN << "Raw point cloud data saved to: " << raw_points_dir 
                << " with point count: " << pcl_wait_save_intensity->points.size() << RESET << std::endl;
    }
  }
}

void LIVMapper::run() 
{
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node_);
  const char *trial=std::getenv("XFEAT_PIPELINE");
  const std::string mode=trial ? trial : "serial";
  // Timer-based propagation shares the estimator state. Leave that mode serial.
  const bool ingress = mode!="serial" && !imu_prop_enable && slam_mode_==LIVO &&
      vio_manager->use_hybrid_mode_ && vio_manager->feature_type_==fast_livo2::FeatureType::XFEAT &&
      bool(vio_manager->feature_detector_);
  if (ingress && mode!="ingress") pipeline_=std::make_unique<XFeatPipeline>(*vio_manager);
  printf("PIPELINE ingress=%d extract=%d\n",int(ingress),int(bool(pipeline_)));
  std::atomic<bool> stop{false};
  std::exception_ptr input_failure;
  std::thread receiver;
  if (ingress) receiver=std::thread([&]{
    try {
      while (!stop.load() && rclcpp::ok()) executor.spin_once(std::chrono::milliseconds(10));
    } catch (...) {
      input_failure=std::current_exception(); stop.store(true); sig_buffer.notify_all();
    }
  });
  auto finish=[&]{
    stop.store(true);
    if (receiver.joinable()) receiver.join();
    pipeline_.reset();
  };
  try {
    rclcpp::WallRate rate(5000);
    while (rclcpp::ok() && !stop.load()) {
      if (!ingress) executor.spin_some();
      {
        std::unique_lock<std::mutex> lock(mtx_buffer);
        if (!sync_packages(LidarMeasures)) {
          if (ingress) sig_buffer.wait_for(lock,std::chrono::milliseconds(5));
          else { lock.unlock(); rate.sleep(); }
          continue;
        }
      }
      handleFirstFrame();
      processImu();
      stateEstimationAndMapping();
    }
  } catch (...) { finish(); throw; }
  finish();
  if (input_failure) std::rethrow_exception(input_failure);
  savePCD();
}

void LIVMapper::prop_imu_once(StatesGroup &imu_prop_state, const double dt, V3D acc_avr, V3D angvel_avr)
{
  double mean_acc_norm = p_imu->IMU_mean_acc_norm;
  acc_avr = acc_avr * G_m_s2 / mean_acc_norm - imu_prop_state.bias_a;
  angvel_avr -= imu_prop_state.bias_g;

  M3D Exp_f = Exp(angvel_avr, dt);
  /* propogation of IMU attitude */
  imu_prop_state.rot_end = imu_prop_state.rot_end * Exp_f;

  /* Specific acceleration (global frame) of IMU */
  V3D acc_imu = imu_prop_state.rot_end * acc_avr + V3D(imu_prop_state.gravity[0], imu_prop_state.gravity[1], imu_prop_state.gravity[2]);

  /* propogation of IMU */
  imu_prop_state.pos_end = imu_prop_state.pos_end + imu_prop_state.vel_end * dt + 0.5 * acc_imu * dt * dt;

  /* velocity of IMU */
  imu_prop_state.vel_end = imu_prop_state.vel_end + acc_imu * dt;
}

void LIVMapper::imu_prop_callback()
{
  if (p_imu->imu_need_init || !new_imu || !ekf_finish_once) { return; }
  mtx_buffer_imu_prop.lock();
  new_imu = false; // 控制propagate频率和IMU频率一致
  if (imu_prop_enable && !prop_imu_buffer.empty())
  {
    static double last_t_from_lidar_end_time = 0;
    if (state_update_flg)
    {
      imu_propagate = latest_ekf_state;
      // drop all useless imu pkg
      while (!prop_imu_buffer.empty() && fast_livo::seconds(prop_imu_buffer.front().header.stamp) < latest_ekf_time)
      {
        prop_imu_buffer.pop_front();
      }
      last_t_from_lidar_end_time = 0;
      for (int i = 0; i < prop_imu_buffer.size(); i++)
      {
        double t_from_lidar_end_time = fast_livo::seconds(prop_imu_buffer[i].header.stamp) - latest_ekf_time;
        double dt = t_from_lidar_end_time - last_t_from_lidar_end_time;
        // cout << "prop dt" << dt << ", " << t_from_lidar_end_time << ", " << last_t_from_lidar_end_time << endl;
        V3D acc_imu(prop_imu_buffer[i].linear_acceleration.x, prop_imu_buffer[i].linear_acceleration.y, prop_imu_buffer[i].linear_acceleration.z);
        V3D omg_imu(prop_imu_buffer[i].angular_velocity.x, prop_imu_buffer[i].angular_velocity.y, prop_imu_buffer[i].angular_velocity.z);
        prop_imu_once(imu_propagate, dt, acc_imu, omg_imu);
        last_t_from_lidar_end_time = t_from_lidar_end_time;
      }
      state_update_flg = false;
    }
    else
    {
      V3D acc_imu(newest_imu.linear_acceleration.x, newest_imu.linear_acceleration.y, newest_imu.linear_acceleration.z);
      V3D omg_imu(newest_imu.angular_velocity.x, newest_imu.angular_velocity.y, newest_imu.angular_velocity.z);
      double t_from_lidar_end_time = fast_livo::seconds(newest_imu.header.stamp) - latest_ekf_time;
      double dt = t_from_lidar_end_time - last_t_from_lidar_end_time;
      prop_imu_once(imu_propagate, dt, acc_imu, omg_imu);
      last_t_from_lidar_end_time = t_from_lidar_end_time;
    }

    V3D posi, vel_i;
    Eigen::Quaterniond q;
    posi = imu_propagate.pos_end;
    vel_i = imu_propagate.vel_end;
    q = Eigen::Quaterniond(imu_propagate.rot_end);
    imu_prop_odom.header.frame_id = "world";
    imu_prop_odom.header.stamp = newest_imu.header.stamp;
    imu_prop_odom.pose.pose.position.x = posi.x();
    imu_prop_odom.pose.pose.position.y = posi.y();
    imu_prop_odom.pose.pose.position.z = posi.z();
    imu_prop_odom.pose.pose.orientation.w = q.w();
    imu_prop_odom.pose.pose.orientation.x = q.x();
    imu_prop_odom.pose.pose.orientation.y = q.y();
    imu_prop_odom.pose.pose.orientation.z = q.z();
    imu_prop_odom.twist.twist.linear.x = vel_i.x();
    imu_prop_odom.twist.twist.linear.y = vel_i.y();
    imu_prop_odom.twist.twist.linear.z = vel_i.z();
    pubImuPropOdom->publish(imu_prop_odom);
  }
  mtx_buffer_imu_prop.unlock();
}

void LIVMapper::transformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t, const PointCloudXYZI::Ptr &input_cloud, PointCloudXYZI::Ptr &trans_cloud)
{
  PointCloudXYZI().swap(*trans_cloud);
  trans_cloud->reserve(input_cloud->size());
  for (size_t i = 0; i < input_cloud->size(); i++)
  {
    pcl::PointXYZINormal p_c = input_cloud->points[i];
    Eigen::Vector3d p(p_c.x, p_c.y, p_c.z);
    p = (rot * (extR * p + extT) + t);
    PointType pi;
    pi.x = p(0);
    pi.y = p(1);
    pi.z = p(2);
    pi.intensity = p_c.intensity;
    trans_cloud->points.push_back(pi);
  }
}

void LIVMapper::pointBodyToWorld(const PointType &pi, PointType &po)
{
  V3D p_body(pi.x, pi.y, pi.z);
  V3D p_global(_state.rot_end * (extR * p_body + extT) + _state.pos_end);
  po.x = p_global(0);
  po.y = p_global(1);
  po.z = p_global(2);
  po.intensity = pi.intensity;
}

template <typename T> void LIVMapper::pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
  V3D p_body(pi[0], pi[1], pi[2]);
  V3D p_global(_state.rot_end * (extR * p_body + extT) + _state.pos_end);
  po[0] = p_global(0);
  po[1] = p_global(1);
  po[2] = p_global(2);
}

template <typename T> Matrix<T, 3, 1> LIVMapper::pointBodyToWorld(const Matrix<T, 3, 1> &pi)
{
  V3D p(pi[0], pi[1], pi[2]);
  p = (_state.rot_end * (extR * p + extT) + _state.pos_end);
  Matrix<T, 3, 1> po(p[0], p[1], p[2]);
  return po;
}

void LIVMapper::RGBpointBodyToWorld(PointType const *const pi, PointType *const po)
{
  V3D p_body(pi->x, pi->y, pi->z);
  V3D p_global(_state.rot_end * (extR * p_body + extT) + _state.pos_end);
  po->x = p_global(0);
  po->y = p_global(1);
  po->z = p_global(2);
  po->intensity = pi->intensity;
}

// Drop IMU / image data stamped before the first LiDAR scan. Called with mtx_buffer held.
void LIVMapper::dropPreLidarData(double first_lidar_time)
{
  while (!imu_buffer.empty() && fast_livo::seconds(imu_buffer.front()->header.stamp) < first_lidar_time) imu_buffer.pop_front();
  while (!img_time_buffer.empty() && img_time_buffer.front() < first_lidar_time)
  {
    img_time_buffer.pop_front();
    img_buffer.pop_front();
  }
}

void LIVMapper::standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg)
{
  if (!lidar_en) return;
  mtx_buffer.lock();

  double cur_head_time = fast_livo::seconds(msg->header.stamp) + lidar_time_offset;
  // cout<<"got feature"<<endl;
  if (cur_head_time < last_timestamp_lidar)
  {
    RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "lidar loop back, clear buffer");
    lid_raw_data_buffer.clear();
  }
  // RCLCPP_INFO(rclcpp::get_logger("fast_livo"), "get point cloud at time: %.6f", fast_livo::seconds(msg->header.stamp));
  PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
  p_pre->process(msg, ptr);
  if (lid_header_time_buffer.empty() && last_timestamp_lidar < 0.0) dropPreLidarData(cur_head_time);
  lid_raw_data_buffer.push_back(ptr);
  lid_header_time_buffer.push_back(cur_head_time);
  last_timestamp_lidar = cur_head_time;

  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

void LIVMapper::livox_pcl_cbk(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr &msg_in)
{
  if (!lidar_en) return;
  mtx_buffer.lock();
  livox_ros_driver2::msg::CustomMsg::SharedPtr msg(new livox_ros_driver2::msg::CustomMsg(*msg_in));
  // if fast_livo::seconds(((abs(msg->header.stamp) - last_timestamp_lidar) > 0.2 && last_timestamp_lidar > 0) || sync_jump_flag)
  // {
  //   RCLCPP_WARN(rclcpp::get_logger("fast_livo"), "lidar jumps %.3f\n", fast_livo::seconds(msg->header.stamp) - last_timestamp_lidar);
  //   sync_jump_flag = true;
  //   msg->header.stamp = fast_livo::stamp(last_timestamp_lidar + 0.1);
  // }
  if (abs(last_timestamp_imu - fast_livo::seconds(msg->header.stamp)) > 1.0 && !imu_buffer.empty())
  {
    double timediff_imu_wrt_lidar = last_timestamp_imu - fast_livo::seconds(msg->header.stamp);
    printf("\033[95mSelf sync IMU and LiDAR, HARD time lag is %.10lf \n\033[0m", timediff_imu_wrt_lidar - 0.100);
    // imu_time_offset = timediff_imu_wrt_lidar;
  }

  double cur_head_time = fast_livo::seconds(msg->header.stamp);
  RCLCPP_INFO(rclcpp::get_logger("fast_livo"), "Get LiDAR, its header time: %.6f", cur_head_time);
  if (cur_head_time < last_timestamp_lidar)
  {
    RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "lidar loop back, clear buffer");
    lid_raw_data_buffer.clear();
  }
  // RCLCPP_INFO(rclcpp::get_logger("fast_livo"), "get point cloud at time: %.6f", fast_livo::seconds(msg->header.stamp));
  PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
  p_pre->process(msg, ptr);

  if (!ptr || ptr->empty()) {
    RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "Received an empty point cloud");
    mtx_buffer.unlock();
    return;
  }

  if (lid_header_time_buffer.empty() && last_timestamp_lidar < 0.0) dropPreLidarData(cur_head_time);
  lid_raw_data_buffer.push_back(ptr);
  lid_header_time_buffer.push_back(cur_head_time);
  last_timestamp_lidar = cur_head_time;

  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

void LIVMapper::imu_cbk(const sensor_msgs::msg::Imu::ConstSharedPtr &msg_in)
{
  if (!imu_en) return;

  // cut by timestamp in dropPreLidarData
  // RCLCPP_INFO(rclcpp::get_logger("fast_livo"), "get imu at time: %.6f", fast_livo::seconds(msg_in->header.stamp));
  sensor_msgs::msg::Imu::SharedPtr msg(new sensor_msgs::msg::Imu(*msg_in));
  msg->header.stamp = fast_livo::stamp(fast_livo::seconds(msg->header.stamp) - imu_time_offset);
  double timestamp = fast_livo::seconds(msg->header.stamp);

  if (last_timestamp_lidar > 0.0 && fabs(last_timestamp_lidar - timestamp) > 0.5 && (!ros_driver_fix_en))
  {
    RCLCPP_WARN_THROTTLE(rclcpp::get_logger("fast_livo"), *node_->get_clock(), 1000, "IMU and LiDAR not synced! delta time: %lf .\n", last_timestamp_lidar - timestamp);
  }

  if (ros_driver_fix_en) timestamp += std::round(last_timestamp_lidar - timestamp);
  msg->header.stamp = fast_livo::stamp(timestamp);

  mtx_buffer.lock();

  if (last_timestamp_imu > 0.0 && timestamp < last_timestamp_imu)
  {
    mtx_buffer.unlock();
    sig_buffer.notify_all();
    RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "imu loop back, offset: %lf \n", last_timestamp_imu - timestamp);
    return;
  }

  // if (last_timestamp_imu > 0.0 && timestamp > last_timestamp_imu + 0.2)
  // {

  //   RCLCPP_WARN(rclcpp::get_logger("fast_livo"), "imu time stamp Jumps %0.4lf seconds \n", timestamp - last_timestamp_imu);
  //   mtx_buffer.unlock();
  //   sig_buffer.notify_all();
  //   return;
  // }

  last_timestamp_imu = timestamp;

  imu_buffer.push_back(msg);
  // cout<<"got imu: "<<timestamp<<" imu size "<<imu_buffer.size()<<endl;
  mtx_buffer.unlock();
  if (imu_prop_enable)
  {
    mtx_buffer_imu_prop.lock();
    if (imu_prop_enable && !p_imu->imu_need_init) { prop_imu_buffer.push_back(*msg); }
    newest_imu = *msg;
    new_imu = true;
    mtx_buffer_imu_prop.unlock();
  }
  sig_buffer.notify_all();
}

cv::Mat LIVMapper::getImageFromMsg(const sensor_msgs::msg::Image::ConstSharedPtr &img_msg)
{
  cv::Mat img;
  img = cv_bridge::toCvCopy(img_msg, "bgr8")->image;
  return img;
}

void LIVMapper::img_cbk(const sensor_msgs::msg::Image::ConstSharedPtr &msg_in)
{
  enqueueImage(msg_in->header.stamp, {}, msg_in);
}

void LIVMapper::enqueueImage(const builtin_interfaces::msg::Time &stamp, cv::Mat decoded,
                             const sensor_msgs::msg::Image::ConstSharedPtr &raw)
{
  if (!img_en) return;

  // Hiliti2022 40Hz
  if (hilti_en)
  {
    static int frame_counter = 0;
    if (++frame_counter % 4 != 0) return;
  }
  // double msg_header_time =  fast_livo::seconds(msg->header.stamp);
  double msg_header_time = fast_livo::seconds(stamp) + img_time_offset;
  if (abs(msg_header_time - last_timestamp_img) < 0.001) return;
  RCLCPP_INFO(rclcpp::get_logger("fast_livo"), "Get image, its header time: %.6f", msg_header_time);
  // cut by timestamp in dropPreLidarData

  if (msg_header_time < last_timestamp_img)
  {
    RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "image loop back. \n");
    return;
  }

  std::unique_lock<std::mutex> lock(mtx_buffer);

  double img_time_correct = msg_header_time; // last_timestamp_lidar + 0.105;

  if (img_time_correct - last_timestamp_img < 0.02)
  {
    RCLCPP_WARN(rclcpp::get_logger("fast_livo"), "Image need Jumps: %.6f", img_time_correct);
    lock.unlock();
    sig_buffer.notify_all();
    return;
  }

  cv::Mat img_cur = decoded.empty() ? getImageFromMsg(raw) : std::move(decoded);
  if (camera_queue_limit > 0)
  {
    // The next VIO update consumes the image already selected by the LIO update.
    const int keep = slam_mode_ == LIVO && LidarMeasures.lio_vio_flg == LIO ? 1 : 0;
    while (img_buffer.size() >= static_cast<std::size_t>(camera_queue_limit))
    {
      img_buffer.erase(img_buffer.begin() + keep);
      img_time_buffer.erase(img_time_buffer.begin() + keep);
      ++dropped_camera_frames;
    }
  }
  img_buffer.push_back(img_cur);
  img_time_buffer.push_back(img_time_correct);
  if (pipeline_) pipeline_->submit(img_time_correct,img_buffer.back(),img_time_buffer);

  // RCLCPP_INFO(rclcpp::get_logger("fast_livo"), "Correct Image time: %.6f", img_time_correct);

  last_timestamp_img = img_time_correct;
  // cv::imshow("img", img);
  // cv::waitKey(1);
  // cout<<"last_timestamp_img:::"<<last_timestamp_img<<endl;
  lock.unlock();
  sig_buffer.notify_all();
}

bool LIVMapper::sync_packages(LidarMeasureGroup &meas)
{
  static const bool allow_early_visual = [] {
    const char *mode = std::getenv("XFEAT_PIPELINE");
    return mode && std::string(mode) == "early";
  }();
  const bool has_lio_for_image = pipeline_ && slam_mode_ == LIVO && meas.lio_vio_flg == LIO;
  if (lid_raw_data_buffer.empty() && lidar_en && !(allow_early_visual && has_lio_for_image)) return false;
  if (img_buffer.empty() && img_en) return false;
  if (imu_buffer.empty() && imu_en) return false;

  switch (slam_mode_)
  {
  case ONLY_LIO:
  {
    if (meas.last_lio_update_time < 0.0) meas.last_lio_update_time = lid_header_time_buffer.front();
    if (!lidar_pushed)
    {
      // If not push the lidar into measurement data buffer
      meas.lidar = lid_raw_data_buffer.front(); // push the first lidar topic
      if (meas.lidar->points.size() <= 1) return false;

      meas.lidar_frame_beg_time = lid_header_time_buffer.front();                                                // generate lidar_frame_beg_time
      meas.lidar_frame_end_time = meas.lidar_frame_beg_time + meas.lidar->points.back().curvature / double(1000); // calc lidar scan end time
      meas.pcl_proc_cur = meas.lidar;
      lidar_pushed = true;                                                                                       // flag
    }

    if (imu_en && last_timestamp_imu < meas.lidar_frame_end_time)
    { // waiting imu message needs to be
      // larger than _lidar_frame_end_time,
      // make sure complete propagate.
      // RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "out sync");
      return false;
    }

    struct MeasureGroup m; // standard method to keep imu message.

    m.imu.clear();
    m.lio_time = meas.lidar_frame_end_time;
    while (!imu_buffer.empty())
    {
      if (fast_livo::seconds(imu_buffer.front()->header.stamp) > meas.lidar_frame_end_time) break;
      m.imu.push_back(imu_buffer.front());
      imu_buffer.pop_front();
    }
    lid_raw_data_buffer.pop_front();
    lid_header_time_buffer.pop_front();

    meas.lio_vio_flg = LIO; // process lidar topic, so timestamp should be lidar scan end.
    meas.measures.push_back(m);
    // RCLCPP_INFO(rclcpp::get_logger("fast_livo"), "ONlY HAS LiDAR and IMU, NO IMAGE!");
    lidar_pushed = false; // sync one whole lidar scan.
    return true;

    break;
  }

  case LIVO:
  {
    /*** For LIVO mode, the time of LIO update is set to be the same as VIO, LIO
     * first than VIO imediatly ***/
    EKF_STATE last_lio_vio_flg = meas.lio_vio_flg;
    // double t0 = omp_get_wtime();
    switch (last_lio_vio_flg)
    {
    // double img_capture_time = meas.lidar_frame_beg_time + exposure_time_init;
    case WAIT:
    case VIO:
    {
      // printf("!!! meas.lio_vio_flg: %d \n", meas.lio_vio_flg);
      double img_capture_time = img_time_buffer.front() + exposure_time_init;
      /*** has img topic, but img topic timestamp larger than lidar end time,
       * process lidar topic. After LIO update, the meas.lidar_frame_end_time
       * will be refresh. ***/
      if (meas.last_lio_update_time < 0.0) meas.last_lio_update_time = lid_header_time_buffer.front();
      // printf("[ Data Cut ] wait \n");
      // printf("[ Data Cut ] last_lio_update_time: %lf \n",
      // meas.last_lio_update_time);

      double lid_newest_time = lid_header_time_buffer.back() + lid_raw_data_buffer.back()->points.back().curvature / double(1000);
      double imu_newest_time = fast_livo::seconds(imu_buffer.back()->header.stamp);

      if (img_capture_time < meas.last_lio_update_time + 0.00001)
      {
        img_buffer.pop_front();
        img_time_buffer.pop_front();
        RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "[ Data Cut ] Throw one image frame! \n");
        return false;
      }

      if (img_capture_time > lid_newest_time || img_capture_time > imu_newest_time)
      {
        // RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "lost first camera frame");
        // printf("img_capture_time, lid_newest_time, imu_newest_time: %lf , %lf
        // , %lf \n", img_capture_time, lid_newest_time, imu_newest_time);
        return false;
      }

      struct MeasureGroup m;

      // printf("[ Data Cut ] LIO \n");
      // printf("[ Data Cut ] img_capture_time: %lf \n", img_capture_time);
      m.imu.clear();
      m.lio_time = img_capture_time;
      while (!imu_buffer.empty())
      {
        if (fast_livo::seconds(imu_buffer.front()->header.stamp) > m.lio_time) break;

        if (fast_livo::seconds(imu_buffer.front()->header.stamp) > meas.last_lio_update_time) m.imu.push_back(imu_buffer.front());

        imu_buffer.pop_front();
        // printf("[ Data Cut ] imu time: %lf \n",
        // fast_livo::seconds(imu_buffer.front()->header.stamp));
      }

      *(meas.pcl_proc_cur) = *(meas.pcl_proc_next);
      PointCloudXYZI().swap(*meas.pcl_proc_next);

      int lid_frame_num = lid_raw_data_buffer.size();
      int max_size = meas.pcl_proc_cur->size() + 24000 * lid_frame_num;
      meas.pcl_proc_cur->reserve(max_size);
      meas.pcl_proc_next->reserve(max_size);
      // deque<PointCloudXYZI::Ptr> lidar_buffer_tmp;

      while (!lid_raw_data_buffer.empty())
      {
        if (lid_header_time_buffer.front() > img_capture_time) break;
        const auto &pcl=lid_raw_data_buffer.front()->points;
        double frame_header_time(lid_header_time_buffer.front());
        float max_offs_time_ms = (m.lio_time - frame_header_time) * 1000.0f;

        for (int i = 0; i < pcl.size(); i++)
        {
          auto pt = pcl[i];
          if (pcl[i].curvature < max_offs_time_ms)
          {
            pt.curvature += (frame_header_time - meas.last_lio_update_time) * 1000.0f;
            meas.pcl_proc_cur->points.push_back(pt);
          }
          else
          {
            pt.curvature += (frame_header_time - m.lio_time) * 1000.0f;
            meas.pcl_proc_next->points.push_back(pt);
          }
        }
        lid_raw_data_buffer.pop_front();
        lid_header_time_buffer.pop_front();
      }

      meas.measures.push_back(m);
      meas.lio_vio_flg = LIO;
      // meas.last_lio_update_time = m.lio_time;
      // printf("!!! meas.lio_vio_flg: %d \n", meas.lio_vio_flg);
      // printf("[ Data Cut ] pcl_proc_cur number: %d \n", meas.pcl_proc_cur
      // ->points.size()); printf("[ Data Cut ] LIO process time: %lf \n",
      // omp_get_wtime() - t0);
      return true;
    }

    case LIO:
    {
      double img_capture_time = img_time_buffer.front() + exposure_time_init;
      meas.lio_vio_flg = VIO;
      // printf("[ Data Cut ] VIO \n");
      meas.measures.clear();
      double imu_time = fast_livo::seconds(imu_buffer.front()->header.stamp);

      struct MeasureGroup m;
      m.vio_time = img_capture_time;
      m.lio_time = meas.last_lio_update_time;
      m.img = img_buffer.front();
      if (pipeline_) pipeline_->select(img_time_buffer.front());
      // while ((!imu_buffer.empty() && (imu_time < img_capture_time)))
      // {
      //   imu_time = fast_livo::seconds(imu_buffer.front()->header.stamp);
      //   if (imu_time > img_capture_time) break;
      //   m.imu.push_back(imu_buffer.front());
      //   imu_buffer.pop_front();
      //   printf("[ Data Cut ] imu time: %lf \n",
      //   fast_livo::seconds(imu_buffer.front()->header.stamp));
      // }
      img_buffer.pop_front();
      img_time_buffer.pop_front();
      meas.measures.push_back(m);
      lidar_pushed = false; // after VIO update, the _lidar_frame_end_time will be refresh.
      // printf("[ Data Cut ] VIO process time: %lf \n", omp_get_wtime() - t0);
      return true;
    }

    default:
    {
      // printf("!! WRONG EKF STATE !!");
      return false;
    }
      // return false;
    }
    break;
  }

  case ONLY_LO:
  {
    if (!lidar_pushed) 
    { 
      // If not in lidar scan, need to generate new meas
      if (lid_raw_data_buffer.empty())  return false;
      meas.lidar = lid_raw_data_buffer.front(); // push the first lidar topic
      meas.lidar_frame_beg_time = lid_header_time_buffer.front(); // generate lidar_beg_time
      meas.lidar_frame_end_time  = meas.lidar_frame_beg_time + meas.lidar->points.back().curvature / double(1000); // calc lidar scan end time
      lidar_pushed = true;             
    }
    struct MeasureGroup m; // standard method to keep imu message.
    m.lio_time = meas.lidar_frame_end_time;
    lid_raw_data_buffer.pop_front();
    lid_header_time_buffer.pop_front();
    lidar_pushed = false; // sync one whole lidar scan.
    meas.lio_vio_flg = LO; // process lidar topic, so timestamp should be lidar scan end.
    meas.measures.push_back(m);
    return true;
    break;
  }

  default:
  {
    printf("!! WRONG SLAM TYPE !!");
    return false;
  }
  }
  RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "out sync");
}

void LIVMapper::publish_img_rgb(const rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr &pubImage, VIOManagerPtr vio_manager)
{
  if (pubImage->get_subscription_count() + pubImage->get_intra_process_subscription_count() == 0) return;
  cv::Mat img_rgb = vio_manager->img_cp;
  cv_bridge::CvImage out_msg;
  out_msg.header.stamp = node_->now();
  // out_msg.header.frame_id = "camera_init";
  out_msg.encoding = sensor_msgs::image_encodings::BGR8;
  out_msg.image = img_rgb;
  pubImage->publish(*out_msg.toImageMsg());
}

void LIVMapper::publish_frame_world(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudFullRes, VIOManagerPtr vio_manager)
{
  if (pcl_w_wait_pub->empty()) return;
  PointCloudXYZRGB::Ptr laserCloudWorldRGB(new PointCloudXYZRGB());
  if (img_en)
  {
    static int pub_num = 1;
    *pcl_wait_pub += *pcl_w_wait_pub;
    if(pub_num == pub_scan_num)
    {
      pub_num = 1;
      size_t size = pcl_wait_pub->points.size();
      laserCloudWorldRGB->reserve(size);
      // double inv_expo = _state.inv_expo_time;
      cv::Mat img_rgb = vio_manager->img_rgb;
      for (size_t i = 0; i < size; i++)
      {
        PointTypeRGB pointRGB;
        pointRGB.x = pcl_wait_pub->points[i].x;
        pointRGB.y = pcl_wait_pub->points[i].y;
        pointRGB.z = pcl_wait_pub->points[i].z;

        V3D p_w(pcl_wait_pub->points[i].x, pcl_wait_pub->points[i].y, pcl_wait_pub->points[i].z);
        V3D pf(vio_manager->new_frame_->w2f(p_w)); if (pf[2] < 0) continue;
        V2D pc(vio_manager->new_frame_->w2c(p_w));

        if (vio_manager->new_frame_->cam_->isInFrame(pc.cast<int>(), 3)) // 100
        {
          V3F pixel = vio_manager->getInterpolatedPixel(img_rgb, pc);
          pointRGB.r = pixel[2];
          pointRGB.g = pixel[1];
          pointRGB.b = pixel[0];
          // pointRGB.r = pixel[2] * inv_expo; pointRGB.g = pixel[1] * inv_expo; pointRGB.b = pixel[0] * inv_expo;
          // if (pointRGB.r > 255) pointRGB.r = 255;
          // else if (pointRGB.r < 0) pointRGB.r = 0;
          // if (pointRGB.g > 255) pointRGB.g = 255;
          // else if (pointRGB.g < 0) pointRGB.g = 0;
          // if (pointRGB.b > 255) pointRGB.b = 255;
          // else if (pointRGB.b < 0) pointRGB.b = 0;
          if (pf.norm() > blind_rgb_points) laserCloudWorldRGB->push_back(pointRGB);
        }
      }
    }
    else
    {
      pub_num++;
    }
  }

  if (pubLaserCloudFullRes->get_subscription_count() + pubLaserCloudFullRes->get_intra_process_subscription_count() > 0)
  {
    /*** Publish Frame ***/
    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    if (img_en)
    {
      // cout << "RGB pointcloud size: " << laserCloudWorldRGB->size() << endl;
      pcl::toROSMsg(*laserCloudWorldRGB, laserCloudmsg);
    }
    else
    {
      pcl::toROSMsg(*pcl_w_wait_pub, laserCloudmsg);
    }
    laserCloudmsg.header.stamp = node_->now(); //.fromSec(last_timestamp_lidar);
    laserCloudmsg.header.frame_id = "camera_init";
    pubLaserCloudFullRes->publish(laserCloudmsg);

  }

  /**************** save map ****************/
  /* 1. make sure you have enough memories
  /* 2. noted that pcd save will influence the real-time performences **/
  if (pcd_save_en)
  {
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(size, 1));
    static int scan_wait_num = 0;

    if (img_en)
    {
      *pcl_wait_save += *laserCloudWorldRGB;
    }
    else
    {
      *pcl_wait_save_intensity += *pcl_w_wait_pub;
    }
    scan_wait_num++;

    if ((pcl_wait_save->size() > 0 || pcl_wait_save_intensity->size() > 0) && pcd_save_interval > 0 && scan_wait_num >= pcd_save_interval)
    {
      pcd_index++;
      string all_points_dir(string(output_directory + "/PCD/") + to_string(pcd_index) + string(".pcd"));
      pcl::PCDWriter pcd_writer;
      if (pcd_save_en)
      {
        cout << "current scan saved to /PCD/" << all_points_dir << endl;
        if (img_en)
        {
          pcd_writer.writeBinary(all_points_dir, *pcl_wait_save); // pcl::io::savePCDFileASCII(all_points_dir, *pcl_wait_save);
          PointCloudXYZRGB().swap(*pcl_wait_save);
        }
        else
        {
          pcd_writer.writeBinary(all_points_dir, *pcl_wait_save_intensity);
          PointCloudXYZI().swap(*pcl_wait_save_intensity);
        }        
        Eigen::Quaterniond q(_state.rot_end);
        fout_pcd_pos << _state.pos_end[0] << " " << _state.pos_end[1] << " " << _state.pos_end[2] << " " << q.w() << " " << q.x() << " " << q.y()
                     << " " << q.z() << " " << endl;
        scan_wait_num = 0;
      }
    }
  }
  if(laserCloudWorldRGB->size() > 0)  PointCloudXYZI().swap(*pcl_wait_pub); 
  PointCloudXYZI().swap(*pcl_w_wait_pub);
}

void LIVMapper::publish_visual_sub_map(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubSubVisualMap)
{
  PointCloudXYZI::Ptr laserCloudFullRes(visual_sub_map);
  int size = laserCloudFullRes->points.size(); if (size == 0) return;
  PointCloudXYZI::Ptr sub_pcl_visual_map_pub(new PointCloudXYZI());
  *sub_pcl_visual_map_pub = *laserCloudFullRes;
  if (1)
  {
    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*sub_pcl_visual_map_pub, laserCloudmsg);
    laserCloudmsg.header.stamp = node_->now();
    laserCloudmsg.header.frame_id = "camera_init";
    pubSubVisualMap->publish(laserCloudmsg);
  }
}

void LIVMapper::publish_effect_world(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudEffect, const std::vector<PointToPlane> &ptpl_list)
{
  int effect_feat_num = ptpl_list.size();
  PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(effect_feat_num, 1));
  for (int i = 0; i < effect_feat_num; i++)
  {
    laserCloudWorld->points[i].x = ptpl_list[i].point_w_[0];
    laserCloudWorld->points[i].y = ptpl_list[i].point_w_[1];
    laserCloudWorld->points[i].z = ptpl_list[i].point_w_[2];
  }
  sensor_msgs::msg::PointCloud2 laserCloudFullRes3;
  pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
  laserCloudFullRes3.header.stamp = node_->now();
  laserCloudFullRes3.header.frame_id = "camera_init";
  pubLaserCloudEffect->publish(laserCloudFullRes3);
}

template <typename T> void LIVMapper::set_posestamp(T &out)
{
  const Eigen::Quaterniond orientation(_state.rot_end);
  out.position.x = _state.pos_end(0);
  out.position.y = _state.pos_end(1);
  out.position.z = _state.pos_end(2);
  out.orientation.x = orientation.x();
  out.orientation.y = orientation.y();
  out.orientation.z = orientation.z();
  out.orientation.w = orientation.w();
}

void LIVMapper::publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr &pubOdomAftMapped)
{
  static std::ofstream est_file(output_directory + "/est.txt", std::ios::out | std::ios::app);
  if (!est_file.is_open()) {
      RCLCPP_ERROR(rclcpp::get_logger("fast_livo"), "Failed to open est.txt for writing");
  }

  odomAftMapped.header.frame_id = "camera_init";
  odomAftMapped.child_frame_id = "aft_mapped";
  odomAftMapped.header.stamp = node_->now(); //.builtin_interfaces::msg::Time{}fromSec(last_timestamp_lidar);
  // odomAftMapped.header.stamp = fast_livo::stamp(last_timestamp_lidar);

  set_posestamp(odomAftMapped.pose.pose);

  geometry_msgs::msg::TransformStamped transform;
  transform.header = odomAftMapped.header;
  transform.child_frame_id = odomAftMapped.child_frame_id;
  transform.transform.translation.x = _state.pos_end.x();
  transform.transform.translation.y = _state.pos_end.y();
  transform.transform.translation.z = _state.pos_end.z();
  transform.transform.rotation = odomAftMapped.pose.pose.orientation;
  tf_broadcaster_->sendTransform(transform);
  pubOdomAftMapped->publish(odomAftMapped);


  if (est_file.is_open()) {
        double t = fast_livo::seconds(odomAftMapped.header.stamp);
        const auto &pose = odomAftMapped.pose.pose;
        est_file << std::fixed << std::setprecision(6)
                 << t << " "
                 << pose.position.x << " "
                 << pose.position.y << " "
                 << pose.position.z << " "
                 << pose.orientation.x << " "
                 << pose.orientation.y << " "
                 << pose.orientation.z << " "
                 << pose.orientation.w << "\n";
        est_file.flush();
    }
}

void LIVMapper::publish_mavros(const rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr &mavros_pose_publisher)
{
  msg_body_pose.header.stamp = node_->now();
  msg_body_pose.header.frame_id = "camera_init";
  set_posestamp(msg_body_pose.pose);
  mavros_pose_publisher->publish(msg_body_pose);
}

void LIVMapper::publish_path(const rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath)
{
  set_posestamp(msg_body_pose.pose);
  msg_body_pose.header.stamp = node_->now();
  msg_body_pose.header.frame_id = "camera_init";
  path.poses.push_back(msg_body_pose);
  if (pubPath->get_subscription_count() + pubPath->get_intra_process_subscription_count() > 0)
    pubPath->publish(path);
}
