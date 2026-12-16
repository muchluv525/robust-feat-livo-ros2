#include "feature_factory.h"
#include "direct_method_adapter.h"
#include "orb_detector.h"
#include "lightglue_detector.h"
#include "superglue_detector.h"
#include "xfeat_detector.h"
#include "ros2_parameters.h"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <filesystem>
#include <stdexcept>
#include <algorithm>

static std::string resolvePath(rclcpp::Node &node, const std::string &value)
{
    const std::filesystem::path path(value);
    if (path.is_absolute() || path.empty()) return value;
    const auto root = fast_livo::parameter<std::string>(
        node, "model_root", ament_index_cpp::get_package_share_directory("fast_livo"));
    return (std::filesystem::path(root) / path).string();
}

namespace fast_livo2 {

std::unique_ptr<AbstractFeatureDetector> 
FeatureFactory::createDetector(FeatureType type, rclcpp::Node& nh) {
    switch (type) {
        case FeatureType::ORB:
            return createORBDetector(nh);
        
        case FeatureType::DIRECT:
            return std::make_unique<DirectMethodAdapter>();

        case FeatureType::LIGHTGLUE:
            return createLightGlueDetector(nh);

        case FeatureType::SUPERGLUE:
            return createSuperGlueDetector(nh);

        case FeatureType::XFEAT:
            return createXFeatDetector(nh);

        default:
            throw std::runtime_error("Unknown feature type requested");
    }
}

FeatureType FeatureFactory::stringToFeatureType(const std::string& type_str) {
    std::string upper_str = type_str;
    std::transform(upper_str.begin(), upper_str.end(), upper_str.begin(), ::toupper);
    
    if (upper_str == "ORB") {
        return FeatureType::ORB;
    } else if (upper_str == "DIRECT") {
        return FeatureType::DIRECT;
    } else if (upper_str == "LIGHTGLUE") {
        return FeatureType::LIGHTGLUE;
    } else if (upper_str == "SUPERGLUE") {
        return FeatureType::SUPERGLUE;
    } else if (upper_str == "XFEAT") {
        return FeatureType::XFEAT;
    } else {
        throw std::runtime_error("Unknown feature type: " + type_str);
    }
}

std::string FeatureFactory::featureTypeToString(FeatureType type) {
    switch (type) {
        case FeatureType::ORB:
            return "ORB";
        case FeatureType::DIRECT:
            return "DIRECT";
        case FeatureType::LIGHTGLUE:
            return "LIGHTGLUE";
        case FeatureType::SUPERGLUE:
            return "SUPERGLUE";
        case FeatureType::XFEAT:
            return "XFEAT";
        default:
            return "UNKNOWN";
    }
}

bool FeatureFactory::isFeatureTypeAvailable(FeatureType type) {
    switch (type) {
        case FeatureType::ORB:
        case FeatureType::DIRECT:
            return true;  // Always available in OpenCV
        
        case FeatureType::LIGHTGLUE:
        case FeatureType::SUPERGLUE:
        case FeatureType::XFEAT:
            // TODO: Add checks for these custom detectors
            return false;

        default:
            return false;
    }
}

std::vector<std::string> FeatureFactory::getAvailableFeatureTypes() {
    std::vector<std::string> available;
    
    for (auto type : {FeatureType::ORB, FeatureType::DIRECT,
                      FeatureType::LIGHTGLUE, FeatureType::SUPERGLUE,
                      FeatureType::XFEAT}) {
        if (isFeatureTypeAvailable(type)) {
            available.push_back(featureTypeToString(type));
        }
    }
    
    return available;
}

std::unique_ptr<AbstractFeatureDetector> 
FeatureFactory::createORBDetector(rclcpp::Node& nh) {
    // Read ORB parameters from ROS
    int nfeatures = fast_livo::parameter<int>(nh, "orb.nfeatures", 1000);
    float scale_factor = fast_livo::parameter<float>(nh, "orb.scale_factor", 1.2f);
    int nlevels = fast_livo::parameter<int>(nh, "orb.nlevels", 8);
    int edge_threshold = fast_livo::parameter<int>(nh, "orb.edge_threshold", 31);
    int first_level = fast_livo::parameter<int>(nh, "orb.first_level", 0);
    int WTA_K = fast_livo::parameter<int>(nh, "orb.WTA_K", 2);
    int score_type = fast_livo::parameter<int>(nh, "orb.score_type", cv::ORB::HARRIS_SCORE);
    int patch_size = fast_livo::parameter<int>(nh, "orb.patch_size", 31);
    int fast_threshold = fast_livo::parameter<int>(nh, "orb.fast_threshold", 20);
    bool end2end = fast_livo::parameter<bool>(nh, "lightglue.end2end", false);

    return std::make_unique<ORBDetector>(
        nfeatures, scale_factor, nlevels, edge_threshold,
        first_level, WTA_K, static_cast<cv::ORB::ScoreType>(score_type),
        patch_size, fast_threshold, end2end
    );
}

std::unique_ptr<AbstractFeatureDetector>
FeatureFactory::createLightGlueDetector(rclcpp::Node& nh) {
    std::string extractor_path = resolvePath(nh, fast_livo::parameter<std::string>(nh, "lightglue.extractor_path", "weights/superpoint.onnx"));
    std::string lightglue_path = resolvePath(nh, fast_livo::parameter<std::string>(nh, "lightglue.lightglue_path", "weights/lightglue.onnx"));
    std::string extractor_type = fast_livo::parameter<std::string>(nh, "lightglue.extractor_type", "superpoint");
    std::string device = fast_livo::parameter<std::string>(nh, "lightglue.device", "cpu");
    bool end2end = fast_livo::parameter<bool>(nh, "lightglue.end2end", false);
    int image_size = fast_livo::parameter<int>(nh, "lightglue.image_size", 512);
    int border_remove = fast_livo::parameter<int>(nh, "lightglue.border_remove", 4);
    float confidence_thresh = fast_livo::parameter<float>(nh, "lightglue.confidence_thresh", 0.015f);
    int dist_thresh = fast_livo::parameter<int>(nh, "lightglue.dist_thresh", 2);
    float match_threshold = fast_livo::parameter<float>(nh, "lightglue.match_threshold", 0.1f);

    return std::make_unique<LightGlueDetector>(
        extractor_path,
        lightglue_path,
        extractor_type,
        device,
        end2end,
        image_size,
        border_remove,
        confidence_thresh,
        dist_thresh,
        match_threshold
    );
}

std::unique_ptr<AbstractFeatureDetector>
FeatureFactory::createSuperGlueDetector(rclcpp::Node& nh) {
    std::string superpoint_path = resolvePath(nh, fast_livo::parameter<std::string>(nh, "superglue.superpoint_path", "weights/superpoint.onnx"));
    std::string superglue_path = resolvePath(nh, fast_livo::parameter<std::string>(nh, "superglue.superglue_path", "weights/superglue.onnx"));
    std::string device = fast_livo::parameter<std::string>(nh, "superglue.device", "cpu");
    bool end2end = fast_livo::parameter<bool>(nh, "superglue.end2end", false);
    int border_remove = fast_livo::parameter<int>(nh, "superglue.border_remove", 4);
    float confidence_thresh = fast_livo::parameter<float>(nh, "superglue.confidence_thresh", 0.015f);
    int dist_thresh = fast_livo::parameter<int>(nh, "superglue.dist_thresh", 2);
    float match_threshold = fast_livo::parameter<float>(nh, "superglue.match_threshold", 0.1f);

    return std::make_unique<SuperGlueDetector>(
        superpoint_path,
        superglue_path,
        device,
        end2end,
        border_remove,
        confidence_thresh,
        dist_thresh,
        match_threshold
    );
}

std::unique_ptr<AbstractFeatureDetector>
FeatureFactory::createXFeatDetector(rclcpp::Node& nh) {
    std::string xfeat_extractor_path = resolvePath(nh, fast_livo::parameter<std::string>(nh, "xfeat.extractor_path", "weights/xfeat.onnx"));
    std::string xfeat_matcher_path = resolvePath(nh, fast_livo::parameter<std::string>(nh, "xfeat.matcher_path", "weights/xfeat_matcher.onnx"));
    std::string device = fast_livo::parameter<std::string>(nh, "xfeat.device", "cpu");
    int border_remove = fast_livo::parameter<int>(nh, "xfeat.border_remove", 4);
    float confidence_thresh = fast_livo::parameter<float>(nh, "xfeat.confidence_thresh", 0.015f);
    int dist_thresh = fast_livo::parameter<int>(nh, "xfeat.dist_thresh", 2);
    float match_threshold = fast_livo::parameter<float>(nh, "xfeat.match_threshold", 0.1f);

    auto det = std::make_unique<XFeatDetector>(
        xfeat_extractor_path,
        xfeat_matcher_path,
        device,
        border_remove,
        confidence_thresh,
        dist_thresh,
        match_threshold,
        fast_livo::parameter<int>(nh, "xfeat.input_width", 640),
        fast_livo::parameter<int>(nh, "xfeat.input_height", 480)
    );
    det->setMinCossim(fast_livo::parameter<float>(nh, "xfeat.min_cossim", 0.82f));
    det->setTopK(fast_livo::parameter<int>(nh, "xfeat.top_k", 0));
    return det;
}

} // namespace fast_livo2
