#pragma once
#include <atomic>
#include <condition_variable>
#include <future>
#include <map>
#include <thread>
#include <deque>
#include <algorithm>
#include "vio.h"

// One producer (camera), one extraction worker, and the original ordered estimator.
// Slots follow the original camera queue. Work for evicted frames expires with it.
class XFeatPipeline {
  struct Features {
    std::vector<cv::KeyPoint> points;
    cv::Mat descriptors;
  };
  struct Job {
    cv::Mat image;
    std::promise<Features> result;
  };
  using Handle = std::shared_ptr<Job>;
  fast_livo2::AbstractFeatureDetector &detector_;
  const int width_, height_;
  const double scale_;
  std::mutex mutex_;
  std::condition_variable available_;
  bool stopping_ = false;
  std::deque<std::weak_ptr<Job>> pending_;
  std::map<double,Handle> slots_;
  Handle selected_;
  std::thread worker_;

  void extract() {
    while (true) {
      Handle job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        available_.wait(lock,[this]{ return stopping_ || !pending_.empty(); });
        if (stopping_) return;
        job = pending_.front().lock();
        pending_.pop_front();
      }
      if (!job) continue;
      try {
        auto img = job->image;
        if (img.cols != width_ || img.rows != height_)
          cv::resize(img,img,cv::Size(img.cols*scale_,img.rows*scale_),0,0,cv::INTER_LINEAR);
        Features f;
        detector_.detectAndCompute(img, f.points, f.descriptors);
        job->result.set_value(std::move(f));
      } catch (...) {
        job->result.set_exception(std::current_exception());
      }
    }
  }
public:
  explicit XFeatPipeline(VIOManager &vio)
    : detector_(*vio.feature_detector_), width_(vio.width), height_(vio.height),
      scale_(vio.image_resize_factor), worker_(&XFeatPipeline::extract,this) {}
  ~XFeatPipeline() {
    { std::lock_guard<std::mutex> lock(mutex_); stopping_=true; }
    available_.notify_one();
    worker_.join();
  }
  // submit and select are both protected by the sensor buffer mutex.
  void submit(double t, const cv::Mat &image, const std::deque<double> &times) {
    for (auto it = slots_.begin(); it!=slots_.end();) {
      if (!std::binary_search(times.begin(), times.end(), it->first)) it=slots_.erase(it);
      else ++it;
    }
    auto job=std::make_shared<Job>();
    job->image=image;
    slots_.emplace(t,job);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_.erase(std::remove_if(pending_.begin(),pending_.end(),
                    [](const auto &p){return p.expired();}), pending_.end());
      pending_.push_back(job);
    }
    available_.notify_one();
  }
  void select(double t) {
    auto it=slots_.find(t);
    if (it==slots_.end()) throw std::logic_error("lost queued XFeat frame");
    selected_=std::move(it->second);
    slots_.erase(it);
  }
  // Only the estimator consumes a result. Never wait with the buffer mutex held.
  void consume(VIOManager &vio, const cv::Mat &image) {
    auto job=std::move(selected_);
    if (!job || job->image.data!=image.data) throw std::logic_error("XFeat frame mismatch");
    auto f=job->result.get_future().get();
    vio.current_keypoints_=std::move(f.points);
    vio.current_descriptors_=std::move(f.descriptors);
  }
};
