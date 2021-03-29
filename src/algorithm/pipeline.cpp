#include "interface.hpp"

#if defined(USE_Simd)
#include "Simd/SimdLib.h"
#endif

namespace Algorithm {

class OpenCVResizePipeLine : public IPipeLine {
 public:
  explicit OpenCVResizePipeLine(const Argument& argument) {
    const auto& in_shape = argument.GetRepeatedArgument<int>("in_shape");
    height_ = in_shape[2], width_ = in_shape[3];
    keep_ratio_ = argument.GetSingleArgument<bool>("keep_ratio", false);
    align_center_ = argument.GetSingleArgument<bool>("align_center", true);
    is_bgr_ = argument.GetSingleArgument<bool>("is_bgr", true);
    padding_value_ =
        argument.GetRepeatedArgument<float>("padding_value", {0, 0, 0});
  }

  std::string Name() const override { return "OpenCVResizePipeLine"; }

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*> inputs,
           std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_src = *static_cast<const cv::Mat*>(inputs[0]);
    auto& im_dst = *static_cast<cv::Mat*>(outputs[0]);

    CHECK(!im_src.empty());
    CHECK(im_src.channels() == 3 || im_src.channels() == 1);

    if (im_src.rows == height_ && im_src.cols == width_) {
      im_src.copyTo(im_dst);
    } else {
      if (keep_ratio_) {
        float r = std::min(height_ / static_cast<float>(im_src.rows),
                           width_ / static_cast<float>(im_src.cols));

        int im_r_h = static_cast<int>(im_src.rows * r),
            im_r_w = static_cast<int>(im_src.cols * r);

#if defined(USE_Simd)
        im_dst = cv::Mat(im_r_h, im_r_w, im_src.type());
        SimdResizeBilinear(im_src.data, im_src.cols, im_src.rows, im_src.step,
                           im_dst.data, im_dst.cols, im_dst.rows, im_dst.step,
                           im_src.channels());
#else
        cv::resize(im_src, im_dst, cv::Size(im_r_w, im_r_h));
#endif

        int pad_h = height_ - im_r_h, pad_w = width_ - im_r_w;

        int bottom = align_center_ ? pad_h / 2 : pad_h;
        int right = align_center_ ? pad_w / 2 : pad_w;
        int top = pad_h - bottom, left = pad_w - right;

        cv::copyMakeBorder(im_dst, im_dst, top, bottom, left, right,
                           cv::BORDER_CONSTANT,
                           cv::Scalar(padding_value_[0], padding_value_[1],
                                      padding_value_[2]));
      } else {
#if defined(USE_Simd)
        im_dst = cv::Mat(height_, width_, im_src.type());
        SimdResizeBilinear(im_src.data, im_src.cols, im_src.rows, im_src.step,
                           im_dst.data, im_dst.cols, im_dst.rows, im_dst.step,
                           im_src.channels());
#else
        cv::resize(im_src, im_dst, cv::Size(width_, height_));
#endif
      }
    }

    if (!is_bgr_ && im_src.channels() == 3) {
      cv::cvtColor(im_dst, im_dst, cv::COLOR_BGR2RGB);
    }
  }

 private:
  int height_, width_;
  bool keep_ratio_, align_center_, is_bgr_;
  VecFloat padding_value_;
};

REGISTER_PIPELINE(OpenCVResizePipeLine, OpenCVResizePipeLine);

class OpenCVConvertPipeLine : public IPipeLine {
 public:
  explicit OpenCVConvertPipeLine(const Argument& argument) {}

  std::string Name() const override { return "OpenCVConvertPipeLine"; }

  int NumInput() const override { return 1; }
  int NumOutput() const override { return 1; }

  void Run(const std::vector<const void*> inputs,
           std::vector<void*> outputs) override {
    CHECK_EQ(inputs.size(), NumInput());
    CHECK_EQ(outputs.size(), NumOutput());

    const auto& im_mat = *static_cast<const cv::Mat*>(inputs[0]);
    auto* data = static_cast<float*>(outputs[0]);

    CHECK(!im_mat.empty());
    CHECK_NOTNULL(data);

    int channel = im_mat.channels(), height = im_mat.rows, width = im_mat.cols,
        spatial_dim = height * width;

    if (channel == 3) {
      auto *data_c_0 = data, *data_c_1 = data + spatial_dim,
           *data_c_2 = data + (spatial_dim << 1);
      for (int h = 0; h < height; ++h) {
        const auto* data_src = im_mat.ptr<uchar>(h);
        for (int w = 0; w < width; ++w) {
          *data_c_0++ = static_cast<float>(*data_src++);
          *data_c_1++ = static_cast<float>(*data_src++);
          *data_c_2++ = static_cast<float>(*data_src++);
        }
      }
    } else if (channel == 1) {
      for (int h = 0; h < height; ++h) {
        const auto* data_src = im_mat.ptr<uchar>(h);
        for (int w = 0; w < width; ++w) {
          *data++ = static_cast<float>(*data_src++);
        }
      }
    } else {
      LOG(FATAL) << "Unsupported input channel number: " << channel;
    }
  }
};

REGISTER_PIPELINE(OpenCVConvertPipeLine, OpenCVConvertPipeLine);

}  // namespace Algorithm
