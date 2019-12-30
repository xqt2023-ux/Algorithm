#ifndef SRC_COMMON_HELPER_HPP
#define SRC_COMMON_HELPER_HPP

#include "boxes.hpp"
#include "type.hpp"

#include <opencv2/opencv.hpp>
#if CV_MAJOR_VERSION >= 4
#define CV_FOURCC cv::VideoWriter::fourcc
#define CV_CAP_PROP_FPS cv::CAP_PROP_FPS
#define CV_CAP_PROP_FRAME_WIDTH cv::CAP_PROP_FRAME_WIDTH
#define CV_CAP_PROP_FRAME_HEIGHT cv::CAP_PROP_FRAME_HEIGHT
#endif

namespace Algorithm {

namespace Helper {

void ConvertData(const cv::Mat &im_mat, float *data, const RectF &roi,
                 int channel, int height, int width, int flag = 1,
                 bool transpose = false);

const cv::Mat decode_image_buffer(const std::string &im_data);

}  // namespace Helper

}  // namespace TAD

#endif  // SRC_COMMON_HELPER_HPP
