#include "general.hpp"

namespace Algorithm {

class DetectYOLOV3 final : public DetectGeneral {
 public:
  DetectYOLOV3(const tron::MetaNetParam& meta_net_param, const Argument& argument)
      : DetectGeneral(meta_net_param, argument) {
    output_min_max_box_ = true;
  }

 private:
  void CustomAmendBoxes(std::vector<VecBoxF>* Gboxes) const override {
    for (auto& boxes : *Gboxes) {
      for (auto& box : boxes) {
        float loc_0 = box.xmin, loc_1 = box.ymin, loc_2 = box.xmax, loc_3 = box.ymax;
        box.xmin = loc_0 * in_w_ - loc_2 / 2;
        box.ymin = loc_1 * in_h_ - loc_3 / 2;
        box.xmax = loc_0 * in_w_ + loc_2 / 2;
        box.ymax = loc_1 * in_h_ + loc_3 / 2;
      }
    }
  }
};

REGISTER_DETECT_METHOD(yolov3, DetectYOLOV3);

}  // namespace Algorithm
