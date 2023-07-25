#include "general.hpp"

namespace Algorithm {

class DetectFcos final : public DetectGeneral {
 public:
  DetectFcos(const tron::MetaNetParam& meta_net_param, const Argument& argument)
      : DetectGeneral(meta_net_param, argument) {
    output_max_score_ = false;
    output_object_score_ = true;
    output_min_max_box_ = false;
    output_normalized_box_ = false;
  }
};

REGISTER_DETECT_METHOD(fcos, DetectFcos);

}  // namespace Algorithm
