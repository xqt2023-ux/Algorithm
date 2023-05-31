#ifndef SRC_ALGORITHM_MAP_DENSITY_HPP_
#define SRC_ALGORITHM_MAP_DENSITY_HPP_

#include "module.hpp"

namespace Algorithm {

class MapDensity final : public IMapMethod {
 public:
  MapDensity(const tron::MetaNetParam& meta_net_param, const Argument& argument);

  VecString GetNetworkInputNames() const override { return {in_str_}; }

  VecString GetNetworkInputTypes() const override { return {in_type_}; }

  VecString GetNetworkInputFormats() const override { return {in_format_}; }

  std::vector<VecInt> GetNetworkInputShapes() const override { return {in_shape_}; }

 private:
  iexchange_sp ForwardProcess(const iexchange_sp& exchange) override;
  iexchange_sp PostProcess(const iexchange_sp& exchange) override;

  Shadow::Network net_;
  VecInt in_shape_;
  std::string in_str_, in_type_, in_format_, out_str_;
  bool is_bgr_;
};

}  // namespace Algorithm

#endif  // SRC_ALGORITHM_MAP_DENSITY_HPP_
