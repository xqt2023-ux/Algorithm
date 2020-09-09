#include "io.hpp"

#include "log.hpp"

#include <fstream>
#include <memory>

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>

namespace Algorithm {

namespace IO {

using google::protobuf::io::CodedInputStream;
using google::protobuf::io::IstreamInputStream;

bool ReadProtoFromBinaryFile(const std::string& proto_file, Message* proto) {
  std::ifstream ifs(proto_file, std::ios::binary);
  CHECK(ifs.is_open()) << "File not found: " << proto_file;
  auto istream_input = std::make_shared<IstreamInputStream>(&ifs);
  auto coded_input = std::make_shared<CodedInputStream>(istream_input.get());
  coded_input->SetTotalBytesLimit(INT_MAX, 1073741824);
  return proto->ParseFromCodedStream(coded_input.get()) &&
         coded_input->ConsumedEntireMessage();
}

bool ReadProtoFromArray(const void* proto_data, int proto_size,
                        Message* proto) {
  auto coded_input = std::make_shared<CodedInputStream>(
      static_cast<const uint8_t*>(proto_data), proto_size);
  coded_input->SetTotalBytesLimit(INT_MAX, 1073741824);
  return proto->ParseFromCodedStream(coded_input.get()) &&
         coded_input->ConsumedEntireMessage();
}

}  // namespace IO

}  // namespace Algorithm
