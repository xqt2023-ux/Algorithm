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
#if GOOGLE_PROTOBUF_VERSION >= 3006000
  coded_input->SetTotalBytesLimit(std::numeric_limits<int>::max());
#else
  coded_input->SetTotalBytesLimit(std::numeric_limits<int>::max(), -1);
#endif
  return proto->ParseFromCodedStream(coded_input.get()) &&
         coded_input->ConsumedEntireMessage();
}

bool ReadProtoFromArray(const void* proto_data, int proto_size,
                        Message* proto) {
  auto coded_input = std::make_shared<CodedInputStream>(
      static_cast<const std::uint8_t*>(proto_data), proto_size);
#if GOOGLE_PROTOBUF_VERSION >= 3006000
  coded_input->SetTotalBytesLimit(std::numeric_limits<int>::max());
#else
  coded_input->SetTotalBytesLimit(std::numeric_limits<int>::max(), -1);
#endif
  return proto->ParseFromCodedStream(coded_input.get()) &&
         coded_input->ConsumedEntireMessage();
}

bool WriteProtoToArray(const Message& proto, void* proto_data) {
#if GOOGLE_PROTOBUF_VERSION >= 3001000
  return proto.SerializeToArray(proto_data,
                                static_cast<int>(proto.ByteSizeLong()));
#else
  return proto.SerializeToArray(proto_data, proto.ByteSize());
#endif
}

}  // namespace IO

}  // namespace Algorithm
