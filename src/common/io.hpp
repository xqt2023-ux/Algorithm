#ifndef SRC_COMMON_IO_HPP_
#define SRC_COMMON_IO_HPP_

#include <google/protobuf/message.h>

namespace Algorithm {

namespace IO {

using google::protobuf::Message;

bool ReadProtoFromBinaryFile(const std::string& proto_file, Message* proto);

bool ReadProtoFromArray(const void* proto_data, int proto_size, Message* proto);

bool WriteProtoToArray(const Message& proto, void* proto_data);

}  // namespace IO

}  // namespace Algorithm

#endif  // SRC_COMMON_IO_HPP_
