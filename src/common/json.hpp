#ifndef SCOPE_COMMON_JSON_HPP
#define SCOPE_COMMON_JSON_HPP

#include "document.h"
#include "stringbuffer.h"
#include "writer.h"

#include <vector>

#include "common/log.hpp"

namespace Algorithm {

inline rapidjson::Document get_document(const std::string &json_text) {
  rapidjson::Document document;
  if (!json_text.empty()) {
    document.Parse(json_text.c_str());
  } else {
    document.Parse("{}");
  }
  return document;
}

inline const rapidjson::Value &get_value(const rapidjson::Value &root,
                                         const std::string &name) {
  CHECK(root.HasMember(name.c_str()));
  return root[name.c_str()];
}

inline bool get_bool(const rapidjson::Value &root, const std::string &name,
                     const bool &def) {
  if (root.HasMember(name.c_str())) {
    const auto &value = root[name.c_str()];
    CHECK(value.IsBool());
    return value.GetBool();
  } else {
    return def;
  }
}

inline int get_int(const rapidjson::Value &root, const std::string &name,
                   const int &def) {
  if (root.HasMember(name.c_str())) {
    const auto &value = root[name.c_str()];
    CHECK(value.IsNumber());
    return value.GetInt();
  } else {
    return def;
  }
}

inline float get_float(const rapidjson::Value &root, const std::string &name,
                       const float &def) {
  if (root.HasMember(name.c_str())) {
    const auto &value = root[name.c_str()];
    CHECK(value.IsNumber());
    return value.GetFloat();
  } else {
    return def;
  }
}

inline std::string get_string(const rapidjson::Value &root,
                              const std::string &name, const std::string &def) {
  if (root.HasMember(name.c_str())) {
    const auto &value = root[name.c_str()];
    assert(value.IsString());
    return value.GetString();
  } else {
    return def;
  }
}

template <typename T, size_t SIZE>
inline bool try_get_array(const rapidjson::Value &root, const std::string &name, T (&out)[SIZE]) {
  if (root.HasMember(name.c_str()) && root[name.c_str()].IsArray()) {
    const auto &value = root[name.c_str()].GetArray();
    if (value.Size() >= SIZE ) {
        for(int i=0; i<SIZE; i++) {
            out[i]=(value[i].Get<T>());
        }
        return true;
    }
  }
  return false;
}

template <typename T, size_t SIZE>
inline std::vector<T> get_array(const rapidjson::Value &root, const std::string &name, T def) {
  std::vector<T> retv(SIZE, def);
  if (root.HasMember(name.c_str()) && root[name.c_str()].IsArray()) {
    const auto &value = root[name.c_str()].GetArray();
    if (value.Size() >= SIZE ) {
        for(int i=0; i<SIZE; i++) {
            retv[i]=(value[i].Get<T>());
        }
    }
  }
  return retv;
}

template <typename T>
inline std::vector<T> get_array(const rapidjson::Value &root, const std::string &name) {
  std::vector<T> retv;
  if (root.HasMember(name.c_str()) && root[name.c_str()].IsArray()) {
    const auto &value = root[name.c_str()].GetArray();
    for(int i=0; i<value.Size(); i++) {
      retv.push_back(value[i].Get<T>());
    }
  }
  return retv;
}

}  // namespace TAD

#endif  // SCOPE_COMMON_JSON_HPP
