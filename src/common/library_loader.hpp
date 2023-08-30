#ifndef SRC_COMMON_LIBRARY_LOADER_HPP_
#define SRC_COMMON_LIBRARY_LOADER_HPP_

#include <map>
#include <string>

namespace Algorithm {

class LibraryLoader {
 public:
  ~LibraryLoader();

  static std::string GetRuntimeLibraryPath();

  static std::string GetSharedName(const std::string& library_name);

  static void* LoadShared(const std::string& library_path);

  static void CloseShared(void* library);

  static void* GetSymbol(void* library, const std::string& symbol_name);

  bool Load(const std::string& library_path);

 private:
  std::map<std::string, void*> libraries_;
};

}  // namespace Algorithm

#endif  // SRC_COMMON_LIBRARY_LOADER_HPP_
