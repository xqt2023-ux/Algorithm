#include "library_loader.hpp"

#include "log.hpp"
#include "util.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace Algorithm {

LibraryLoader::~LibraryLoader() {
  for (auto& it : libraries_) {
    CloseShared(it.second);
  }
}

std::string LibraryLoader::GetRuntimeLibraryPath() {
#if defined(_WIN32)
  return std::string();
#else
  Dl_info dl_info;
  CHECK_GT(dladdr(reinterpret_cast<void*>(GetRuntimeLibraryPath), &dl_info), 0);
  return Path(dl_info.dli_fname).parent_path().str();
#endif
}

std::string LibraryLoader::GetSharedName(const std::string& library_name) {
#if defined(_WIN32)
  return library_name + ".dll";
#elif defined(__APPLE__)
  return "lib" + library_name + ".dylib";
#else
  return "lib" + library_name + ".so";
#endif
}

void* LibraryLoader::LoadShared(const std::string& library_path) {
#if defined(_WIN32)
  std::wstring library_path_w(library_path.begin(), library_path.end());
  auto* library = LoadLibraryW(library_path_w.c_str());
  LOG_IF(WARNING, library == nullptr) << "Can not load library " << library_path;
#else
  auto* library = dlopen(library_path.c_str(), RTLD_LAZY);
  LOG_IF(WARNING, library == nullptr)
      << "Can not load library " << library_path << ": " << dlerror();
#endif
  return library;
}

void LibraryLoader::CloseShared(void* library) {
#if defined(_WIN32)
  CHECK(FreeLibrary(static_cast<HMODULE>(library)));
#else
  CHECK_EQ(dlclose(library), 0);
#endif
}

void* LibraryLoader::GetSymbol(void* library, const std::string& symbol_name) {
#if defined(_WIN32)
  auto* symbol = reinterpret_cast<void*>(
      GetProcAddress(static_cast<HMODULE>(library), static_cast<LPCSTR>(symbol_name.c_str())));
  LOG_IF(WARNING, symbol == nullptr) << "Can not get symbol " << symbol_name;
#else
  auto* symbol = dlsym(library, symbol_name.c_str());
  LOG_IF(WARNING, symbol == nullptr) << "Can not get symbol " << symbol_name << ": " << dlerror();
#endif
  return symbol;
}

bool LibraryLoader::Load(const std::string& library_path) {
  if (libraries_.count(library_path) == 0) {
    auto* library = LoadShared(library_path);
    if (library != nullptr) {
      libraries_.insert({library_path, library});
    } else {
      return false;
    }
  }
  return true;
}

}  // namespace Algorithm
