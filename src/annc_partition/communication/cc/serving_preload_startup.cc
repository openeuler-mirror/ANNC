// Serving-only startup hook for the ABI=0 preload library.
//
// TF Serving has no --custom_op_library flag and no public startup hook. The
// operator library is loaded with LD_PRELOAD; this wrapper runs after the
// executable's constructors and before tensorflow_model_server's main, which is
// the earliest safe point for gRPC/TF registration. It registers one call and
// completes GetCapabilities before Serving imports the model.
//
// Compiled only for the Serving preload build (ANNC_SERVING_PRELOAD=1); the
// normal TF 2.20 operator library does not contain this file.

#ifndef ANNC_SERVING_PRELOAD
#error "serving_preload_startup.cc is only for the Serving preload build"
#endif

#include <dlfcn.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

extern "C" int AnncRemoteConfigureCall(const char* plan_sha256,
                                       const char* target,
                                       const char* call_id,
                                       const char* endpoint, int timeout_ms,
                                       unsigned long long max_message_bytes,
                                       char** error);

namespace {

std::string Env(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

using MainFn = int (*)(int, char**, char**);
MainFn g_real_main = nullptr;

void RegisterServingCall() {
  if (Env("ANNC_SERVING_BOOTSTRAP") != "1") {
    return;
  }
  const std::string plan_sha256 = Env("ANNC_SERVING_PLAN_SHA256");
  const std::string target = Env("ANNC_SERVING_TARGET");
  const std::string call_id = Env("ANNC_SERVING_CALL_ID");
  const std::string endpoint = Env("ANNC_SERVING_ENDPOINT");
  const std::string timeout_text = Env("ANNC_SERVING_TIMEOUT_MS");
  const std::string limit_text = Env("ANNC_SERVING_MAX_MESSAGE_BYTES");
  const int timeout_ms =
      timeout_text.empty() ? 5000 : std::atoi(timeout_text.c_str());
  const unsigned long long max_message_bytes =
      limit_text.empty() ? 67108864ULL
                         : std::strtoull(limit_text.c_str(), nullptr, 10);
  char* error = nullptr;
  const int status = AnncRemoteConfigureCall(
      plan_sha256.c_str(), target.c_str(), call_id.c_str(), endpoint.c_str(),
      timeout_ms, max_message_bytes, &error);
  if (status != 0) {
    std::fprintf(stderr, "[annc] serving bootstrap failed: %s\n",
                 error == nullptr ? "unknown error" : error);
    _exit(2);
  }
  std::fprintf(stderr, "[annc] serving bootstrap registered call %s -> %s\n",
               call_id.c_str(), endpoint.c_str());
}

int WrappedMain(int argc, char** argv, char** envp) {
  RegisterServingCall();
  return g_real_main(argc, argv, envp);
}

using LibcStartMain = int (*)(MainFn, int, char**, void (*)(), void (*)(),
                              void (*)(), void*);

}  // namespace

extern "C" int __libc_start_main(MainFn main, int argc, char** ubp_av,
                                 void (*init)(void), void (*fini)(void),
                                 void (*rtld_fini)(void), void* stack_end) {
  g_real_main = main;
  static LibcStartMain real = nullptr;
  if (real == nullptr) {
    real = reinterpret_cast<LibcStartMain>(
        dlsym(RTLD_NEXT, "__libc_start_main"));
  }
  if (real == nullptr) {
    std::fprintf(stderr, "[annc] cannot resolve __libc_start_main\n");
    return 127;
  }
  return real(WrappedMain, argc, ubp_av, init, fini, rtld_fini, stack_end);
}
