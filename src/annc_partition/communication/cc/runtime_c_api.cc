// Stable C entry points used by the Python caller container.
#include <cstdint>
#include <string>

#include "annc_partition/communication/cc/communication_runtime.h"

namespace {
thread_local std::string g_last_error;
}  // namespace

extern "C" {

// Registers one call. Returns 0 on success; on failure writes a message to
// *error and returns 1. The message stays valid until the next call on this
// thread.
int AnncRemoteConfigureCall(const char* plan_sha256, const char* target,
                            const char* call_id, const char* endpoint,
                            int timeout_ms, unsigned long long max_message_bytes,
                            char** error) {
  if (plan_sha256 == nullptr || target == nullptr || call_id == nullptr ||
      endpoint == nullptr) {
    g_last_error = "null configuration argument";
    if (error != nullptr) {
      *error = const_cast<char*>(g_last_error.c_str());
    }
    return 1;
  }
  auto status = annc::remote::CommunicationRuntime::Global()->ConfigureCall(
      plan_sha256, target, call_id, endpoint, timeout_ms, max_message_bytes);
  if (!status.ok()) {
    g_last_error = std::string(status.message());
    if (error != nullptr) {
      *error = const_cast<char*>(g_last_error.c_str());
    }
    return 1;
  }
  if (error != nullptr) {
    *error = nullptr;
  }
  return 0;
}

void AnncRemoteReset(void) {
  annc::remote::CommunicationRuntime::Global()->Reset();
}

}  // extern "C"
