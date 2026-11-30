// Compatibility shim for loading the operator into the local TF Serving 2.15
// binary. That binary does not export gRPC's out-of-line Timepoint2Timespec
// helper even though the preload library calls ClientContext::set_deadline.
// This file is compiled only for the Serving preload build; the normal
// operator build links gRPC and must not duplicate these definitions.

#ifndef ANNC_SERVING_PRELOAD
#error "serving_preload_compat.cc is only for the Serving preload build"
#endif

#include <chrono>
#include <cstdint>

#include <grpc/support/time.h>
#include <grpcpp/support/time.h>

namespace grpc {
namespace {

gpr_timespec Convert(
    std::chrono::system_clock::duration deadline,
    bool at_max) {
  using std::chrono::duration_cast;
  using std::chrono::nanoseconds;
  using std::chrono::seconds;
  seconds secs = duration_cast<seconds>(deadline);
  if (at_max ||
      secs.count() >= gpr_inf_future(GPR_CLOCK_REALTIME).tv_sec ||
      secs.count() < 0) {
    return gpr_inf_future(GPR_CLOCK_REALTIME);
  }
  nanoseconds nsecs = duration_cast<nanoseconds>(deadline - secs);
  gpr_timespec result;
  result.tv_sec = static_cast<int64_t>(secs.count());
  result.tv_nsec = static_cast<int32_t>(nsecs.count());
  result.clock_type = GPR_CLOCK_REALTIME;
  return result;
}

}  // namespace

void Timepoint2Timespec(const std::chrono::system_clock::time_point& from,
                        gpr_timespec* to) {
  *to = Convert(
      from.time_since_epoch(),
      from == std::chrono::system_clock::time_point::max());
}

void TimepointHR2Timespec(
    const std::chrono::high_resolution_clock::time_point& from,
    gpr_timespec* to) {
  *to = Convert(
      from.time_since_epoch(),
      from == std::chrono::high_resolution_clock::time_point::max());
}

}  // namespace grpc
