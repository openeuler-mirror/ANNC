// Process-wide registry: plan hash -> call id -> transport instance.
#ifndef ANNC_PARTITION_COMMUNICATION_CC_COMMUNICATION_RUNTIME_H_
#define ANNC_PARTITION_COMMUNICATION_CC_COMMUNICATION_RUNTIME_H_

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "annc_partition/communication/cc/remote_call_transport.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/lib/core/status.h"

namespace annc {
namespace remote {

class CommunicationRuntime {
 public:
  static CommunicationRuntime* Global();

  tensorflow::Status ConfigureCall(const std::string& plan_sha256,
                                   const std::string& target,
                                   const std::string& call_id,
                                   const std::string& endpoint, int timeout_ms,
                                   uint64_t max_message_bytes);

  tensorflow::Status Invoke(const std::string& plan_sha256,
                            const RemoteCallContext& context,
                            const RemoteCallSpec& spec,
                            const std::vector<tensorflow::Tensor>& inputs,
                            std::vector<tensorflow::Tensor>* outputs);

  void Reset();

 private:
  CommunicationRuntime() = default;

  std::mutex mutex_;
  std::string plan_sha256_;
  std::string target_;
  std::map<std::string, std::shared_ptr<RemoteCallTransport>> transports_;
};

}  // namespace remote
}  // namespace annc

#endif  // ANNC_PARTITION_COMMUNICATION_CC_COMMUNICATION_RUNTIME_H_
