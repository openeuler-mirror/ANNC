#include "annc_partition/communication/cc/communication_runtime.h"

#include "annc_partition/communication/cc/transport_factory.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/platform/status.h"

namespace annc {
namespace remote {

CommunicationRuntime* CommunicationRuntime::Global() {
  static CommunicationRuntime* instance = new CommunicationRuntime();
  return instance;
}

tensorflow::Status CommunicationRuntime::ConfigureCall(
    const std::string& plan_sha256, const std::string& target,
    const std::string& call_id, const std::string& endpoint, int timeout_ms,
    uint64_t max_message_bytes) {
  if (plan_sha256.empty() || target.empty() || call_id.empty() ||
      endpoint.empty()) {
    return tensorflow::errors::InvalidArgument(
        "plan hash, target, call id and endpoint are required");
  }
  if (timeout_ms <= 0 || max_message_bytes == 0) {
    return tensorflow::errors::InvalidArgument(
        "timeout_ms and max_message_bytes must be positive");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!plan_sha256_.empty() && plan_sha256_ != plan_sha256) {
    return tensorflow::errors::FailedPrecondition(
        "this process already registered a different communication plan");
  }
  if (!target_.empty() && target_ != target) {
    return tensorflow::errors::FailedPrecondition(
        "this process already registered a different caller target");
  }
  if (transports_.find(call_id) != transports_.end()) {
    return tensorflow::OkStatus();
  }
  CallConfig config;
  config.plan_sha256 = plan_sha256;
  config.call_id = call_id;
  config.endpoint = endpoint;
  config.timeout_ms = timeout_ms;
  config.max_message_bytes = max_message_bytes;
  std::unique_ptr<RemoteCallTransport> transport;
  auto status = CreateGrpcTransport(config, &transport);
  if (!status.ok()) {
    return status;
  }
  plan_sha256_ = plan_sha256;
  target_ = target;
  transports_[call_id] = std::shared_ptr<RemoteCallTransport>(
      std::move(transport));
  return tensorflow::OkStatus();
}

tensorflow::Status CommunicationRuntime::Invoke(
    const std::string& plan_sha256, const RemoteCallContext& context,
    const RemoteCallSpec& spec,
    const std::vector<tensorflow::Tensor>& inputs,
    std::vector<tensorflow::Tensor>* outputs) {
  std::shared_ptr<RemoteCallTransport> transport;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (plan_sha256_.empty() || plan_sha256_ != plan_sha256) {
      return tensorflow::errors::FailedPrecondition(
          "the AnncRemoteCall plan hash is not registered in this process");
    }
    auto found = transports_.find(spec.id);
    if (found == transports_.end()) {
      return tensorflow::errors::FailedPrecondition(
          "call id ", spec.id, " is not registered in this process");
    }
    transport = found->second;
  }
  return transport->Invoke(context, spec, inputs, outputs);
}

void CommunicationRuntime::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  transports_.clear();
  plan_sha256_.clear();
  target_.clear();
}

}  // namespace remote
}  // namespace annc
