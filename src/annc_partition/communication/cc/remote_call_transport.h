// Transport SPI: TensorFlow tensors in, TensorFlow tensors out.
#ifndef ANNC_PARTITION_COMMUNICATION_CC_REMOTE_CALL_TRANSPORT_H_
#define ANNC_PARTITION_COMMUNICATION_CC_REMOTE_CALL_TRANSPORT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/lib/core/status.h"

namespace annc {
namespace remote {

struct RemoteTensorSpec {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  bool unknown_rank = false;
};

struct RemoteCallSpec {
  std::string id;
  std::vector<RemoteTensorSpec> inputs;
  std::vector<RemoteTensorSpec> outputs;
};

struct RemoteCallContext {
  std::string request_id;
  int64_t deadline_unix_nanos = 0;
};

struct TransportCapabilities {
  int protocol_version = 1;
  std::vector<std::string> dtypes;
  bool supports_unknown_shape = true;
  bool supports_cancel = false;
  uint64_t max_message_bytes = 0;
  bool real_remote = false;
};

struct CallConfig {
  std::string plan_sha256;
  std::string call_id;
  std::string endpoint;
  int timeout_ms = 5000;
  uint64_t max_message_bytes = 67108864;
};

class RemoteCallTransport {
 public:
  virtual ~RemoteCallTransport() = default;

  virtual tensorflow::Status Invoke(
      const RemoteCallContext& context, const RemoteCallSpec& spec,
      const std::vector<tensorflow::Tensor>& inputs,
      std::vector<tensorflow::Tensor>* outputs) = 0;

  virtual TransportCapabilities capabilities() const = 0;
};

}  // namespace remote
}  // namespace annc

#endif  // ANNC_PARTITION_COMMUNICATION_CC_REMOTE_CALL_TRANSPORT_H_
