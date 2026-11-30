// Non-gRPC build: registration still works but every call fails explicitly.
#include "annc_partition/communication/cc/transport_factory.h"
#include "tensorflow/core/lib/core/errors.h"

namespace annc {
namespace remote {

tensorflow::Status CreateGrpcTransport(
    const CallConfig& config,
    std::unique_ptr<RemoteCallTransport>* transport) {
  return CreateUnimplementedTransport(config, transport);
}

tensorflow::Status CreateUnimplementedTransport(
    const CallConfig& config,
    std::unique_ptr<RemoteCallTransport>* transport) {
  return tensorflow::errors::FailedPrecondition(
      "AnncRemoteCall was built without the gRPC transport; rebuild with "
      "ANNC_ENABLE_GRPC=ON");
}

}  // namespace remote
}  // namespace annc
