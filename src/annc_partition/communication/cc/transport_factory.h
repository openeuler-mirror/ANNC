// Factory boundary so the no-gRPC build keeps the same op and runtime.
#ifndef ANNC_PARTITION_COMMUNICATION_CC_TRANSPORT_FACTORY_H_
#define ANNC_PARTITION_COMMUNICATION_CC_TRANSPORT_FACTORY_H_

#include <memory>

#include "annc_partition/communication/cc/remote_call_transport.h"

namespace annc {
namespace remote {

tensorflow::Status CreateGrpcTransport(
    const CallConfig& config,
    std::unique_ptr<RemoteCallTransport>* transport);

tensorflow::Status CreateUnimplementedTransport(
    const CallConfig& config,
    std::unique_ptr<RemoteCallTransport>* transport);

}  // namespace remote
}  // namespace annc

#endif  // ANNC_PARTITION_COMMUNICATION_CC_TRANSPORT_FACTORY_H_
