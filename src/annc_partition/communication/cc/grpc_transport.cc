// gRPC v1 transport: Tensor -> TensorProto -> wire -> Tensor.
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "annc_partition/communication/cc/transport_factory.h"
#include "annc_remote.grpc.pb.h"
#include "grpcpp/grpcpp.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/platform/status.h"

namespace annc {
namespace remote {
namespace {

constexpr int kProtocolVersion = 1;

tensorflow::Status MapGrpcStatus(const grpc::Status& status) {
  switch (status.error_code()) {
    case grpc::StatusCode::INVALID_ARGUMENT:
      return tensorflow::errors::InvalidArgument(status.error_message());
    case grpc::StatusCode::DEADLINE_EXCEEDED:
      return tensorflow::errors::DeadlineExceeded(status.error_message());
    case grpc::StatusCode::UNAVAILABLE:
      return tensorflow::errors::Unavailable(status.error_message());
    case grpc::StatusCode::RESOURCE_EXHAUSTED:
      return tensorflow::errors::ResourceExhausted(status.error_message());
    case grpc::StatusCode::FAILED_PRECONDITION:
      return tensorflow::errors::FailedPrecondition(status.error_message());
    case grpc::StatusCode::UNIMPLEMENTED:
      return tensorflow::errors::Unimplemented(status.error_message());
    default:
      return tensorflow::errors::Internal(status.error_message());
  }
}

bool ShapeCompatible(const tensorflow::TensorShape& actual,
                     const RemoteTensorSpec& expected) {
  if (expected.unknown_rank) {
    return true;
  }
  if (actual.dims() != static_cast<int>(expected.shape.size())) {
    return false;
  }
  for (int dim = 0; dim < actual.dims(); ++dim) {
    int64_t required = expected.shape[dim];
    if (required >= 0 && required != actual.dim_size(dim)) {
      return false;
    }
  }
  return true;
}

class GrpcTransport : public RemoteCallTransport {
 public:
  explicit GrpcTransport(const CallConfig& config) : config_(config) {}

  tensorflow::Status Connect() {
    grpc::ChannelArguments arguments;
    arguments.SetMaxReceiveMessageSize(
        static_cast<int>(config_.max_message_bytes));
    arguments.SetMaxSendMessageSize(static_cast<int>(config_.max_message_bytes));
    channel_ = grpc::CreateCustomChannel(
        config_.endpoint, grpc::InsecureChannelCredentials(), arguments);
    if (channel_ == nullptr) {
      return tensorflow::errors::Unavailable(
          "cannot create a gRPC channel for ", config_.endpoint);
    }
    stub_ = v1::RemoteExecution::NewStub(channel_);
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() +
                         std::chrono::milliseconds(config_.timeout_ms));
    v1::GetCapabilitiesRequest request;
    request.set_protocol_version(kProtocolVersion);
    request.set_communication_plan_sha256(config_.plan_sha256);
    v1::GetCapabilitiesResponse response;
    auto status = stub_->GetCapabilities(&context, request, &response);
    if (!status.ok()) {
      return MapGrpcStatus(status);
    }
    if (response.protocol_version() != kProtocolVersion) {
      return tensorflow::errors::FailedPrecondition(
          "callee protocol_version ", response.protocol_version(),
          " is not ", kProtocolVersion);
    }
    if (response.communication_plan_sha256() != config_.plan_sha256) {
      return tensorflow::errors::FailedPrecondition(
          "callee communication plan hash differs from the caller");
    }
    bool found = false;
    for (const auto& call_id : response.call_ids()) {
      if (call_id == config_.call_id) {
        found = true;
        break;
      }
    }
    if (!found) {
      return tensorflow::errors::FailedPrecondition(
          "callee does not expose call id ", config_.call_id);
    }
    if (!response.real_remote()) {
      return tensorflow::errors::FailedPrecondition(
          "callee does not report a real remote backend");
    }
    capabilities_.dtypes.assign(response.dtypes().begin(),
                                response.dtypes().end());
    capabilities_.supports_unknown_shape = response.supports_unknown_shape();
    capabilities_.supports_cancel = response.supports_cancel();
    capabilities_.max_message_bytes = response.max_message_bytes();
    capabilities_.real_remote = response.real_remote();
    return tensorflow::OkStatus();
  }

  tensorflow::Status Invoke(
      const RemoteCallContext& call_context, const RemoteCallSpec& spec,
      const std::vector<tensorflow::Tensor>& inputs,
      std::vector<tensorflow::Tensor>* outputs) override {
    if (stub_ == nullptr) {
      return tensorflow::errors::FailedPrecondition(
          "gRPC transport is not connected");
    }
    if (inputs.size() != spec.inputs.size()) {
      return tensorflow::errors::InvalidArgument(
          "transport received ", inputs.size(), " inputs, contract expects ",
          spec.inputs.size());
    }
    v1::InvokeRequest request;
    request.set_protocol_version(kProtocolVersion);
    request.set_communication_plan_sha256(config_.plan_sha256);
    request.set_call_id(spec.id);
    request.set_request_id(call_context.request_id);
    for (size_t index = 0; index < inputs.size(); ++index) {
      auto* item = request.add_inputs();
      item->set_name(spec.inputs[index].name);
      inputs[index].AsProtoTensorContent(item->mutable_tensor());
    }
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() +
                         std::chrono::milliseconds(config_.timeout_ms));
    v1::InvokeResponse response;
    auto status = stub_->Invoke(&context, request, &response);
    if (!status.ok()) {
      return MapGrpcStatus(status);
    }
    if (response.protocol_version() != kProtocolVersion) {
      return tensorflow::errors::FailedPrecondition(
          "response protocol_version mismatch");
    }
    if (response.communication_plan_sha256() != config_.plan_sha256) {
      return tensorflow::errors::FailedPrecondition(
          "response plan hash mismatch");
    }
    if (response.call_id() != spec.id ||
        response.request_id() != call_context.request_id) {
      return tensorflow::errors::Internal(
          "response identity does not match the request");
    }
    if (static_cast<size_t>(response.outputs().size()) !=
        spec.outputs.size()) {
      return tensorflow::errors::Internal(
          "response has ", response.outputs().size(), " outputs, contract has ",
          spec.outputs.size());
    }
    std::vector<tensorflow::Tensor> result;
    result.reserve(spec.outputs.size());
    for (size_t index = 0; index < spec.outputs.size(); ++index) {
      const auto& item = response.outputs(static_cast<int>(index));
      if (item.name() != spec.outputs[index].name) {
        return tensorflow::errors::Internal(
            "output ", index, " name ", item.name(), " differs from contract ",
            spec.outputs[index].name);
      }
      tensorflow::Tensor tensor;
      if (!tensor.FromProto(item.tensor())) {
        return tensorflow::errors::InvalidArgument(
            "output ", index, " TensorProto cannot be decoded");
      }
      if (tensorflow::DataTypeString(tensor.dtype()) !=
          spec.outputs[index].dtype) {
        return tensorflow::errors::Internal(
            "output ", index, " dtype differs from the contract");
      }
      if (!ShapeCompatible(tensor.shape(), spec.outputs[index])) {
        return tensorflow::errors::Internal(
            "output ", index, " shape is incompatible with the contract");
      }
      result.push_back(std::move(tensor));
    }
    *outputs = std::move(result);
    return tensorflow::OkStatus();
  }

  TransportCapabilities capabilities() const override {
    return capabilities_;
  }

 private:
  CallConfig config_;
  std::shared_ptr<grpc::Channel> channel_;
  std::unique_ptr<v1::RemoteExecution::Stub> stub_;
  TransportCapabilities capabilities_;
};

}  // namespace

tensorflow::Status CreateGrpcTransport(
    const CallConfig& config,
    std::unique_ptr<RemoteCallTransport>* transport) {
  auto instance = std::make_unique<GrpcTransport>(config);
  auto status = instance->Connect();
  if (!status.ok()) {
    return status;
  }
  *transport = std::move(instance);
  return tensorflow::OkStatus();
}

tensorflow::Status CreateUnimplementedTransport(
    const CallConfig& config,
    std::unique_ptr<RemoteCallTransport>* transport) {
  return tensorflow::errors::Unimplemented(
      "no non-gRPC transport is registered in schema v1");
}

}  // namespace remote
}  // namespace annc
