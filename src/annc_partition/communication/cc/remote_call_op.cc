// AnncRemoteCall: one synchronous remote invocation inside a TF graph.
#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

#include "annc_partition/communication/cc/communication_runtime.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/partial_tensor_shape.h"
#include "tensorflow/core/framework/shape_inference.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/platform/status.h"

namespace annc {
namespace remote {
namespace {

RemoteTensorSpec TensorSpec(const std::string& name, tensorflow::DataType dtype,
                            const tensorflow::PartialTensorShape& shape) {
  RemoteTensorSpec spec;
  spec.name = name;
  spec.dtype = tensorflow::DataTypeString(dtype);
  spec.unknown_rank = shape.dims() < 0;
  if (!spec.unknown_rank) {
    for (int dim = 0; dim < shape.dims(); ++dim) {
      spec.shape.push_back(shape.dim_size(dim));
    }
  }
  return spec;
}

bool ShapeCompatible(const tensorflow::TensorShape& actual,
                     const tensorflow::PartialTensorShape& expected) {
  if (expected.dims() < 0) {
    return true;
  }
  if (actual.dims() != expected.dims()) {
    return false;
  }
  for (int dim = 0; dim < actual.dims(); ++dim) {
    if (expected.dim_size(dim) >= 0 &&
        expected.dim_size(dim) != actual.dim_size(dim)) {
      return false;
    }
  }
  return true;
}

std::string NextRequestId(const std::string& call_id) {
  static std::atomic<uint64_t> counter{0};
  return call_id + "-" + std::to_string(counter.fetch_add(1));
}

}  // namespace

REGISTER_OP("AnncRemoteCall")
    .Input("inputs: Tinputs")
    .Output("outputs: Toutputs")
    .Attr("call_id: string")
    .Attr("communication_plan_sha256: string")
    .Attr("Tinputs: list(type) >= 0")
    .Attr("Toutputs: list(type) >= 0")
    .Attr("output_shapes: list(shape)")
    .SetIsStateful()
    .SetShapeFn([](tensorflow::shape_inference::InferenceContext* c) {
      std::vector<tensorflow::PartialTensorShape> shapes;
      TF_RETURN_IF_ERROR(c->GetAttr("output_shapes", &shapes));
      if (shapes.size() != static_cast<size_t>(c->num_outputs())) {
        return tensorflow::errors::InvalidArgument(
            "output_shapes has ", shapes.size(), " entries but the op has ",
            c->num_outputs(), " outputs");
      }
      for (int index = 0; index < c->num_outputs(); ++index) {
        const auto& shape = shapes[index];
        if (shape.dims() < 0) {
          c->set_output(index, c->UnknownShape());
          continue;
        }
        std::vector<tensorflow::shape_inference::DimensionHandle> dims;
        dims.reserve(shape.dims());
        for (int dim = 0; dim < shape.dims(); ++dim) {
          dims.push_back(shape.dim_size(dim) < 0
                             ? c->UnknownDim()
                             : c->MakeDim(shape.dim_size(dim)));
        }
        c->set_output(index, c->MakeShape(dims));
      }
      return tensorflow::OkStatus();
    });

class AnncRemoteCallOp : public tensorflow::OpKernel {
 public:
  explicit AnncRemoteCallOp(tensorflow::OpKernelConstruction* context)
      : tensorflow::OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("call_id", &call_id_));
    OP_REQUIRES_OK(context, context->GetAttr("communication_plan_sha256",
                                             &plan_sha256_));
    OP_REQUIRES_OK(context, context->GetAttr("Tinputs", &input_types_));
    OP_REQUIRES_OK(context, context->GetAttr("Toutputs", &output_types_));
    OP_REQUIRES_OK(context, context->GetAttr("output_shapes", &output_shapes_));
    OP_REQUIRES(context,
                output_types_.size() ==
                    static_cast<size_t>(context->num_outputs()),
                tensorflow::errors::InvalidArgument(
                    "Toutputs and the declared outputs disagree"));
    OP_REQUIRES(context,
                output_shapes_.size() == output_types_.size(),
                tensorflow::errors::InvalidArgument(
                    "output_shapes and Toutputs disagree"));
  }

  void Compute(tensorflow::OpKernelContext* context) override {
    OP_REQUIRES(context,
                static_cast<size_t>(context->num_inputs()) ==
                    input_types_.size(),
                tensorflow::errors::InvalidArgument(
                    "input count differs from Tinputs"));
    std::vector<tensorflow::Tensor> inputs;
    inputs.reserve(input_types_.size());
    RemoteCallSpec spec;
    spec.id = call_id_;
    for (int index = 0; index < context->num_inputs(); ++index) {
      const tensorflow::Tensor& tensor = context->input(index);
      OP_REQUIRES(context, tensor.dtype() == input_types_[index],
                  tensorflow::errors::InvalidArgument(
                      "input ", index, " dtype ", tensor.dtype(),
                      " differs from Tinputs"));
      char name[32];
      snprintf(name, sizeof(name), "input_%04d", index);
      RemoteTensorSpec item;
      item.name = name;
      item.dtype = tensorflow::DataTypeString(tensor.dtype());
      item.unknown_rank = false;
      for (int dim = 0; dim < tensor.dims(); ++dim) {
        item.shape.push_back(tensor.dim_size(dim));
      }
      spec.inputs.push_back(std::move(item));
      inputs.push_back(tensor);
    }
    for (size_t index = 0; index < output_types_.size(); ++index) {
      char name[32];
      snprintf(name, sizeof(name), "output_%04d", index);
      spec.outputs.push_back(
          TensorSpec(name, output_types_[index], output_shapes_[index]));
    }
    RemoteCallContext call_context;
    call_context.request_id = NextRequestId(call_id_);
    std::vector<tensorflow::Tensor> outputs;
    auto status = CommunicationRuntime::Global()->Invoke(
        plan_sha256_, call_context, spec, inputs, &outputs);
    OP_REQUIRES_OK(context, status);
    OP_REQUIRES(context, outputs.size() == output_types_.size(),
                tensorflow::errors::Internal(
                    "transport returned ", outputs.size(), " outputs, expected ",
                    output_types_.size()));
    for (size_t index = 0; index < outputs.size(); ++index) {
      OP_REQUIRES(context, outputs[index].dtype() == output_types_[index],
                  tensorflow::errors::Internal(
                      "output ", index, " dtype ", outputs[index].dtype(),
                      " differs from Toutputs"));
      OP_REQUIRES(context,
                  ShapeCompatible(outputs[index].shape(),
                                  output_shapes_[index]),
                  tensorflow::errors::Internal(
                      "output ", index, " shape is incompatible with the plan"));
    }
    for (size_t index = 0; index < outputs.size(); ++index) {
      context->set_output(index, outputs[index]);
    }
  }

 private:
  std::string call_id_;
  std::string plan_sha256_;
  std::vector<tensorflow::DataType> input_types_;
  std::vector<tensorflow::DataType> output_types_;
  std::vector<tensorflow::PartialTensorShape> output_shapes_;
};

REGISTER_KERNEL_BUILDER(
    Name("AnncRemoteCall").Device(tensorflow::DEVICE_CPU),
    AnncRemoteCallOp);

}  // namespace remote
}  // namespace annc
