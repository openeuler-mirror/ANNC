# AnncRemoteCall C++ operator

One stateful TF op, one transport SPI and a gRPC transport. Endpoints and
credentials stay outside the op and the model; the caller registers each call
through `AnncRemoteConfigureCall` before importing the SavedModel.

Build, ABI, `protoc` and caller contract details: [cc module](../../../../docs/modules/communication/cc.md).
Caller/callee deployment: [deployment guide](../../../../docs/guides/deployment.md).
