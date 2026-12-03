#ifndef ANNC_DIALECT_ATIR_PASSES_GEMMEPILOGUESHAPEUTILS_H
#define ANNC_DIALECT_ATIR_PASSES_GEMMEPILOGUESHAPEUTILS_H

#include <cstddef>
#include <cstdint>

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace atir {
namespace gemm_epilogue {

// Shape-only scaffolding ops produced by shape legalization; a chain value
// may be co-referenced by these without breaking the single-value contract.
inline bool isShapeScaffold(mlir::Operation *op) {
  return mlir::isa<mlir::shape::ShapeOfOp, mlir::shape::BroadcastOp,
                   mlir::shape::ConstShapeOp, mlir::shape::ConcatOp,
                   mlir::shape::SplitAtOp, mlir::shape::ToExtentTensorOp,
                   mlir::arith::IndexCastOp, mlir::tensor::FromElementsOp,
                   mlir::tensor::DimOp>(op);
}

// The single non-scaffold user of a value, or nullptr when there is none or
// more than one.
inline mlir::Operation *singleRealUser(mlir::Value value) {
  mlir::Operation *found = nullptr;
  for (mlir::Operation *user : value.getUsers()) {
    if (isShapeScaffold(user)) continue;
    if (found) return nullptr;
    found = user;
  }
  return found;
}

inline bool hasSameRuntimeShape(mlir::Value value, mlir::Value original) {
  if (value == original) return true;
  if (auto logistic =
          value.getDefiningOp<mlir::stablehlo::LogisticOp>())
    return logistic.getOperand() == original;
  if (auto logistic =
          original.getDefiningOp<mlir::stablehlo::LogisticOp>())
    return logistic.getOperand() == value;
  return false;
}

// A constant shape participates in shape.broadcast without expanding the
// original tensor when every non-one extent matches a static original extent.
inline bool isNonExpandingConstShape(mlir::Value shapeValue,
                                     mlir::RankedTensorType originalType) {
  auto constant =
      shapeValue.getDefiningOp<mlir::shape::ConstShapeOp>();
  if (!constant) return false;
  auto extents = constant.getShape().getValues<llvm::APInt>();
  size_t rank = constant.getShape().size();
  if (rank > static_cast<size_t>(originalType.getRank())) return false;
  size_t offset = originalType.getRank() - rank;
  size_t index = 0;
  for (llvm::APInt extentValue : extents) {
    int64_t extent = extentValue.getSExtValue();
    size_t axis = offset + index++;
    if (extent < 0) return false;
    if (extent == 1) continue;
    if (originalType.isDynamicDim(axis) ||
        originalType.getDimSize(axis) != extent)
      return false;
  }
  return true;
}

// Proves that a shape expression denotes the runtime shape of `original`.
// This deliberately recognizes only the small shape dialect fragment emitted
// by legalization; unknown expressions are not assumed to be identities.
inline bool isProvenShapeOf(mlir::Value shapeValue, mlir::Value original,
                            unsigned depth = 0) {
  if (depth > 64) return false;
  mlir::Operation *op = shapeValue.getDefiningOp();
  if (!op) return false;
  if (mlir::isa<mlir::arith::IndexCastOp, mlir::shape::ToExtentTensorOp>(op))
    return isProvenShapeOf(op->getOperand(0), original, depth + 1);
  if (auto shapeOf = mlir::dyn_cast<mlir::shape::ShapeOfOp>(op))
    return hasSameRuntimeShape(shapeOf.getOperand(), original);
  if (auto broadcast = mlir::dyn_cast<mlir::shape::BroadcastOp>(op)) {
    auto originalType =
        mlir::dyn_cast<mlir::RankedTensorType>(original.getType());
    if (!originalType) return false;
    bool hasOriginalShape = false;
    for (mlir::Value operand : broadcast->getOperands()) {
      if (isProvenShapeOf(operand, original, depth + 1)) {
        hasOriginalShape = true;
      } else if (!isNonExpandingConstShape(operand, originalType)) {
        return false;
      }
    }
    return hasOriginalShape;
  }
  return false;
}

// The wrapped operand when `op` is an identity broadcast with an unchanged
// ranked tensor type. A dynamic broadcast additionally needs proof that its
// output_dimensions are the input's runtime shape: equal `tensor<?x...>` types
// alone do not rule out expansion from 1 to another runtime extent.
inline mlir::Value identityBroadcastSource(mlir::Operation *op) {
  mlir::Value operand;
  llvm::ArrayRef<int64_t> dims;
  mlir::Type resultType;
  if (auto broadcast =
          mlir::dyn_cast<mlir::stablehlo::BroadcastInDimOp>(op)) {
    operand = broadcast.getOperand();
    dims = broadcast.getBroadcastDimensions();
    resultType = broadcast.getType();
  } else if (auto broadcast =
                 mlir::dyn_cast<mlir::stablehlo::DynamicBroadcastInDimOp>(op)) {
    operand = broadcast.getOperand();
    dims = broadcast.getBroadcastDimensions();
    resultType = broadcast.getType();
  } else {
    return {};
  }
  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(operand.getType());
  auto outputType = mlir::dyn_cast<mlir::RankedTensorType>(resultType);
  if (!inputType || !outputType ||
      inputType.getShape() != outputType.getShape() ||
      dims.size() != static_cast<size_t>(inputType.getRank()))
    return {};
  for (int64_t axis = 0; axis < inputType.getRank(); ++axis)
    if (dims[axis] != axis) return {};
  // broadcast_in_dim has no independent runtime output shape: a dynamic
  // result extent mapped from the operand is carried from that operand.
  // dynamic_broadcast_in_dim does have one, so require explicit shape proof.
  if (auto broadcast =
          mlir::dyn_cast<mlir::stablehlo::DynamicBroadcastInDimOp>(op)) {
    if (!inputType.hasStaticShape() &&
        !isProvenShapeOf(broadcast.getOutputDimensions(), operand))
      return {};
  }
  return operand;
}

}  // namespace gemm_epilogue
}  // namespace atir

#endif  // ANNC_DIALECT_ATIR_PASSES_GEMMEPILOGUESHAPEUTILS_H
