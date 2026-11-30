#include <optional>
#include <utility>

#include "Dialect/Atir/Passes/Passes.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/Base.h"
#include "stablehlo/dialect/StablehloOps.h"

using namespace mlir;

namespace atir {
namespace {

enum class EpilogueOpcode { Add, Mul, Relu, Swish };
enum class BroadcastKind { Scalar, N, Matrix };

struct Step {
  EpilogueOpcode opcode;
  unsigned inputIndex;
  BroadcastKind broadcast;
  std::optional<float> limit;
  Operation *source;
  Value result;
};

struct BroadcastValue {
  Value source;
  BroadcastKind kind;
  SmallVector<Operation *> wrappers;
};

llvm::StringRef opcodeName(EpilogueOpcode opcode) {
  switch (opcode) {
    case EpilogueOpcode::Add:
      return "add";
    case EpilogueOpcode::Mul:
      return "mul";
    case EpilogueOpcode::Relu:
      return "relu";
    case EpilogueOpcode::Swish:
      return "swish";
  }
  llvm_unreachable("unknown epilogue opcode");
}

llvm::StringRef broadcastName(BroadcastKind kind) {
  switch (kind) {
    case BroadcastKind::Scalar:
      return "scalar";
    case BroadcastKind::N:
      return "n";
    case BroadcastKind::Matrix:
      return "matrix";
  }
  llvm_unreachable("unknown broadcast kind");
}

// Shape-only scaffolding ops produced by shape legalization; a chain value
// may be co-referenced by these without breaking the single-value contract.
bool isShapeScaffold(Operation *op) {
  return isa<shape::ShapeOfOp, shape::BroadcastOp, shape::ConstShapeOp,
             shape::ConcatOp, shape::SplitAtOp, shape::ToExtentTensorOp,
             arith::IndexCastOp, tensor::FromElementsOp, tensor::DimOp>(op);
}

// The single non-scaffold user of a value, or nullptr when there is none or
// more than one.
Operation *singleRealUser(Value value) {
  Operation *found = nullptr;
  for (Operation *user : value.getUsers()) {
    if (isShapeScaffold(user)) continue;
    if (found) return nullptr;
    found = user;
  }
  return found;
}

bool hasSameRuntimeShape(Value value, Value original) {
  if (value == original) return true;
  if (auto logistic = value.getDefiningOp<stablehlo::LogisticOp>())
    return logistic.getOperand() == original;
  if (auto logistic = original.getDefiningOp<stablehlo::LogisticOp>())
    return logistic.getOperand() == value;
  return false;
}

// A constant shape participates in shape.broadcast without expanding the
// original tensor when every non-one extent matches a static original extent.
bool isNonExpandingConstShape(Value shapeValue, RankedTensorType originalType) {
  auto constant = shapeValue.getDefiningOp<shape::ConstShapeOp>();
  if (!constant) return false;
  auto extents = constant.getShape().getValues<APInt>();
  size_t rank = constant.getShape().size();
  if (rank > static_cast<size_t>(originalType.getRank())) return false;
  size_t offset = originalType.getRank() - rank;
  size_t index = 0;
  for (APInt extentValue : extents) {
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
bool isProvenShapeOf(Value shapeValue, Value original, unsigned depth = 0) {
  if (depth > 64) return false;
  Operation *op = shapeValue.getDefiningOp();
  if (!op) return false;
  if (isa<arith::IndexCastOp, shape::ToExtentTensorOp>(op))
    return isProvenShapeOf(op->getOperand(0), original, depth + 1);
  if (auto shapeOf = dyn_cast<shape::ShapeOfOp>(op))
    return hasSameRuntimeShape(shapeOf.getOperand(), original);
  if (auto broadcast = dyn_cast<shape::BroadcastOp>(op)) {
    auto originalType = dyn_cast<RankedTensorType>(original.getType());
    if (!originalType) return false;
    bool hasOriginalShape = false;
    for (Value operand : broadcast->getOperands()) {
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
Value identityBroadcastSource(Operation *op) {
  Value operand;
  ArrayRef<int64_t> dims;
  Type resultType;
  if (auto broadcast = dyn_cast<stablehlo::BroadcastInDimOp>(op)) {
    operand = broadcast.getOperand();
    dims = broadcast.getBroadcastDimensions();
    resultType = broadcast.getType();
  } else if (auto broadcast =
                 dyn_cast<stablehlo::DynamicBroadcastInDimOp>(op)) {
    operand = broadcast.getOperand();
    dims = broadcast.getBroadcastDimensions();
    resultType = broadcast.getType();
  } else {
    return {};
  }
  auto inputType = dyn_cast<RankedTensorType>(operand.getType());
  auto outputType = dyn_cast<RankedTensorType>(resultType);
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
          dyn_cast<stablehlo::DynamicBroadcastInDimOp>(op)) {
    if (!inputType.hasStaticShape() &&
        !isProvenShapeOf(broadcast.getOutputDimensions(), operand))
      return {};
  }
  return operand;
}

std::optional<BroadcastValue> unwrapBroadcast(Value value,
                                              RankedTensorType outputType) {
  SmallVector<Operation *> wrappers;
  auto outputShape = outputType.getShape();
  while (true) {
    Value operand;
    ArrayRef<int64_t> dims;
    Type resultType;
    if (auto broadcast = value.getDefiningOp<stablehlo::BroadcastInDimOp>()) {
      operand = broadcast.getOperand();
      dims = broadcast.getBroadcastDimensions();
      resultType = broadcast.getType();
    } else if (auto broadcast =
                   value.getDefiningOp<stablehlo::DynamicBroadcastInDimOp>()) {
      operand = broadcast.getOperand();
      dims = broadcast.getBroadcastDimensions();
      resultType = broadcast.getType();
    } else {
      break;
    }
    auto inputType = dyn_cast<RankedTensorType>(operand.getType());
    auto resultTensorType = dyn_cast<RankedTensorType>(resultType);
    if (!inputType || !resultTensorType ||
        resultTensorType.getShape() != outputShape)
      return std::nullopt;
    Operation *broadcast = value.getDefiningOp();
    if (inputType.getRank() == outputType.getRank()) {
      if (dims.size() != static_cast<size_t>(inputType.getRank()))
        return std::nullopt;
      bool identity = true;
      for (int64_t i = 0; i < inputType.getRank(); ++i)
        identity &= dims[i] == i;
      if (!identity) return std::nullopt;
      wrappers.push_back(broadcast);
      value = operand;
      continue;
    }
    BroadcastKind kind;
    if (inputType.getRank() == 0) {
      kind = BroadcastKind::Scalar;
    } else if (inputType.getRank() == 1 && dims.size() == 1 && dims[0] == 1) {
      kind = BroadcastKind::N;
    } else if (inputType.getShape() == outputShape &&
               inputType.getRank() == 2 &&
               dims == ArrayRef<int64_t>{0, 1}) {
      kind = BroadcastKind::Matrix;
    } else {
      return std::nullopt;
    }
    wrappers.push_back(broadcast);
    return BroadcastValue{operand, kind, std::move(wrappers)};
  }

  auto inputType = dyn_cast<RankedTensorType>(value.getType());
  if (!inputType || inputType.getShape() != outputShape) return std::nullopt;
  return BroadcastValue{value, BroadcastKind::Matrix, std::move(wrappers)};
}

bool isZeroScalar(Value value, SmallVectorImpl<Operation *> &wrappers) {
  SmallVector<Operation *> candidates;
  while (true) {
    if (auto broadcast = value.getDefiningOp<stablehlo::BroadcastInDimOp>()) {
      candidates.push_back(broadcast);
      value = broadcast.getOperand();
    } else if (auto broadcast =
                   value.getDefiningOp<stablehlo::DynamicBroadcastInDimOp>()) {
      // Broadcasting a splat stays a splat whatever the dims are.
      candidates.push_back(broadcast);
      value = broadcast.getOperand();
    } else {
      break;
    }
  }
  auto constant = value.getDefiningOp<stablehlo::ConstantOp>();
  if (!constant) return false;
  auto elements = dyn_cast<DenseFPElementsAttr>(constant.getValue());
  if (!elements || !elements.isSplat()) return false;
  if (!elements.getSplatValue<APFloat>().isZero()) return false;
  candidates.push_back(constant);
  wrappers.append(candidates.begin(), candidates.end());
  return true;
}

DictionaryAttr buildEpilogueAttr(Builder &builder, ArrayRef<Step> steps) {
  SmallVector<Attribute> encodedSteps;
  for (const Step &step : steps) {
    NamedAttrList encoded;
    encoded.append("opcode", builder.getStringAttr(opcodeName(step.opcode)));
    encoded.append("input", builder.getI64IntegerAttr(step.inputIndex));
    encoded.append("broadcast",
                   builder.getStringAttr(broadcastName(step.broadcast)));
    if (step.limit)
      encoded.append("limit", builder.getF32FloatAttr(*step.limit));
    encodedSteps.push_back(encoded.getDictionary(builder.getContext()));
  }
  NamedAttrList plan;
  plan.append("version", builder.getI64IntegerAttr(1));
  plan.append("output_role", builder.getStringAttr("main_d"));
  plan.append("terminal_view", builder.getStringAttr("identity"));
  plan.append("steps", builder.getArrayAttr(encodedSteps));
  return plan.getDictionary(builder.getContext());
}

std::optional<Value> unwrapResultBroadcasts(
    Value value, RankedTensorType outputType,
    SmallVectorImpl<Operation *> &wrappers) {
  while (Operation *user = singleRealUser(value)) {
    Value source = identityBroadcastSource(user);
    if (!source) break;
    auto inputType = dyn_cast<RankedTensorType>(source.getType());
    if (!inputType || inputType.getShape() != outputType.getShape() ||
        cast<RankedTensorType>(user->getResult(0).getType()).getShape() !=
            outputType.getShape())
      break;
    wrappers.push_back(user);
    value = user->getResult(0);
  }
  return value;
}

LogicalResult commit(stablehlo::DotOp dot) {
  auto outputType = dyn_cast<RankedTensorType>(dot.getType());
  if (!outputType || outputType.getRank() != 2 ||
      !outputType.getElementType().isF32())
    return success();

  SmallVector<Operation *> chain;
  SmallVector<Operation *> wrappers;
  SmallVector<Step> steps;
  Value current = dot.getResult();
  while (true) {
    auto carriedValue = unwrapResultBroadcasts(current, outputType, wrappers);
    if (!carriedValue) break;
    Value carried = *carriedValue;

    // Swish diamond: carried feeds both logistic(carried) and
    // mul(carried, logistic), and nothing else (shape scaffolding aside).
    // Both ops become one step. Each diamond edge may pass through an
    // identity broadcast wrapper — the TF Mul legalization. The user loops
    // reject any other use (and duplicates), so no explicit use-count check
    // is needed.
    {
      stablehlo::MulOp swishMul;
      stablehlo::LogisticOp swishSigmoid;
      SmallVector<Operation *> diamondWrappers;
      Value chainSide = carried;
      bool plain = true;
      for (Operation *u : carried.getUsers()) {
        if (isShapeScaffold(u)) continue;
        if (auto candidate = dyn_cast<stablehlo::LogisticOp>(u)) {
          plain &= !swishSigmoid;
          swishSigmoid = candidate;
          continue;
        }
        Operation *mulOp = u;
        if (Value source = identityBroadcastSource(u)) {
          // An identity wrapper of carried; it must lead straight to the
          // mul and nowhere else.
          Operation *inner = singleRealUser(u->getResult(0));
          if (!inner) {
            plain = false;
            break;
          }
          mulOp = inner;
          chainSide = u->getResult(0);
        }
        auto candidate = dyn_cast<stablehlo::MulOp>(mulOp);
        plain &= candidate && !swishMul;
        if (!plain) break;
        swishMul = candidate;
        if (mulOp != u) diamondWrappers.push_back(u);
      }
      Value sigmoidSide;
      if (plain && swishMul && swishSigmoid &&
          swishSigmoid.getOperand() == carried) {
        for (Operation *u : swishSigmoid.getResult().getUsers()) {
          if (isShapeScaffold(u)) continue;
          Value side;
          if (u == swishMul.getOperation()) {
            side = swishSigmoid.getResult();
          } else if (identityBroadcastSource(u) ==
                     swishSigmoid.getResult()) {
            if (singleRealUser(u->getResult(0)) != swishMul.getOperation()) {
              plain = false;
              break;
            }
            side = u->getResult(0);
            diamondWrappers.push_back(u);
          } else {
            plain = false;
            break;
          }
          if (sigmoidSide) {
            plain = false;
            break;
          }
          sigmoidSide = side;
        }
      } else {
        plain = false;
      }
      if (plain && sigmoidSide &&
          ((swishMul.getLhs() == chainSide &&
            swishMul.getRhs() == sigmoidSide) ||
           (swishMul.getRhs() == chainSide &&
            swishMul.getLhs() == sigmoidSide))) {
        steps.push_back({EpilogueOpcode::Swish, 0, BroadcastKind::Scalar,
                         std::nullopt, swishMul.getOperation(),
                         swishMul.getResult()});
        chain.push_back(swishMul.getOperation());
        chain.push_back(swishSigmoid.getOperation());
        wrappers.append(diamondWrappers.begin(), diamondWrappers.end());
        current = swishMul.getResult();
        continue;
      }
    }

    Operation *user = singleRealUser(carried);
    if (!user) break;

    if (auto add = dyn_cast<stablehlo::AddOp>(user)) {
      Value lhs = add.getLhs(), rhs = add.getRhs();
      bool currentIsLhs = lhs == carried;
      bool currentIsRhs = rhs == carried;
      if (currentIsLhs == currentIsRhs) break;
      Value external = currentIsLhs ? rhs : lhs;
      auto externalValue = unwrapBroadcast(external, outputType);
      if (!externalValue) break;
      wrappers.append(externalValue->wrappers.begin(),
                      externalValue->wrappers.end());
      steps.push_back({EpilogueOpcode::Add, currentIsLhs ? 1u : 0u,
                       externalValue->kind, std::nullopt, user,
                       add.getResult()});
      chain.push_back(user);
      current = add.getResult();
    } else if (auto mul = dyn_cast<stablehlo::MulOp>(user)) {
      Value lhs = mul.getLhs(), rhs = mul.getRhs();
      bool currentIsLhs = lhs == carried;
      bool currentIsRhs = rhs == carried;
      if (currentIsLhs == currentIsRhs) break;
      Value external = currentIsLhs ? rhs : lhs;
      auto externalValue = unwrapBroadcast(external, outputType);
      if (!externalValue) break;
      wrappers.append(externalValue->wrappers.begin(),
                      externalValue->wrappers.end());
      steps.push_back({EpilogueOpcode::Mul, currentIsLhs ? 1u : 0u,
                       externalValue->kind, std::nullopt, user,
                       mul.getResult()});
      chain.push_back(user);
      current = mul.getResult();
    } else if (auto maximum = dyn_cast<stablehlo::MaxOp>(user)) {
      Value lhs = maximum.getLhs(), rhs = maximum.getRhs();
      Value operand;
      if (lhs == carried && isZeroScalar(rhs, wrappers))
        operand = lhs;
      else if (rhs == carried && isZeroScalar(lhs, wrappers))
        operand = rhs;
      else
        break;
      (void)operand;
      steps.push_back({EpilogueOpcode::Relu, 0, BroadcastKind::Scalar,
                       std::nullopt, user, maximum.getResult()});
      chain.push_back(user);
      current = maximum.getResult();
    } else {
      break;
    }
  }

  // A bare dot (no epilogue chain) commits too: stablehlo.dot has no V2
  // lowering, so leaving it in place would starve GEMM extraction downstream.
  Value output = steps.empty() ? dot.getResult() : steps.back().result;
  if (!outputType || !llvm::isa<RankedTensorType>(output.getType()))
    return success();

  SmallVector<Value> inputs;
  for (const Step &step : steps) {
    if (step.opcode == EpilogueOpcode::Relu ||
        step.opcode == EpilogueOpcode::Swish)
      continue;
    Value external = step.source->getOperand(step.inputIndex);
    auto unwrapped = unwrapBroadcast(external, outputType);
    if (!unwrapped) return failure();
    inputs.push_back(unwrapped->source);
  }

  OpBuilder builder(dot->getContext());
  if (steps.empty())
    builder.setInsertionPoint(dot);
  else
    builder.setInsertionPointAfter(steps.back().source);
  OperationState state(dot.getLoc(), "atir.fused_matmul");
  state.addOperands({dot.getLhs(), dot.getRhs()});
  state.addOperands(inputs);
  state.addTypes(output.getType());
  for (NamedAttribute attr : dot->getAttrs())
    if (attr.getName() != "annc.source_node" &&
        attr.getName() != "annc.source_op" &&
        attr.getName() != "annc.source_ports")
      state.addAttribute(attr.getName(), attr.getValue());
  if (!steps.empty())
    state.addAttribute("annc.gemm.epilogue", buildEpilogueAttr(builder, steps));
  for (StringRef name :
       {"annc.source_node", "annc.source_op", "annc.source_ports"})
    if (Attribute attr = dot->getAttr(name)) state.addAttribute(name, attr);
  Operation *fused = builder.create(state);
  output.replaceAllUsesWith(fused->getResult(0));

  llvm::SmallPtrSet<Operation *, 16> liveChain(chain.begin(), chain.end());
  llvm::SmallPtrSet<Operation *, 16> liveWrappers;
  for (Operation *wrapper : wrappers) liveWrappers.insert(wrapper);
  Operation *scope = fused->getParentOp();
  // Chain ops, broadcast wrappers and the shape scaffolding between them die
  // together: each layer only becomes dead once the next one is gone, so all
  // three are swept in one fixpoint.
  bool changed;
  do {
    changed = false;
    SmallVector<Operation *> pending(liveChain.begin(), liveChain.end());
    for (Operation *op : pending) {
      if (op->use_empty()) {
        liveChain.erase(op);
        op->erase();
        changed = true;
      }
    }
    pending.assign(liveWrappers.begin(), liveWrappers.end());
    for (Operation *op : pending) {
      if (op->use_empty()) {
        liveWrappers.erase(op);
        op->erase();
        changed = true;
      }
    }
    SmallVector<Operation *> deadScaffolds;
    scope->walk([&](Operation *op) {
      if (op->use_empty() && isShapeScaffold(op)) deadScaffolds.push_back(op);
    });
    for (Operation *op : deadScaffolds) {
      op->erase();
      changed = true;
    }
    if (dot && dot->use_empty()) {
      dot.erase();
      dot = {};
      changed = true;
    }
  } while (changed);
  return success();
}

class AnncGemmEpilogueCommitPass
    : public AnncGemmEpilogueCommitBase<AnncGemmEpilogueCommitPass> {
 public:
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    Base::getDependentDialects(registry);
    registry.insert<stablehlo::StablehloDialect>();
  }

  void runOnOperation() override {
    SmallVector<stablehlo::DotOp> dots;
    getOperation().walk([&](stablehlo::DotOp dot) { dots.push_back(dot); });
    for (stablehlo::DotOp dot : dots)
      if (failed(commit(dot))) {
        signalPassFailure();
        return;
      }
  }
};

}  // namespace

std::unique_ptr<OperationPass<ModuleOp>> createAnncGemmEpilogueCommitPass() {
  return std::make_unique<AnncGemmEpilogueCommitPass>();
}

}  // namespace atir
