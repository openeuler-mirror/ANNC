// RUN: annc-stablehlo-sink --help >/dev/null && annc-asm %s -annc-gemm-epilogue-commit --verify-each | FileCheck %s

module {
  func.func @main(%lhs: tensor<2x3xf32>, %rhs: tensor<3x4xf32>,
                  %bias: tensor<4xf32>, %scale: tensor<4xf32>)
      -> tensor<2x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %dot_view = stablehlo.broadcast_in_dim %dot, dims = [0, 1]
        : (tensor<2x4xf32>) -> tensor<2x4xf32>
    %bias_view = stablehlo.broadcast_in_dim %bias, dims = [1]
        : (tensor<4xf32>) -> tensor<2x4xf32>
    %add = stablehlo.add %dot_view, %bias_view : tensor<2x4xf32>
    %scale_view = stablehlo.broadcast_in_dim %scale, dims = [1]
        : (tensor<4xf32>) -> tensor<2x4xf32>
    %add_view = stablehlo.broadcast_in_dim %add, dims = [0, 1]
        : (tensor<2x4xf32>) -> tensor<2x4xf32>
    %mul = stablehlo.multiply %scale_view, %add_view : tensor<2x4xf32>
    return %mul : tensor<2x4xf32>
  }
}

// CHECK-LABEL: func.func @main
// CHECK: atir.fused_matmul %{{[^,]+}}, %{{[^,]+}}, %arg2, %arg3 {
// CHECK-SAME: annc.gemm.epilogue = {output_role = "main_d", steps = [{broadcast = "n", input = 1 : i64, opcode = "add"}, {broadcast = "n", input = 0 : i64, opcode = "mul"}]
// CHECK: return %{{.*}} : tensor<2x4xf32>
// CHECK-NOT: stablehlo.dot
// CHECK-NOT: stablehlo.add
// CHECK-NOT: stablehlo.multiply

// -----

module {
  func.func @bare_dot(%lhs: tensor<2x3xf32>, %rhs: tensor<3x4xf32>)
      -> tensor<2x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    return %dot : tensor<2x4xf32>
  }
}

// A bare dot commits without an epilogue plan; the V2 conversion lowers the
// resulting atir.fused_matmul to a plain linalg.matmul.
// CHECK-LABEL: func.func @bare_dot
// CHECK: atir.fused_matmul
// CHECK-SAME: : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
// CHECK-NOT: annc.gemm.epilogue
// CHECK-NOT: stablehlo.dot
// CHECK: return %{{.*}} : tensor<2x4xf32>

// -----

module {
  func.func @matmul_bias_swish(%lhs: tensor<2x3xf32>, %rhs: tensor<3x4xf32>,
                               %bias: tensor<4xf32>) -> tensor<2x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %bias_view = stablehlo.broadcast_in_dim %bias, dims = [1]
        : (tensor<4xf32>) -> tensor<2x4xf32>
    %add = stablehlo.add %dot, %bias_view : tensor<2x4xf32>
    %sig = stablehlo.logistic %add : tensor<2x4xf32>
    %swish = stablehlo.multiply %add, %sig : tensor<2x4xf32>
    return %swish : tensor<2x4xf32>
  }
}

// The Swish diamond (logistic + multiply on the same value) commits as one
// unary "swish" step; only the add keeps an epilogue input.
// CHECK-LABEL: func.func @matmul_bias_swish
// CHECK: atir.fused_matmul %{{[^,]+}}, %{{[^,]+}}, %arg2 {
// CHECK-SAME: annc.gemm.epilogue = {output_role = "main_d", steps = [{broadcast = "n", input = 1 : i64, opcode = "add"}, {broadcast = "scalar", input = 0 : i64, opcode = "swish"}]
// CHECK-NOT: stablehlo.dot
// CHECK-NOT: stablehlo.add
// CHECK-NOT: stablehlo.logistic
// CHECK-NOT: stablehlo.multiply
// CHECK: return %{{.*}} : tensor<2x4xf32>

// -----

module {
  func.func @bare_swish(%lhs: tensor<2x3xf32>, %rhs: tensor<3x4xf32>)
      -> tensor<2x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %sig = stablehlo.logistic %dot : tensor<2x4xf32>
    %swish = stablehlo.multiply %dot, %sig : tensor<2x4xf32>
    return %swish : tensor<2x4xf32>
  }
}

// A bare Swish has an epilogue plan but no epilogue inputs.
// CHECK-LABEL: func.func @bare_swish
// CHECK: atir.fused_matmul %{{[^,]+}}, %{{[^ ]+}} {
// CHECK-SAME: annc.gemm.epilogue = {output_role = "main_d", steps = [{broadcast = "scalar", input = 0 : i64, opcode = "swish"}]
// CHECK-NOT: stablehlo.dot
// CHECK-NOT: stablehlo.logistic
// CHECK-NOT: stablehlo.multiply
// CHECK: return %{{.*}} : tensor<2x4xf32>

// -----

module {
  func.func @swish_proven_identity(%lhs: tensor<?x3xf32>,
                                   %rhs: tensor<3x4xf32>) -> tensor<?x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<?x3xf32>, tensor<3x4xf32>) -> tensor<?x4xf32>
    %shape_dot = shape.shape_of %dot : tensor<?x4xf32> -> tensor<2xindex>
    %dims_dot = arith.index_cast %shape_dot : tensor<2xindex> to tensor<2xi32>
    %sig = stablehlo.logistic %dot : tensor<?x4xf32>
    %shape_sig = shape.shape_of %sig : tensor<?x4xf32> -> tensor<2xindex>
    %dims_sig = arith.index_cast %shape_sig : tensor<2xindex> to tensor<2xi32>
    %dot_view = stablehlo.dynamic_broadcast_in_dim %dot, %dims_dot, dims = [0, 1]
        : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %sig_view = stablehlo.dynamic_broadcast_in_dim %sig, %dims_sig, dims = [0, 1]
        : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %swish = stablehlo.multiply %dot_view, %sig_view : tensor<?x4xf32>
    return %swish : tensor<?x4xf32>
  }
}

// Both output dimensions are derived from the corresponding input runtime
// shape, so these wrappers are identities and the bare Swish can be folded.
// CHECK-LABEL: func.func @swish_proven_identity
// CHECK: atir.fused_matmul %{{[^,]+}}, %{{[^ ]+}} {
// CHECK-SAME: annc.gemm.epilogue = {output_role = "main_d", steps = [{broadcast = "scalar", input = 0 : i64, opcode = "swish"}]
// CHECK-NOT: stablehlo.dot
// CHECK-NOT: stablehlo.logistic
// CHECK-NOT: stablehlo.dynamic_broadcast_in_dim
// CHECK-NOT: stablehlo.multiply
// CHECK: return %{{.*}} : tensor<?x4xf32>

// -----

module {
  func.func @swish_runtime_expansion(%lhs: tensor<?x3xf32>,
                                     %rhs: tensor<3x4xf32>) -> tensor<?x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<?x3xf32>, tensor<3x4xf32>) -> tensor<?x4xf32>
    %target = stablehlo.constant dense<[2, 4]> : tensor<2xi32>
    %sig = stablehlo.logistic %dot : tensor<?x4xf32>
    %dot_view = stablehlo.dynamic_broadcast_in_dim %dot, %target, dims = [0, 1]
        : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %sig_view = stablehlo.dynamic_broadcast_in_dim %sig, %target, dims = [0, 1]
        : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %swish = stablehlo.multiply %dot_view, %sig_view : tensor<?x4xf32>
    return %swish : tensor<?x4xf32>
  }
}

// At runtime the dot/sigmoid shapes may be 1x4 while both wrappers expand them
// to 2x4. Equal dynamic tensor types do not prove identity, so only the bare
// dot commits and the expanding Swish graph must remain intact.
// CHECK-LABEL: func.func @swish_runtime_expansion
// CHECK: atir.fused_matmul %{{.*}}, %{{.*}}
// CHECK-NOT: annc.gemm.epilogue
// CHECK: stablehlo.logistic
// CHECK: stablehlo.dynamic_broadcast_in_dim
// CHECK: stablehlo.dynamic_broadcast_in_dim
// CHECK: stablehlo.multiply
// CHECK: return %{{.*}} : tensor<?x4xf32>

// -----

module {
  func.func @swish_extra_sigmoid_use(%lhs: tensor<2x3xf32>,
                                     %rhs: tensor<3x4xf32>)
      -> (tensor<2x4xf32>, tensor<2x4xf32>) {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %sig = stablehlo.logistic %dot : tensor<2x4xf32>
    %swish = stablehlo.multiply %dot, %sig : tensor<2x4xf32>
    return %swish, %sig : tensor<2x4xf32>, tensor<2x4xf32>
  }
}

// The sigmoid result has a second reader, so the diamond must not fire; the
// bare dot still commits (no stablehlo.dot lowering exists in V2), the
// logistic/multiply stay in main without an epilogue plan.
// CHECK-LABEL: func.func @swish_extra_sigmoid_use
// CHECK: atir.fused_matmul
// CHECK-NOT: annc.gemm.epilogue
// CHECK: stablehlo.logistic
// CHECK: stablehlo.multiply
// CHECK: return

// -----

// Legalized swish diamond: identity dynamic_broadcast_in_dim wrappers on the
// diamond edges and shape.shape_of/shape.broadcast/arith.index_cast
// scaffolding, as cloned into JIT kernel bodies from the legalized graph.
module {
  func.func @swish_legalized(%lhs: tensor<?x3xf32>, %rhs: tensor<3x4xf32>,
                             %bias: tensor<4xf32>) -> tensor<?x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<?x3xf32>, tensor<3x4xf32>) -> tensor<?x4xf32>
    %shape_dot = shape.shape_of %dot : tensor<?x4xf32> -> tensor<2xindex>
    %c4 = shape.const_shape [4] : tensor<1xindex>
    %shape_b = shape.broadcast %shape_dot, %c4
        : tensor<2xindex>, tensor<1xindex> -> tensor<2xindex>
    %dims0 = arith.index_cast %shape_b : tensor<2xindex> to tensor<2xi32>
    %dot_view = stablehlo.dynamic_broadcast_in_dim %dot, %dims0, dims = [0, 1]
        : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %dims1 = arith.index_cast %shape_b : tensor<2xindex> to tensor<2xi32>
    %bias_view = stablehlo.dynamic_broadcast_in_dim %bias, %dims1, dims = [1]
        : (tensor<4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %add = stablehlo.add %dot_view, %bias_view : tensor<?x4xf32>
    %shape_add = shape.shape_of %add : tensor<?x4xf32> -> tensor<2xindex>
    %sig = stablehlo.logistic %add : tensor<?x4xf32>
    %shape_sig = shape.shape_of %sig : tensor<?x4xf32> -> tensor<2xindex>
    %shape_m = shape.broadcast %shape_add, %shape_sig
        : tensor<2xindex>, tensor<2xindex> -> tensor<2xindex>
    %dims2 = arith.index_cast %shape_m : tensor<2xindex> to tensor<2xi32>
    %add_view = stablehlo.dynamic_broadcast_in_dim %add, %dims2, dims = [0, 1]
        : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %dims3 = arith.index_cast %shape_m : tensor<2xindex> to tensor<2xi32>
    %sig_view = stablehlo.dynamic_broadcast_in_dim %sig, %dims3, dims = [0, 1]
        : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %mul = stablehlo.multiply %add_view, %sig_view : tensor<?x4xf32>
    return %mul : tensor<?x4xf32>
  }
}

// CHECK-LABEL: func.func @swish_legalized
// CHECK: atir.fused_matmul %{{.*}}, %{{.*}}, %arg2
// CHECK-SAME: annc.gemm.epilogue = {output_role = "main_d", steps = [{broadcast = "n", input = 1 : i64, opcode = "add"}, {broadcast = "scalar", input = 0 : i64, opcode = "swish"}]
// CHECK-NOT: stablehlo.dot
// CHECK-NOT: stablehlo.logistic
// CHECK-NOT: stablehlo.multiply
// CHECK-NOT: stablehlo.dynamic_broadcast_in_dim
// CHECK-NOT: shape.shape_of
// CHECK: return %{{.*}} : tensor<?x4xf32>

// -----

module {
  func.func @external_identity_runtime_expansion(
      %lhs: tensor<?x3xf32>, %rhs: tensor<3x4xf32>,
      %external: tensor<?x4xf32>) -> tensor<?x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<?x3xf32>, tensor<3x4xf32>) -> tensor<?x4xf32>
    %target = stablehlo.constant dense<[2, 4]> : tensor<2xi32>
    %external_view = stablehlo.dynamic_broadcast_in_dim
        %external, %target, dims = [0, 1]
        : (tensor<?x4xf32>, tensor<2xi32>) -> tensor<?x4xf32>
    %add = stablehlo.add %dot, %external_view : tensor<?x4xf32>
    return %add : tensor<?x4xf32>
  }
}

// At runtime the dot may be 2x4 while external is 1x4 and is expanded to
// 2x4. The wrapper is therefore not an identity and must not be discarded.
// CHECK-LABEL: func.func @external_identity_runtime_expansion
// CHECK: atir.fused_matmul
// CHECK-NOT: annc.gemm.epilogue
// CHECK: stablehlo.dynamic_broadcast_in_dim
// CHECK: stablehlo.add
// CHECK: return

// -----

module {
  func.func @external_n_dynamic_expansion(
      %lhs: tensor<2x3xf32>, %rhs: tensor<3x4xf32>,
      %bias: tensor<1xf32>) -> tensor<2x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %target = stablehlo.constant dense<[2, 4]> : tensor<2xi32>
    %bias_view = stablehlo.dynamic_broadcast_in_dim %bias, %target, dims = [1]
        : (tensor<1xf32>, tensor<2xi32>) -> tensor<2x4xf32>
    %add = stablehlo.add %dot, %bias_view : tensor<2x4xf32>
    return %add : tensor<2x4xf32>
  }
}

// A single-element bias cannot be passed to an N epilogue that expects four
// elements. Keep the dynamic broadcast and add instead of committing it.
// CHECK-LABEL: func.func @external_n_dynamic_expansion
// CHECK: atir.fused_matmul
// CHECK-NOT: annc.gemm.epilogue
// CHECK: stablehlo.dynamic_broadcast_in_dim
// CHECK: stablehlo.add
// CHECK: return

// -----

module {
  func.func @external_n_static_expansion(
      %lhs: tensor<2x3xf32>, %rhs: tensor<3x4xf32>,
      %bias: tensor<1xf32>) -> tensor<2x4xf32> {
    %dot = stablehlo.dot %lhs, %rhs, precision = [DEFAULT, DEFAULT]
        : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %bias_view = stablehlo.broadcast_in_dim %bias, dims = [1]
        : (tensor<1xf32>) -> tensor<2x4xf32>
    %add = stablehlo.add %dot, %bias_view : tensor<2x4xf32>
    return %add : tensor<2x4xf32>
  }
}

// The same width guard applies to the pre-existing static broadcast path.
// CHECK-LABEL: func.func @external_n_static_expansion
// CHECK: atir.fused_matmul
// CHECK-NOT: annc.gemm.epilogue
// CHECK: stablehlo.broadcast_in_dim
// CHECK: stablehlo.add
// CHECK: return
