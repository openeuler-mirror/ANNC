// RUN: ANNC_GEMM=2 annc-opt %s -atir-op-fusion-v2 | FileCheck %s
// RUN: ANNC_GEMM=99 annc-opt %s -atir-op-fusion-v2 | FileCheck %s
// RUN: ANNC_GEMM=1 annc-opt %s -atir-op-fusion-v2 | FileCheck %s --check-prefix=GEMM-BASIC
// RUN: ANNC_GEMM=0 annc-opt %s -atir-op-fusion-v2 | FileCheck %s --check-prefix=GEMM-OFF
// RUN: annc-opt %s -atir-op-fusion-v2 | FileCheck %s --check-prefix=GEMM-OFF
//
// op-fusion-v2 pattern: dot GEMM tail fusion (the V2 carrier form of the
// V1 FuseMatMulAsFuncCall deployment). ANNC_GEMM=2/99 (epilogue/all) absorbs
// the single-user tail chain (add/multiply with rank-1 broadcast weights,
// maximum with a zero constant = relu); aux scaffolding (broadcast/shape
// chains/constants) clones into the kernel and tail inputs become kernel
// params. =1 (basic) splits the bare dot only (tail stays in main).
module {
  // Main case: full four-step tail (add/mul/add/relu); main keeps call+return.
  // CHECK-LABEL: func.func @main(
  // CHECK: %[[CALL:.*]] = call @fused_matmul_add_mul_add_relu_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg3, %arg4, %arg0) : (tensor<400x400xf32>, tensor<400xf32>, tensor<400xf32>, tensor<400xf32>, tensor<?x400xf32>) -> tensor<?x400xf32>
  // CHECK: return %[[CALL]] : tensor<?x400xf32>
  func.func @main(%arg0: tensor<?x400xf32>, %arg1: tensor<400x400xf32>, %arg2: tensor<400xf32>, %arg3: tensor<400xf32>, %arg4: tensor<400xf32>) -> tensor<?x400xf32> attributes {tf.arg_names = ["model/input_x:0", "model/dense/kernel:0", "model/dense/bias:0", "model/dense/scale:0", "model/dense/shift:0"]} {
    %batch = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x400xf32>) -> tensor<i32> loc("model/Shape")
    %batch_vector = stablehlo.reshape %batch : (tensor<i32>) -> tensor<1xi32> loc("model/Shape")
    %width = stablehlo.constant dense<400> : tensor<1xi32> loc("model/ShapeConst")
    %shape = stablehlo.concatenate %batch_vector, %width, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/ShapeConcat")
    %dot = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x400xf32>, tensor<400x400xf32>) -> tensor<?x400xf32> loc("model/dense_1/dense/MatMul")
    %bias = stablehlo.dynamic_broadcast_in_dim %arg2, %shape, dims = [1] : (tensor<400xf32>, tensor<2xi32>) -> tensor<?x400xf32> loc("model/dense_1/dense/BiasAdd")
    %add = stablehlo.add %dot, %bias : tensor<?x400xf32> loc(fused["AddV2:", "model/dense_1/dense/add/add"])
    %scale = stablehlo.dynamic_broadcast_in_dim %arg3, %shape, dims = [1] : (tensor<400xf32>, tensor<2xi32>) -> tensor<?x400xf32> loc("model/dense_1/bn/mul_bcast")
    %mul = stablehlo.multiply %add, %scale : tensor<?x400xf32> loc(fused["Mul:", "model/dense_1/bn/mul"])
    %shift = stablehlo.dynamic_broadcast_in_dim %arg4, %shape, dims = [1] : (tensor<400xf32>, tensor<2xi32>) -> tensor<?x400xf32> loc("model/dense_1/bn/add_bcast")
    %shifted = stablehlo.add %mul, %shift : tensor<?x400xf32> loc(fused["AddV2:", "model/dense_1/bn/add"])
    %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32> loc("model/ReluZero")
    %zeros = stablehlo.dynamic_broadcast_in_dim %zero, %shape, dims = [] : (tensor<f32>, tensor<2xi32>) -> tensor<?x400xf32> loc("model/ReluZeroBcast")
    %relu = stablehlo.maximum %shifted, %zeros : tensor<?x400xf32> loc(fused["Relu:", "model/dense_1/relu"])
    return %relu : tensor<?x400xf32>
  }

  // Truncation case: the mid-chain add has two users (mul + negate), so the
  // chain truncates there (prefix keeps dot + add; V2 truncation semantics).
  // The multi-user value rides the call return for its main-side consumer;
  // the bias broadcast and shape chain stay in main for the mul.
  // CHECK-LABEL: func.func @main_trunc(
  // CHECK: stablehlo.dynamic_broadcast_in_dim %arg2
  // CHECK: %[[CT:.*]] = call @fused_matmul_add_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<?x64xf32>) -> tensor<?x32xf32>
  // CHECK: stablehlo.multiply %[[CT]]
  // CHECK: stablehlo.negate %[[CT]]
  // CHECK: return
  func.func @main_trunc(%arg0: tensor<?x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> tensor<?x32xf32> attributes {tf.arg_names = ["model/input_t:0", "model/dense_t/kernel:0", "model/dense_t/bias:0"]} {
    %batch_t = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x64xf32>) -> tensor<i32> loc("model/dense_t/Shape")
    %bv_t = stablehlo.reshape %batch_t : (tensor<i32>) -> tensor<1xi32> loc("model/dense_t/Shape")
    %w_t = stablehlo.constant dense<32> : tensor<1xi32> loc("model/dense_t/ShapeConst")
    %shape_t = stablehlo.concatenate %bv_t, %w_t, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/dense_t/ShapeConcat")
    %dot = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32> loc("model/dense_t/MatMul")
    %bias_t = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_t, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_t/bias_bcast")
    %add_tr = stablehlo.add %dot, %bias_t : tensor<?x32xf32> loc("model/dense_t/add")
    %mul_tr = stablehlo.multiply %add_tr, %bias_t : tensor<?x32xf32> loc("model/dense_t/mul")
    %neg = stablehlo.negate %add_tr : tensor<?x32xf32> loc("model/dense_t/negate")
    %sum = stablehlo.add %mul_tr, %neg : tensor<?x32xf32> loc("model/dense_t/sum")
    return %sum : tensor<?x32xf32>
  }

  // Scaffold co-reference on a mid-chain value: the shape_of reader of the
  // intermediate add must survive by re-pointing to the call result (the
  // epilogue steps are shape-preserving); regression guard for the
  // use-after-free that erased members used to leave behind.
  // CHECK-LABEL: func.func @main_scaffold_mid(
  // CHECK: %[[CM:.*]] = call @fused_matmul_add_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<?x64xf32>) -> tensor<?x32xf32>
  // CHECK: %[[SH:.*]] = shape.shape_of %[[CM]] : tensor<?x32xf32> -> tensor<2xindex>
  // CHECK: %[[MU:.*]] = stablehlo.multiply %[[CM]]
  // CHECK: return %[[MU]], %[[SH]] : tensor<?x32xf32>, tensor<2xindex>
  func.func @main_scaffold_mid(%arg0: tensor<?x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> (tensor<?x32xf32>, tensor<2xindex>) attributes {tf.arg_names = ["model/input_s:0", "model/dense_s/kernel:0", "model/dense_s/bias:0"]} {
    %batch_s = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x64xf32>) -> tensor<i32> loc("model/dense_s/Shape")
    %bv_s = stablehlo.reshape %batch_s : (tensor<i32>) -> tensor<1xi32> loc("model/dense_s/Shape")
    %w_s = stablehlo.constant dense<32> : tensor<1xi32> loc("model/dense_s/ShapeConst")
    %shape_s = stablehlo.concatenate %bv_s, %w_s, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/dense_s/ShapeConcat")
    %dot_s = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32> loc("model/dense_s/MatMul")
    %bias_s = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_s, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_s/bias_bcast")
    %add_s = stablehlo.add %dot_s, %bias_s : tensor<?x32xf32> loc("model/dense_s/add")
    %shp_s = shape.shape_of %add_s : tensor<?x32xf32> -> tensor<2xindex> loc("model/dense_s/shape")
    %mul_s = stablehlo.multiply %add_s, %bias_s : tensor<?x32xf32> loc("model/dense_s/mul")
    return %mul_s, %shp_s : tensor<?x32xf32>, tensor<2xindex>
  }

  // Swish case: dot -> add(bias) -> x*sigmoid(x). The diamond (logistic +
  // multiply reading the same value) collapses into one "swish" epilogue
  // step; both ops are cloned into the kernel as members.
  // CHECK-LABEL: func.func @main_swish(
  // CHECK: %[[CSW:.*]] = call @fused_matmul_add_swish_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<?x64xf32>) -> tensor<?x32xf32>
  // CHECK: return %[[CSW]] : tensor<?x32xf32>
  func.func @main_swish(%arg0: tensor<?x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> tensor<?x32xf32> attributes {tf.arg_names = ["model/input_w:0", "model/dense_w/kernel:0", "model/dense_w/bias:0"]} {
    %batch_w = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x64xf32>) -> tensor<i32> loc("model/dense_w/Shape")
    %bv_w = stablehlo.reshape %batch_w : (tensor<i32>) -> tensor<1xi32> loc("model/dense_w/Shape")
    %w_w = stablehlo.constant dense<32> : tensor<1xi32> loc("model/dense_w/ShapeConst")
    %shape_w = stablehlo.concatenate %bv_w, %w_w, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/dense_w/ShapeConcat")
    %dot_w = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32> loc("model/dense_w/MatMul")
    %bias_w = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_w, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_w/bias_bcast")
    %add_w = stablehlo.add %dot_w, %bias_w : tensor<?x32xf32> loc("model/dense_w/add")
    %sig_w = stablehlo.logistic %add_w : tensor<?x32xf32> loc("model/dense_w/sigmoid")
    %swish_w = stablehlo.multiply %add_w, %sig_w : tensor<?x32xf32> loc("model/dense_w/swish")
    return %swish_w : tensor<?x32xf32>
  }

  // A surviving shape_of before the logistic must still be dominated by the
  // call after its add operand is re-pointed to the call result.
  // CHECK-LABEL: func.func @main_swish_scaffold_mid(
  // CHECK: %[[CSM:.*]] = call @fused_matmul_add_swish_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<?x64xf32>) -> tensor<?x32xf32>
  // CHECK: %[[SHM:.*]] = shape.shape_of %[[CSM]] : tensor<?x32xf32> -> tensor<2xindex>
  // CHECK: return %[[CSM]], %[[SHM]] : tensor<?x32xf32>, tensor<2xindex>
  func.func @main_swish_scaffold_mid(%arg0: tensor<?x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> (tensor<?x32xf32>, tensor<2xindex>) attributes {tf.arg_names = ["model/input_m:0", "model/dense_m/kernel:0", "model/dense_m/bias:0"]} {
    %batch_m = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x64xf32>) -> tensor<i32> loc("model/dense_m/Shape")
    %bv_m = stablehlo.reshape %batch_m : (tensor<i32>) -> tensor<1xi32> loc("model/dense_m/ShapeReshape")
    %w_m = stablehlo.constant dense<32> : tensor<1xi32> loc("model/dense_m/ShapeConst")
    %shape_m = stablehlo.concatenate %bv_m, %w_m, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/dense_m/ShapeConcat")
    %dot_m = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32> loc("model/dense_m/MatMul")
    %bias_m = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_m, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_m/bias_bcast")
    %add_m = stablehlo.add %dot_m, %bias_m : tensor<?x32xf32> loc("model/dense_m/add")
    %shp_m = shape.shape_of %add_m : tensor<?x32xf32> -> tensor<2xindex> loc("model/dense_m/shape")
    %sig_m = stablehlo.logistic %add_m : tensor<?x32xf32> loc("model/dense_m/sigmoid")
    %swish_m = stablehlo.multiply %add_m, %sig_m : tensor<?x32xf32> loc("model/dense_m/swish")
    return %swish_m, %shp_m : tensor<?x32xf32>, tensor<2xindex>
  }

  // A nested-region shape user must also be dominated by the call. The
  // insertion point is the enclosing stablehlo.reduce, not the nested op.
  // CHECK-LABEL: func.func @main_swish_scaffold_region(
  // CHECK: %[[CSR:.*]] = call @fused_matmul_add_swish_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<?x64xf32>) -> tensor<?x32xf32>
  // CHECK: %[[SHR:.*]] = stablehlo.reduce(%arg0 init: %{{.*}}) across dimensions = [1]
  // CHECK: shape.shape_of %[[CSR]] : tensor<?x32xf32> -> tensor<2xindex>
  // CHECK: return %[[CSR]], %[[SHR]] : tensor<?x32xf32>, tensor<?xf32>
  func.func @main_swish_scaffold_region(%arg0: tensor<?x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> (tensor<?x32xf32>, tensor<?xf32>) attributes {tf.arg_names = ["model/input_r:0", "model/dense_r/kernel:0", "model/dense_r/bias:0"]} {
    %batch_r = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x64xf32>) -> tensor<i32> loc("model/dense_r/Shape")
    %bv_r = stablehlo.reshape %batch_r : (tensor<i32>) -> tensor<1xi32> loc("model/dense_r/ShapeReshape")
    %w_r = stablehlo.constant dense<32> : tensor<1xi32> loc("model/dense_r/ShapeConst")
    %shape_r = stablehlo.concatenate %bv_r, %w_r, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/dense_r/ShapeConcat")
    %dot_r = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32> loc("model/dense_r/MatMul")
    %bias_r = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_r, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_r/bias_bcast")
    %add_r = stablehlo.add %dot_r, %bias_r : tensor<?x32xf32> loc("model/dense_r/add")
    %zero_r = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %sum_r = stablehlo.reduce(%arg0 init: %zero_r) across dimensions = [1] : (tensor<?x64xf32>, tensor<f32>) -> tensor<?xf32> reducer(%lhs_r: tensor<f32>, %rhs_r: tensor<f32>) {
      %nested_r = shape.shape_of %add_r : tensor<?x32xf32> -> tensor<2xindex>
      %c0_r = arith.constant 0 : index
      %batch_nested_r = tensor.extract %nested_r[%c0_r] : tensor<2xindex>
      %batch_i32_r = arith.index_cast %batch_nested_r : index to i32
      %batch_f32_r = arith.sitofp %batch_i32_r : i32 to f32
      %batch_tensor_r = tensor.from_elements %batch_f32_r : tensor<f32>
      %sum_inner_r = stablehlo.add %lhs_r, %rhs_r : tensor<f32>
      %sum_with_shape_r = stablehlo.add %sum_inner_r, %batch_tensor_r : tensor<f32>
      stablehlo.return %sum_with_shape_r : tensor<f32>
    } loc("model/dense_r/shape")
    %sig_r = stablehlo.logistic %add_r : tensor<?x32xf32> loc("model/dense_r/sigmoid")
    %swish_r = stablehlo.multiply %add_r, %sig_r : tensor<?x32xf32> loc("model/dense_r/swish")
    return %swish_r, %sum_r : tensor<?x32xf32>, tensor<?xf32>
  }

  // Swish diamond with an extra reader of the sigmoid result: the pattern
  // must not fire (sigmoid keeps a second user), so only dot+add fuse and
  // the logistic/multiply stay in main.
  // CHECK-LABEL: func.func @main_swish_extra_use(
  // CHECK: %[[CEX:.*]] = call @fused_matmul_add_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<?x64xf32>) -> tensor<?x32xf32>
  // CHECK: stablehlo.logistic %[[CEX]]
  // CHECK: stablehlo.multiply
  // CHECK: return
  func.func @main_swish_extra_use(%arg0: tensor<?x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> (tensor<?x32xf32>, tensor<?x32xf32>) attributes {tf.arg_names = ["model/input_e:0", "model/dense_e/kernel:0", "model/dense_e/bias:0"]} {
    %batch_e = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x64xf32>) -> tensor<i32> loc("model/dense_e/Shape")
    %bv_e = stablehlo.reshape %batch_e : (tensor<i32>) -> tensor<1xi32> loc("model/dense_e/Shape")
    %w_e = stablehlo.constant dense<32> : tensor<1xi32> loc("model/dense_e/ShapeConst")
    %shape_e = stablehlo.concatenate %bv_e, %w_e, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/dense_e/ShapeConcat")
    %dot_e = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32> loc("model/dense_e/MatMul")
    %bias_e = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_e, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_e/bias_bcast")
    %add_e = stablehlo.add %dot_e, %bias_e : tensor<?x32xf32> loc("model/dense_e/add")
    %sig_e = stablehlo.logistic %add_e : tensor<?x32xf32> loc("model/dense_e/sigmoid")
    %swish_e = stablehlo.multiply %add_e, %sig_e : tensor<?x32xf32> loc("model/dense_e/swish")
    return %swish_e, %sig_e : tensor<?x32xf32>, tensor<?x32xf32>
  }

  // Legalized swish diamond (the real pb2stablehlo shape): both multiply
  // operands pass through identity dynamic_broadcast_in_dim wrappers and
  // shape scaffolding co-references the diamond values; the diamond still
  // collapses into one swish step.
  // CHECK-LABEL: func.func @main_swish_legalized(
  // CHECK: %[[CLG:.*]] = call @fused_matmul_add_swish_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<?x64xf32>) -> tensor<?x32xf32>
  // CHECK: return %[[CLG]] : tensor<?x32xf32>
  func.func @main_swish_legalized(%arg0: tensor<?x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> tensor<?x32xf32> attributes {tf.arg_names = ["model/input_l:0", "model/dense_l/kernel:0", "model/dense_l/bias:0"]} {
    %batch_l = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x64xf32>) -> tensor<i32> loc("model/dense_l/Shape")
    %bv_l = stablehlo.reshape %batch_l : (tensor<i32>) -> tensor<1xi32> loc("model/dense_l/Shape")
    %w_l = stablehlo.constant dense<32> : tensor<1xi32> loc("model/dense_l/ShapeConst")
    %shape_l = stablehlo.concatenate %bv_l, %w_l, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/dense_l/ShapeConcat")
    %dot_l = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32> loc("model/dense_l/MatMul")
    %bias_l = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_l, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_l/bias_bcast")
    %add_l = stablehlo.add %dot_l, %bias_l : tensor<?x32xf32> loc("model/dense_l/add")
    %sig_l = stablehlo.logistic %add_l : tensor<?x32xf32> loc("model/dense_l/sigmoid")
    %shp_a = shape.shape_of %add_l : tensor<?x32xf32> -> tensor<2xindex> loc("model/dense_l/shape_a")
    %shp_s = shape.shape_of %sig_l : tensor<?x32xf32> -> tensor<2xindex> loc("model/dense_l/shape_s")
    %cast_a = arith.index_cast %shp_a : tensor<2xindex> to tensor<2xi32> loc("model/dense_l/cast_a")
    %cast_s = arith.index_cast %shp_s : tensor<2xindex> to tensor<2xi32> loc("model/dense_l/cast_s")
    %bc_a = stablehlo.dynamic_broadcast_in_dim %add_l, %cast_a, dims = [0, 1] : (tensor<?x32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_l/bc_a")
    %bc_s = stablehlo.dynamic_broadcast_in_dim %sig_l, %cast_s, dims = [0, 1] : (tensor<?x32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_l/bc_s")
    %swish_l = stablehlo.multiply %bc_a, %bc_s : tensor<?x32xf32> loc("model/dense_l/swish")
    return %swish_l : tensor<?x32xf32>
  }

  // Static identity wrappers are equivalent to the legalized dynamic form.
  // Their shape users survive and are re-pointed to the call before erase.
  // CHECK-LABEL: func.func @main_swish_static_wrappers(
  // CHECK: %[[CST:.*]] = call @fused_matmul_add_swish_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<2x64xf32>) -> tensor<2x32xf32>
  // CHECK: %[[SHA:.*]] = shape.shape_of %[[CST]] : tensor<2x32xf32> -> tensor<2xindex>
  // CHECK: %[[SHS:.*]] = shape.shape_of %[[CST]] : tensor<2x32xf32> -> tensor<2xindex>
  // CHECK: return %[[CST]], %[[SHA]], %[[SHS]] : tensor<2x32xf32>, tensor<2xindex>, tensor<2xindex>
  func.func @main_swish_static_wrappers(%arg0: tensor<2x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> (tensor<2x32xf32>, tensor<2xindex>, tensor<2xindex>) attributes {tf.arg_names = ["model/input_q:0", "model/dense_q/kernel:0", "model/dense_q/bias:0"]} {
    %shape_q = stablehlo.constant dense<[2, 32]> : tensor<2xi32> loc("model/dense_q/Shape")
    %dot_q = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<2x64xf32>, tensor<64x32xf32>) -> tensor<2x32xf32> loc("model/dense_q/MatMul")
    %bias_q = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_q, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<2x32xf32> loc("model/dense_q/bias_bcast")
    %add_q = stablehlo.add %dot_q, %bias_q : tensor<2x32xf32> loc("model/dense_q/add")
    %sig_q = stablehlo.logistic %add_q : tensor<2x32xf32> loc("model/dense_q/sigmoid")
    %bc_a_q = stablehlo.broadcast_in_dim %add_q, dims = [0, 1] : (tensor<2x32xf32>) -> tensor<2x32xf32> loc("model/dense_q/bc_a")
    %shp_a_q = shape.shape_of %bc_a_q : tensor<2x32xf32> -> tensor<2xindex> loc("model/dense_q/shape_a")
    %bc_s_q = stablehlo.broadcast_in_dim %sig_q, dims = [0, 1] : (tensor<2x32xf32>) -> tensor<2x32xf32> loc("model/dense_q/bc_s")
    %shp_s_q = shape.shape_of %bc_s_q : tensor<2x32xf32> -> tensor<2xindex> loc("model/dense_q/shape_s")
    %swish_q = stablehlo.multiply %bc_a_q, %bc_s_q : tensor<2x32xf32> loc("model/dense_q/swish")
    return %swish_q, %shp_a_q, %shp_s_q : tensor<2x32xf32>, tensor<2xindex>, tensor<2xindex>
  }

  // The same dynamic types can hide a real runtime expansion. The independent
  // [2, 32] output shape is not an identity proof, so only dot+add may fuse.
  // CHECK-LABEL: func.func @main_swish_runtime_expansion(
  // CHECK: %[[CXP:.*]] = call @fused_matmul_add_{{[0-9a-fA-F]+}}(%arg1, %arg2, %arg0) : (tensor<64x32xf32>, tensor<32xf32>, tensor<?x64xf32>) -> tensor<?x32xf32>
  // CHECK: stablehlo.logistic %[[CXP]]
  // CHECK: stablehlo.dynamic_broadcast_in_dim %[[CXP]], %{{.*}}, dims = [0, 1]
  // CHECK: stablehlo.dynamic_broadcast_in_dim
  // CHECK: stablehlo.multiply
  // CHECK: return
  func.func @main_swish_runtime_expansion(%arg0: tensor<?x64xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<32xf32>) -> tensor<?x32xf32> attributes {tf.arg_names = ["model/input_xp:0", "model/dense_xp/kernel:0", "model/dense_xp/bias:0"]} {
    %batch_xp = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x64xf32>) -> tensor<i32> loc("model/dense_xp/Shape")
    %bv_xp = stablehlo.reshape %batch_xp : (tensor<i32>) -> tensor<1xi32> loc("model/dense_xp/ShapeReshape")
    %w_xp = stablehlo.constant dense<32> : tensor<1xi32> loc("model/dense_xp/ShapeConst")
    %shape_xp = stablehlo.concatenate %bv_xp, %w_xp, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32> loc("model/dense_xp/ShapeConcat")
    %dot_xp = stablehlo.dot %arg0, %arg1, precision = [DEFAULT, DEFAULT] : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32> loc("model/dense_xp/MatMul")
    %bias_xp = stablehlo.dynamic_broadcast_in_dim %arg2, %shape_xp, dims = [1] : (tensor<32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_xp/bias_bcast")
    %add_xp = stablehlo.add %dot_xp, %bias_xp : tensor<?x32xf32> loc("model/dense_xp/add")
    %target_xp = stablehlo.constant dense<[2, 32]> : tensor<2xi32>
    %sig_xp = stablehlo.logistic %add_xp : tensor<?x32xf32> loc("model/dense_xp/sigmoid")
    %bc_a_xp = stablehlo.dynamic_broadcast_in_dim %add_xp, %target_xp, dims = [0, 1] : (tensor<?x32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_xp/bc_a")
    %bc_s_xp = stablehlo.dynamic_broadcast_in_dim %sig_xp, %target_xp, dims = [0, 1] : (tensor<?x32xf32>, tensor<2xi32>) -> tensor<?x32xf32> loc("model/dense_xp/bc_s")
    %swish_xp = stablehlo.multiply %bc_a_xp, %bc_s_xp : tensor<?x32xf32> loc("model/dense_xp/swish")
    return %swish_xp : tensor<?x32xf32>
  }

  // Main kernel: signature (rhs, bias, scale, shift, dynamic lhs) -> relu output;
  // aux (shape chain / three weight broadcasts / relu zero) and members
  // (dot/add/mul/add/maximum) all live in the kernel; context v3 contract:
  // fusion.pattern=matmul_add_mul_add_relu, args 4 fixed + 1 dynamic,
  // kernel_arg_order empty (context-allocated outputs), outputs=tail:0.
  // CHECK: func.func private @fused_matmul_add_mul_add_relu_{{[0-9a-fA-F]+}}(%{{.*}}: tensor<400x400xf32>, %{{.*}}: tensor<400xf32>, %{{.*}}: tensor<400xf32>, %{{.*}}: tensor<400xf32>, %{{.*}}: tensor<?x400xf32>) -> tensor<?x400xf32> attributes {annc.execution_mode = "jit", annc.kernel, fusion.metadata =
  // CHECK-SAME: abi = "annc_context_v3"
  // CHECK-SAME: role = "fixed"
  // CHECK-SAME: role = "fixed"
  // CHECK-SAME: role = "fixed"
  // CHECK-SAME: role = "fixed"
  // CHECK-SAME: role = "dynamic"
  // CHECK-SAME: execution_mode = "jit"
  // CHECK-SAME: kernel_arg_order = []
  // CHECK-SAME: kernel_name = "fused_matmul_add_mul_add_relu_{{[0-9a-fA-F]+}}"
  // CHECK-SAME: role = "output"
  // CHECK-SAME: tf_name = "model/dense_1/relu:0"
  // CHECK-SAME: symbolic_signature = ""
  // CHECK-SAME: template_fingerprint = "
  // CHECK-SAME: tf.name = "annc_fused_model_dense_1_relu"
  // CHECK-SAME: fusion.pattern = "matmul_add_mul_add_relu", llvm.emit_c_interface}
  // Kernel body in dependency order: the dot lands first (carrying the
  // V1-shaped candidate plan for backend folding), shape chains/broadcasts
  // interleave, the relu zero pads in, then maximum precedes the return.
  // CHECK: stablehlo.dot %{{.*}}, %{{.*}}, precision = [DEFAULT, DEFAULT] {annc.gemm.epilogue.candidate = {output_role = "main_d", steps = [{broadcast = "n", input = 1 : i64, opcode = "add"}, {broadcast = "n", input = 1 : i64, opcode = "mul"}, {broadcast = "n", input = 1 : i64, opcode = "add"}, {broadcast = "scalar", input = 0 : i64, limit = -1.000000e+00 : f32, opcode = "relu"}], terminal_view = "identity", version = 1 : i64}} : (tensor<?x400xf32>, tensor<400x400xf32>) -> tensor<?x400xf32>
  // CHECK: stablehlo.get_dimension_size %{{.*}}, dim = 0
  // CHECK: stablehlo.concatenate
  // CHECK: stablehlo.add
  // CHECK: stablehlo.multiply
  // CHECK: stablehlo.add
  // CHECK: stablehlo.constant dense<0.000000e+00>
  // CHECK: stablehlo.maximum
  // CHECK: return %{{.*}} : tensor<?x400xf32>

  // Truncated-site kernel: members stop at add (pattern=matmul_add); the
  // (lhs, rhs, bias)。
  // CHECK: func.func private @fused_matmul_add_{{[0-9a-fA-F]+}}(%{{.*}}: tensor<64x32xf32>, %{{.*}}: tensor<32xf32>, %{{.*}}: tensor<?x64xf32>) -> tensor<?x32xf32> attributes {annc.execution_mode = "jit", annc.kernel,
  // CHECK-SAME: kernel_arg_order = []
  // CHECK-SAME: tf.name = "annc_fused_model_dense_t_add"
  // The truncated-site dot carries a single-step candidate (add).
  // CHECK: stablehlo.dot %{{.*}}, %{{.*}}, precision = [DEFAULT, DEFAULT] {annc.gemm.epilogue.candidate = {output_role = "main_d", steps = [{broadcast = "n", input = 1 : i64, opcode = "add"}], terminal_view = "identity", version = 1 : i64}} : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32>
  // CHECK: stablehlo.add
  // CHECK: return

  // Swish kernel: dot + add + swish members; the candidate carries the add
  // step (broadcast n) followed by the unary swish step (broadcast scalar);
  // the logistic and multiply are cloned into the kernel body.
  // CHECK: func.func private @fused_matmul_add_swish_{{[0-9a-fA-F]+}}(%{{.*}}: tensor<64x32xf32>, %{{.*}}: tensor<32xf32>, %{{.*}}: tensor<?x64xf32>) -> tensor<?x32xf32> attributes {annc.execution_mode = "jit", annc.kernel,
  // CHECK-SAME: fusion.pattern = "matmul_add_swish"
  // CHECK: stablehlo.dot %{{.*}}, %{{.*}}, precision = [DEFAULT, DEFAULT] {annc.gemm.epilogue.candidate = {output_role = "main_d", steps = [{broadcast = "n", input = 1 : i64, opcode = "add"}, {broadcast = "scalar", input = 0 : i64, opcode = "swish"}], terminal_view = "identity", version = 1 : i64}} : (tensor<?x64xf32>, tensor<64x32xf32>) -> tensor<?x32xf32>
  // CHECK: stablehlo.add
  // CHECK: stablehlo.logistic
  // CHECK: stablehlo.multiply
  // CHECK: return

  // Legalized swish kernel: same candidate plan; the identity broadcasts
  // and their shape scaffolding are cloned into the kernel as aux ops.
  // CHECK: func.func private @fused_matmul_add_swish_{{[0-9a-fA-F]+}}
  // CHECK-SAME: fusion.pattern = "matmul_add_swish"
  // CHECK: stablehlo.dot %{{.*}}, %{{.*}}, precision = [DEFAULT, DEFAULT] {annc.gemm.epilogue.candidate = {output_role = "main_d", steps = [{broadcast = "n", input = 1 : i64, opcode = "add"}, {broadcast = "scalar", input = 0 : i64, opcode = "swish"}], terminal_view = "identity", version = 1 : i64}}
  // CHECK: stablehlo.add
  // CHECK: stablehlo.logistic
  // CHECK: stablehlo.dynamic_broadcast_in_dim
  // CHECK: stablehlo.multiply
  // CHECK: return

  // basic (ANNC_GEMM=1): bare dot only; the tail consumes the call result.
  // GEMM-BASIC-LABEL: func.func @main(
  // GEMM-BASIC: %[[C:.*]] = call @fused_matmul_{{[0-9a-fA-F]+}}(%arg1, %arg0) : (tensor<400x400xf32>, tensor<?x400xf32>) -> tensor<?x400xf32>
  // GEMM-BASIC: stablehlo.add %[[C]]
  // GEMM-BASIC: stablehlo.multiply
  // GEMM-BASIC: stablehlo.maximum
  // GEMM-BASIC: return
  // GEMM-BASIC-NOT: fused_matmul_add_mul_add_relu

  // off (default/0): untouched.
  // GEMM-OFF-LABEL: func.func @main(
  // GEMM-OFF: stablehlo.dot
  // GEMM-OFF-NOT: fused_matmul

}
