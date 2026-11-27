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
