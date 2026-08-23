#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @main(%arg0: tensor<16x8xi8>, %arg1: tensor<4x16xi8>, %arg2: tensor<1x8xf32>) -> tensor<1x4xf32> {
    %cst = arith.constant -1.280000e+02 : f32
    %cst_0 = arith.constant 1.270000e+02 : f32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense_resource<torch_tensor_4_torch.float32> : tensor<4xf32>
    %cst_3 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
    %c-127_i8 = arith.constant -127 : i8
    %c127_i8 = arith.constant 127 : i8
    %cst_4 = arith.constant -1.900000e+01 : f32
    %cst_5 = arith.constant 0.0275068283 : f32
    %c-128_i8 = arith.constant -128 : i8
    %c-19_i32 = arith.constant -19 : i32
    %cst_6 = arith.constant 7.6496642909873458E-5 : f64
    %cst_7 = arith.constant 0.0092645986 : f32
    %c-128_i32 = arith.constant -128 : i32
    %cst_8 = arith.constant 1.805091789526547E-5 : f64
    %cst_9 = arith.constant -4.000000e+00 : f32
    %cst_10 = arith.constant 0.00654849131 : f32
    %c-4_i32 = arith.constant -4 : i32
    %0 = tensor.empty() : tensor<16x8xi8>
    %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0 : tensor<16x8xi8>) outs(%0 : tensor<16x8xi8>) {
    ^bb0(%in: i8, %out: i8):
      %32 = arith.cmpi slt, %in, %c-127_i8 : i8
      %33 = arith.select %32, %c-127_i8, %in : i8
      %34 = arith.cmpi sge, %33, %c127_i8 : i8
      %35 = arith.select %34, %c127_i8, %33 : i8
      linalg.yield %35 : i8
    } -> tensor<16x8xi8>
    %2 = tensor.empty() : tensor<4x16xi8>
    %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg1 : tensor<4x16xi8>) outs(%2 : tensor<4x16xi8>) {
    ^bb0(%in: i8, %out: i8):
      %32 = arith.cmpi slt, %in, %c-127_i8 : i8
      %33 = arith.select %32, %c-127_i8, %in : i8
      %34 = arith.cmpi sge, %33, %c127_i8 : i8
      %35 = arith.select %34, %c127_i8, %33 : i8
      linalg.yield %35 : i8
    } -> tensor<4x16xi8>
    %4 = tensor.empty() : tensor<1x8xi8>
    %5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg2 : tensor<1x8xf32>) outs(%4 : tensor<1x8xi8>) {
    ^bb0(%in: f32, %out: i8):
      %32 = arith.divf %in, %cst_5 : f32
      %33 = math.roundeven %32 : f32
      %34 = arith.addf %33, %cst_4 : f32
      %35 = arith.maximumf %34, %cst : f32
      %36 = arith.minimumf %35, %cst_0 : f32
      %37 = arith.fptosi %36 : f32 to i8
      linalg.yield %37 : i8
    } -> tensor<1x8xi8>
    %6 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<1x8xi8>) outs(%4 : tensor<1x8xi8>) {
    ^bb0(%in: i8, %out: i8):
      %32 = arith.cmpi slt, %in, %c-128_i8 : i8
      %33 = arith.select %32, %c-128_i8, %in : i8
      %34 = arith.cmpi sge, %33, %c127_i8 : i8
      %35 = arith.select %34, %c127_i8, %33 : i8
      linalg.yield %35 : i8
    } -> tensor<1x8xi8>
    %7 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%6 : tensor<1x8xi8>) outs(%4 : tensor<1x8xi8>) {
    ^bb0(%in: i8, %out: i8):
      %32 = arith.cmpi slt, %in, %c-128_i8 : i8
      %33 = arith.select %32, %c-128_i8, %in : i8
      %34 = arith.cmpi sge, %33, %c127_i8 : i8
      %35 = arith.select %34, %c127_i8, %33 : i8
      linalg.yield %35 : i8
    } -> tensor<1x8xi8>
    %8 = tensor.empty() : tensor<8x16xi8>
    %transposed = linalg.transpose ins(%1 : tensor<16x8xi8>) outs(%8 : tensor<8x16xi8>) permutation = [1, 0] 
    %9 = tensor.empty() : tensor<1x16xi32>
    %10 = linalg.fill ins(%c0_i32 : i32) outs(%9 : tensor<1x16xi32>) -> tensor<1x16xi32>
    %11 = linalg.quantized_matmul ins(%7, %transposed, %c-19_i32, %c0_i32 : tensor<1x8xi8>, tensor<8x16xi8>, i32, i32) outs(%10 : tensor<1x16xi32>) -> tensor<1x16xi32>
    %12 = tensor.empty() : tensor<1x16xf32>
    %13 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%11 : tensor<1x16xi32>) outs(%12 : tensor<1x16xf32>) {
    ^bb0(%in: i32, %out: f32):
      %32 = arith.sitofp %in : i32 to f32
      %33 = arith.truncf %cst_6 : f64 to f32
      %34 = arith.mulf %32, %33 : f32
      linalg.yield %34 : f32
    } -> tensor<1x16xf32>
    %14 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%13, %cst_3 : tensor<1x16xf32>, tensor<16xf32>) outs(%12 : tensor<1x16xf32>) {
    ^bb0(%in: f32, %in_12: f32, %out: f32):
      %32 = arith.addf %in, %in_12 : f32
      linalg.yield %32 : f32
    } -> tensor<1x16xf32>
    %15 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%14 : tensor<1x16xf32>) outs(%12 : tensor<1x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %32 = arith.cmpf ugt, %in, %cst_1 : f32
      %33 = arith.select %32, %in, %cst_1 : f32
      linalg.yield %33 : f32
    } -> tensor<1x16xf32>
    %16 = tensor.empty() : tensor<1x16xi8>
    %17 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<1x16xf32>) outs(%16 : tensor<1x16xi8>) {
    ^bb0(%in: f32, %out: i8):
      %32 = arith.divf %in, %cst_7 : f32
      %33 = math.roundeven %32 : f32
      %34 = arith.addf %33, %cst : f32
      %35 = arith.maximumf %34, %cst : f32
      %36 = arith.minimumf %35, %cst_0 : f32
      %37 = arith.fptosi %36 : f32 to i8
      linalg.yield %37 : i8
    } -> tensor<1x16xi8>
    %18 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%17 : tensor<1x16xi8>) outs(%16 : tensor<1x16xi8>) {
    ^bb0(%in: i8, %out: i8):
      %32 = arith.cmpi slt, %in, %c-128_i8 : i8
      %33 = arith.select %32, %c-128_i8, %in : i8
      %34 = arith.cmpi sge, %33, %c127_i8 : i8
      %35 = arith.select %34, %c127_i8, %33 : i8
      linalg.yield %35 : i8
    } -> tensor<1x16xi8>
    %19 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%18 : tensor<1x16xi8>) outs(%16 : tensor<1x16xi8>) {
    ^bb0(%in: i8, %out: i8):
      %32 = arith.cmpi slt, %in, %c-128_i8 : i8
      %33 = arith.select %32, %c-128_i8, %in : i8
      %34 = arith.cmpi sge, %33, %c127_i8 : i8
      %35 = arith.select %34, %c127_i8, %33 : i8
      linalg.yield %35 : i8
    } -> tensor<1x16xi8>
    %20 = tensor.empty() : tensor<16x4xi8>
    %transposed_11 = linalg.transpose ins(%3 : tensor<4x16xi8>) outs(%20 : tensor<16x4xi8>) permutation = [1, 0] 
    %21 = tensor.empty() : tensor<1x4xi32>
    %22 = linalg.fill ins(%c0_i32 : i32) outs(%21 : tensor<1x4xi32>) -> tensor<1x4xi32>
    %23 = linalg.quantized_matmul ins(%19, %transposed_11, %c-128_i32, %c0_i32 : tensor<1x16xi8>, tensor<16x4xi8>, i32, i32) outs(%22 : tensor<1x4xi32>) -> tensor<1x4xi32>
    %24 = tensor.empty() : tensor<1x4xf32>
    %25 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%23 : tensor<1x4xi32>) outs(%24 : tensor<1x4xf32>) {
    ^bb0(%in: i32, %out: f32):
      %32 = arith.sitofp %in : i32 to f32
      %33 = arith.truncf %cst_8 : f64 to f32
      %34 = arith.mulf %32, %33 : f32
      linalg.yield %34 : f32
    } -> tensor<1x4xf32>
    %26 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%25, %cst_2 : tensor<1x4xf32>, tensor<4xf32>) outs(%24 : tensor<1x4xf32>) {
    ^bb0(%in: f32, %in_12: f32, %out: f32):
      %32 = arith.addf %in, %in_12 : f32
      linalg.yield %32 : f32
    } -> tensor<1x4xf32>
    %27 = tensor.empty() : tensor<1x4xi8>
    %28 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%26 : tensor<1x4xf32>) outs(%27 : tensor<1x4xi8>) {
    ^bb0(%in: f32, %out: i8):
      %32 = arith.divf %in, %cst_10 : f32
      %33 = math.roundeven %32 : f32
      %34 = arith.addf %33, %cst_9 : f32
      %35 = arith.maximumf %34, %cst : f32
      %36 = arith.minimumf %35, %cst_0 : f32
      %37 = arith.fptosi %36 : f32 to i8
      linalg.yield %37 : i8
    } -> tensor<1x4xi8>
    %29 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%28 : tensor<1x4xi8>) outs(%27 : tensor<1x4xi8>) {
    ^bb0(%in: i8, %out: i8):
      %32 = arith.cmpi slt, %in, %c-128_i8 : i8
      %33 = arith.select %32, %c-128_i8, %in : i8
      %34 = arith.cmpi sge, %33, %c127_i8 : i8
      %35 = arith.select %34, %c127_i8, %33 : i8
      linalg.yield %35 : i8
    } -> tensor<1x4xi8>
    %30 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%29 : tensor<1x4xi8>) outs(%27 : tensor<1x4xi8>) {
    ^bb0(%in: i8, %out: i8):
      %32 = arith.cmpi slt, %in, %c-128_i8 : i8
      %33 = arith.select %32, %c-128_i8, %in : i8
      %34 = arith.cmpi sge, %33, %c127_i8 : i8
      %35 = arith.select %34, %c127_i8, %33 : i8
      linalg.yield %35 : i8
    } -> tensor<1x4xi8>
    %31 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%30 : tensor<1x4xi8>) outs(%24 : tensor<1x4xf32>) {
    ^bb0(%in: i8, %out: f32):
      %32 = arith.extsi %in : i8 to i32
      %33 = arith.subi %32, %c-4_i32 : i32
      %34 = arith.sitofp %33 : i32 to f32
      %35 = arith.mulf %34, %cst_10 : f32
      linalg.yield %35 : f32
    } -> tensor<1x4xf32>
    return %31 : tensor<1x4xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_4_torch.float32: "0x0400000070CEBBBCF47B1BBEEEDE113E2AF4593E",
      torch_tensor_16_torch.float32: "0x04000000FDC17DBD5B85903E1DFA923ECD7597BDB7B19E3E4E2A93BE8580943E4752113ED3595BBD0C0168BE55CACCBD2B9496BD74B9B03E85711ABDF5BC563EF56DAA3E"
    }
  }
#-}
