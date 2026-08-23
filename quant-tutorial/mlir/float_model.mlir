#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @main(%arg0: tensor<1x8xf32>) -> tensor<1x4xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense_resource<torch_tensor_4_torch.float32> : tensor<4xf32>
    %cst_1 = arith.constant dense_resource<torch_tensor_4_16_torch.float32> : tensor<4x16xf32>
    %cst_2 = arith.constant dense_resource<torch_tensor_16_8_torch.float32> : tensor<16x8xf32>
    %cst_3 = arith.constant dense_resource<torch_tensor_16_torch.float32> : tensor<16xf32>
    %0 = tensor.empty() : tensor<8x16xf32>
    %transposed = linalg.transpose ins(%cst_2 : tensor<16x8xf32>) outs(%0 : tensor<8x16xf32>) permutation = [1, 0] 
    %1 = tensor.empty() : tensor<1x16xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<1x16xf32>) -> tensor<1x16xf32>
    %3 = linalg.matmul ins(%arg0, %transposed : tensor<1x8xf32>, tensor<8x16xf32>) outs(%2 : tensor<1x16xf32>) -> tensor<1x16xf32>
    %4 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%3, %cst_3 : tensor<1x16xf32>, tensor<16xf32>) outs(%1 : tensor<1x16xf32>) {
    ^bb0(%in: f32, %in_5: f32, %out: f32):
      %11 = arith.addf %in, %in_5 : f32
      linalg.yield %11 : f32
    } -> tensor<1x16xf32>
    %5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<1x16xf32>) outs(%1 : tensor<1x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %11 = arith.cmpf ugt, %in, %cst : f32
      %12 = arith.select %11, %in, %cst : f32
      linalg.yield %12 : f32
    } -> tensor<1x16xf32>
    %6 = tensor.empty() : tensor<16x4xf32>
    %transposed_4 = linalg.transpose ins(%cst_1 : tensor<4x16xf32>) outs(%6 : tensor<16x4xf32>) permutation = [1, 0] 
    %7 = tensor.empty() : tensor<1x4xf32>
    %8 = linalg.fill ins(%cst : f32) outs(%7 : tensor<1x4xf32>) -> tensor<1x4xf32>
    %9 = linalg.matmul ins(%5, %transposed_4 : tensor<1x16xf32>, tensor<16x4xf32>) outs(%8 : tensor<1x4xf32>) -> tensor<1x4xf32>
    %10 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%9, %cst_0 : tensor<1x4xf32>, tensor<4xf32>) outs(%7 : tensor<1x4xf32>) {
    ^bb0(%in: f32, %in_5: f32, %out: f32):
      %11 = arith.addf %in, %in_5 : f32
      linalg.yield %11 : f32
    } -> tensor<1x4xf32>
    return %10 : tensor<1x4xf32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_4_torch.float32: "0x0400000042930C3E10B70FBD2A6C1EBEC0A0A93B",
      torch_tensor_4_16_torch.float32: "0x040000000E8A06BE0031D23B72103F3EF48AC5BDA45E67BE987C03BE963167BE5811D1BD44C8C5BD7A0215BE3C4E06BE705E6E3DA07CF8BDA09B5DBCCAA57CBEC084F53D58EE27BE60BF12BC82C81A3E587B46BD401345BD20EAB5BD806B8DBBA02C473D58E3DCBD9CEDBA3D50E3CBBD446E49BE205E1DBEBA6837BED08BCC3DD8F0723D60F402BE30315E3DFCE1023E92FF013EC8671B3E546AFF3DB46570BE9C4804BECA5573BE44F040BE749ED83DAC65A53DF86353BDBE59093E24F90ABE088F4F3D1C147A3E209B3B3C00B125BEA0A21A3D505AA6BD7ADE0C3E60F4473C545194BDF0C0633D24810D3E2CDB143E60A74EBCC804953D1451F83DFA7E1ABE80D63C3D",
      torch_tensor_16_8_torch.float32: "0x04000000EBB1AA3D2527D93C6522913CB90192BE95413E3EED7BB8BC043087BC69CE56BEDA70B03D86B72F3D49CE7FBE19AAA23EBBEBA5BE26FD8EBBA25B87BD9323963EB938ECBDC2328F3D84800D3E011D763EAFE9553E36DE4EBED6C69FBD392A8B3E7B10A73E7FE6413D04E7833E89CA6FBE1663AC3D8FFF5E3B70B4543DA5124B3EB67019BE3A6C793E2079133E912E053DA8CAF33A331C06BD151DB03EC7C688BD8AA691BEDF51BD3D3FC8AEBE1C3AA73EA88F81BE9017573EBA00293E17012F3E352067BECD3A4E3D291AAFBEFB92A63DB9917ABCD40C0FBECB83773D85E7483EF4D58C3EED61853E0A4D0B3E7357813E384A77BEC0AD0F3D5A48163DCC2E4F3D70275C3EEFD44FBEA7B68CBECA2051BE9180B43D73CED33C201090BCC82FE2BD45CF6ABE1529DE3D4C234DBE9FBF623E2364543EF5457B3EE897B2BEF1BD5CBEF693AEBE3DB19CBE8299B03E04381CBD94DA0C3ECB7354BEA6A79CBE393D853E8ACBB4BE4428773D8520BFBDBFFE87BE9A82AF3E374568BEFEEA96BE328D8B3EBC44E9BDF32FD7BDA643C4BD893E09BED2D937BE21D9BD3C5CAA413E8CFA70BEAEB0BFBC5A05AB3ED3C08ABD0D10F7BD0807A5BE6B5A25BD6F3D453E79112EBD6A4F9DBE478576BB21467C3ED95088BE9062893EA082B13ECFEEA0BE5BCCDFBC97391B3D418293BE88DFA6BE61468E3E2F8B86BE026D783C5BAD17BED322B13D",
      torch_tensor_16_torch.float32: "0x040000008F2E933E2EE59C3EAF729C3D03C6DB3C67118EBE5782263E3B5983BEB8935BBD6C03973EBA53673E9DC2303EDDBE763EF5CC163EC5E52E3EE903A43CD6B5DBBD"
    }
  }
#-}
