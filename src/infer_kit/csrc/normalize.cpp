// Fused uint8 to float32 normalize: one pass over the image instead of four
#include <torch/extension.h>

#include <vector>

torch::Tensor fused_normalize(const torch::Tensor& input, const std::vector<double>& mean,
                              const std::vector<double>& std) {
  TORCH_CHECK(input.scalar_type() == torch::kUInt8, "input must be uint8");
  TORCH_CHECK(input.device().is_cpu(), "input must be on the CPU");
  TORCH_CHECK(input.dim() == 3 || input.dim() == 4, "input must be CHW or NCHW");
  const int64_t channels = input.size(input.dim() - 3);
  TORCH_CHECK(static_cast<int64_t>(mean.size()) == channels, "mean needs one value per channel");
  TORCH_CHECK(static_cast<int64_t>(std.size()) == channels, "std needs one value per channel");

  auto src = input.contiguous();
  auto out = torch::empty(src.sizes(), src.options().dtype(torch::kFloat32));
  if (src.numel() == 0) {
    return out;
  }
  const int64_t plane = src.size(-1) * src.size(-2);
  const int64_t planes = src.numel() / plane;
  // x / 255 then (x - mean) / std folds into x * scale + bias
  std::vector<float> scale(channels), bias(channels);
  for (int64_t c = 0; c < channels; ++c) {
    TORCH_CHECK(std[c] != 0.0, "std must not be zero");
    scale[c] = static_cast<float>(1.0 / (255.0 * std[c]));
    bias[c] = static_cast<float>(-mean[c] / std[c]);
  }
  const uint8_t* in_ptr = src.data_ptr<uint8_t>();
  float* out_ptr = out.data_ptr<float>();
  at::parallel_for(0, planes, 1, [&](int64_t begin, int64_t end) {
    for (int64_t p = begin; p < end; ++p) {
      const float s = scale[p % channels];
      const float b = bias[p % channels];
      const uint8_t* in_plane = in_ptr + p * plane;
      float* out_plane = out_ptr + p * plane;
      for (int64_t i = 0; i < plane; ++i) {
        out_plane[i] = static_cast<float>(in_plane[i]) * s + b;
      }
    }
  });
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_normalize", &fused_normalize, "uint8 CHW or NCHW to normalized float32");
}
