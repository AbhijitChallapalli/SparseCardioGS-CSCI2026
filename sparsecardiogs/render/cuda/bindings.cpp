#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> sparse_volumetric_forward_cuda(
    torch::Tensor means,
    torch::Tensor intensities,
    torch::Tensor inverse_covariances,
    torch::Tensor origin,
    torch::Tensor linear,
    torch::Tensor world_to_index,
    int64_t shape_x,
    int64_t shape_y,
    int64_t shape_z,
    double support_sigma);

std::vector<torch::Tensor> sparse_volumetric_backward_cuda(
    torch::Tensor grad_numerator,
    torch::Tensor grad_density,
    torch::Tensor means,
    torch::Tensor intensities,
    torch::Tensor inverse_covariances,
    torch::Tensor origin,
    torch::Tensor linear,
    torch::Tensor world_to_index,
    int64_t shape_x,
    int64_t shape_y,
    int64_t shape_z,
    double support_sigma);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("forward", &sparse_volumetric_forward_cuda, "Sparse volumetric forward (CUDA)");
  module.def("backward", &sparse_volumetric_backward_cuda, "Sparse volumetric backward (CUDA)");
}
