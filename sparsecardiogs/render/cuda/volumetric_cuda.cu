#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <vector>

namespace {

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT(x) TORCH_CHECK((x).scalar_type() == torch::kFloat32, #x " must be float32")

constexpr int kThreads = 256;

__device__ inline bool inverse3x3(const float* matrix, float* inverse) {
  const float a00 = matrix[0];
  const float a01 = matrix[1];
  const float a02 = matrix[2];
  const float a10 = matrix[3];
  const float a11 = matrix[4];
  const float a12 = matrix[5];
  const float a20 = matrix[6];
  const float a21 = matrix[7];
  const float a22 = matrix[8];
  const float c00 = a11 * a22 - a12 * a21;
  const float c01 = a02 * a21 - a01 * a22;
  const float c02 = a01 * a12 - a02 * a11;
  const float c10 = a12 * a20 - a10 * a22;
  const float c11 = a00 * a22 - a02 * a20;
  const float c12 = a02 * a10 - a00 * a12;
  const float c20 = a10 * a21 - a11 * a20;
  const float c21 = a01 * a20 - a00 * a21;
  const float c22 = a00 * a11 - a01 * a10;
  const float determinant = a00 * c00 + a01 * c10 + a02 * c20;
  if (!isfinite(determinant) || fabsf(determinant) <= 1e-20f) {
    return false;
  }
  const float reciprocal = 1.0f / determinant;
  inverse[0] = c00 * reciprocal;
  inverse[1] = c01 * reciprocal;
  inverse[2] = c02 * reciprocal;
  inverse[3] = c10 * reciprocal;
  inverse[4] = c11 * reciprocal;
  inverse[5] = c12 * reciprocal;
  inverse[6] = c20 * reciprocal;
  inverse[7] = c21 * reciprocal;
  inverse[8] = c22 * reciprocal;
  return true;
}

__device__ inline void support_bounds(
    const float* mean,
    const float* inverse_covariance,
    const float* origin,
    const float* world_to_index,
    float support_sigma,
    int shape_x,
    int shape_y,
    int shape_z,
    int* x0,
    int* x1,
    int* y0,
    int* y1,
    int* z0,
    int* z1) {
  float covariance[9];
  if (!inverse3x3(inverse_covariance, covariance)) {
    *x0 = 1;
    *x1 = 0;
    *y0 = 1;
    *y1 = 0;
    *z0 = 1;
    *z1 = 0;
    return;
  }
  float displacement[3];
  for (int row = 0; row < 3; ++row) {
    displacement[row] = mean[row] - origin[row];
  }
  float center[3] = {0.0f, 0.0f, 0.0f};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      center[row] += world_to_index[row * 3 + col] * displacement[col];
    }
  }
  float index_covariance[9] = {0.0f};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      for (int inner = 0; inner < 3; ++inner) {
        for (int final = 0; final < 3; ++final) {
          index_covariance[row * 3 + col] +=
              world_to_index[row * 3 + inner] * covariance[inner * 3 + final] *
              world_to_index[col * 3 + final];
        }
      }
    }
  }
  const float radius_x = support_sigma * sqrtf(fmaxf(index_covariance[0], 0.0f));
  const float radius_y = support_sigma * sqrtf(fmaxf(index_covariance[4], 0.0f));
  const float radius_z = support_sigma * sqrtf(fmaxf(index_covariance[8], 0.0f));
  *x0 = max(0, static_cast<int>(ceilf(center[0] - radius_x)));
  *x1 = min(shape_x - 1, static_cast<int>(floorf(center[0] + radius_x)));
  *y0 = max(0, static_cast<int>(ceilf(center[1] - radius_y)));
  *y1 = min(shape_y - 1, static_cast<int>(floorf(center[1] + radius_y)));
  *z0 = max(0, static_cast<int>(ceilf(center[2] - radius_z)));
  *z1 = min(shape_z - 1, static_cast<int>(floorf(center[2] + radius_z)));
}

__device__ inline bool response_at_voxel(
    int x,
    int y,
    int z,
    const float* mean,
    const float* inverse_covariance,
    const float* origin,
    const float* linear,
    float cutoff_squared,
    float* response,
    float* displacement) {
  float world[3];
  for (int row = 0; row < 3; ++row) {
    world[row] = origin[row] + linear[row * 3] * static_cast<float>(x) +
                 linear[row * 3 + 1] * static_cast<float>(y) +
                 linear[row * 3 + 2] * static_cast<float>(z);
    displacement[row] = world[row] - mean[row];
  }
  float transformed[3] = {0.0f, 0.0f, 0.0f};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      transformed[row] += inverse_covariance[row * 3 + col] * displacement[col];
    }
  }
  float squared_distance = 0.0f;
  for (int axis = 0; axis < 3; ++axis) {
    squared_distance += displacement[axis] * transformed[axis];
  }
  if (!isfinite(squared_distance) || squared_distance > cutoff_squared) {
    return false;
  }
  *response = expf(-0.5f * squared_distance);
  return true;
}

__global__ void sparse_forward_kernel(
    const float* means,
    const float* intensities,
    const float* inverse_covariances,
    const float* origin,
    const float* linear,
    const float* world_to_index,
    int count,
    int shape_x,
    int shape_y,
    int shape_z,
    float support_sigma,
    float* numerator,
    float* density) {
  const int gaussian = blockIdx.x;
  if (gaussian >= count) {
    return;
  }
  const float* mean = means + gaussian * 3;
  const float* inverse_covariance = inverse_covariances + gaussian * 9;
  int x0, x1, y0, y1, z0, z1;
  support_bounds(
      mean,
      inverse_covariance,
      origin,
      world_to_index,
      support_sigma,
      shape_x,
      shape_y,
      shape_z,
      &x0,
      &x1,
      &y0,
      &y1,
      &z0,
      &z1);
  if (x0 > x1 || y0 > y1 || z0 > z1) {
    return;
  }
  const int width_y = y1 - y0 + 1;
  const int width_z = z1 - z0 + 1;
  const int local_count = (x1 - x0 + 1) * width_y * width_z;
  const float cutoff_squared = support_sigma * support_sigma;
  for (int local = threadIdx.x; local < local_count; local += blockDim.x) {
    const int x = x0 + local / (width_y * width_z);
    const int remainder = local % (width_y * width_z);
    const int y = y0 + remainder / width_z;
    const int z = z0 + remainder % width_z;
    float displacement[3];
    float response;
    if (!response_at_voxel(
            x,
            y,
            z,
            mean,
            inverse_covariance,
            origin,
            linear,
            cutoff_squared,
            &response,
            displacement)) {
      continue;
    }
    const int output = (x * shape_y + y) * shape_z + z;
    atomicAdd(numerator + output, response * intensities[gaussian]);
    atomicAdd(density + output, response);
  }
}

__global__ void sparse_backward_kernel(
    const float* grad_numerator,
    const float* grad_density,
    const float* means,
    const float* intensities,
    const float* inverse_covariances,
    const float* origin,
    const float* linear,
    const float* world_to_index,
    int count,
    int shape_x,
    int shape_y,
    int shape_z,
    float support_sigma,
    float* grad_means,
    float* grad_intensities,
    float* grad_inverse_covariances) {
  const int gaussian = blockIdx.x;
  if (gaussian >= count) {
    return;
  }
  const float* mean = means + gaussian * 3;
  const float* inverse_covariance = inverse_covariances + gaussian * 9;
  int x0, x1, y0, y1, z0, z1;
  support_bounds(
      mean,
      inverse_covariance,
      origin,
      world_to_index,
      support_sigma,
      shape_x,
      shape_y,
      shape_z,
      &x0,
      &x1,
      &y0,
      &y1,
      &z0,
      &z1);
  if (x0 > x1 || y0 > y1 || z0 > z1) {
    return;
  }
  const int width_y = y1 - y0 + 1;
  const int width_z = z1 - z0 + 1;
  const int local_count = (x1 - x0 + 1) * width_y * width_z;
  const float cutoff_squared = support_sigma * support_sigma;
  for (int local = threadIdx.x; local < local_count; local += blockDim.x) {
    const int x = x0 + local / (width_y * width_z);
    const int remainder = local % (width_y * width_z);
    const int y = y0 + remainder / width_z;
    const int z = z0 + remainder % width_z;
    float displacement[3];
    float response;
    if (!response_at_voxel(
            x,
            y,
            z,
            mean,
            inverse_covariance,
            origin,
            linear,
            cutoff_squared,
            &response,
            displacement)) {
      continue;
    }
    const int output = (x * shape_y + y) * shape_z + z;
    const float numerator_gradient = grad_numerator[output];
    const float density_gradient = grad_density[output];
    if (numerator_gradient == 0.0f && density_gradient == 0.0f) {
      continue;
    }
    atomicAdd(grad_intensities + gaussian, numerator_gradient * response);
    const float response_gradient =
        numerator_gradient * intensities[gaussian] + density_gradient;
    const float common = response_gradient * response;
    float transformed[3] = {0.0f, 0.0f, 0.0f};
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        transformed[row] += inverse_covariance[row * 3 + col] * displacement[col];
      }
      atomicAdd(grad_means + gaussian * 3 + row, common * transformed[row]);
    }
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        atomicAdd(
            grad_inverse_covariances + gaussian * 9 + row * 3 + col,
            -0.5f * common * displacement[row] * displacement[col]);
      }
    }
  }
}

void check_inputs(
    const torch::Tensor& means,
    const torch::Tensor& intensities,
    const torch::Tensor& inverse_covariances,
    const torch::Tensor& origin,
    const torch::Tensor& linear,
    const torch::Tensor& world_to_index,
    int64_t shape_x,
    int64_t shape_y,
    int64_t shape_z,
    double support_sigma) {
  CHECK_CUDA(means);
  CHECK_CUDA(intensities);
  CHECK_CUDA(inverse_covariances);
  CHECK_CUDA(origin);
  CHECK_CUDA(linear);
  CHECK_CUDA(world_to_index);
  CHECK_CONTIGUOUS(means);
  CHECK_CONTIGUOUS(intensities);
  CHECK_CONTIGUOUS(inverse_covariances);
  CHECK_CONTIGUOUS(origin);
  CHECK_CONTIGUOUS(linear);
  CHECK_CONTIGUOUS(world_to_index);
  CHECK_FLOAT(means);
  CHECK_FLOAT(intensities);
  CHECK_FLOAT(inverse_covariances);
  CHECK_FLOAT(origin);
  CHECK_FLOAT(linear);
  CHECK_FLOAT(world_to_index);
  TORCH_CHECK(means.dim() == 2 && means.size(1) == 3, "means must be [N, 3]");
  TORCH_CHECK(
      intensities.dim() == 2 && intensities.size(0) == means.size(0) &&
          intensities.size(1) == 1,
      "intensities must be [N, 1]");
  TORCH_CHECK(
      inverse_covariances.dim() == 3 && inverse_covariances.size(0) == means.size(0) &&
          inverse_covariances.size(1) == 3 && inverse_covariances.size(2) == 3,
      "inverse_covariances must be [N, 3, 3]");
  TORCH_CHECK(origin.dim() == 1 && origin.size(0) == 3, "origin must be [3]");
  TORCH_CHECK(
      linear.dim() == 2 && linear.size(0) == 3 && linear.size(1) == 3,
      "linear must be [3, 3]");
  TORCH_CHECK(
      world_to_index.dim() == 2 && world_to_index.size(0) == 3 && world_to_index.size(1) == 3,
      "world_to_index must be [3, 3]");
  TORCH_CHECK(shape_x > 0 && shape_y > 0 && shape_z > 0, "output shape must be positive");
  TORCH_CHECK(support_sigma > 0.0, "support_sigma must be positive");
  TORCH_CHECK(
      means.device() == intensities.device() && means.device() == inverse_covariances.device() &&
          means.device() == origin.device() && means.device() == linear.device() &&
          means.device() == world_to_index.device(),
      "all sparse renderer inputs must use one CUDA device");
}

}  // namespace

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
    double support_sigma) {
  check_inputs(
      means,
      intensities,
      inverse_covariances,
      origin,
      linear,
      world_to_index,
      shape_x,
      shape_y,
      shape_z,
      support_sigma);
  const c10::cuda::CUDAGuard device_guard(means.device());
  auto output_options = means.options();
  auto numerator = torch::zeros({shape_x, shape_y, shape_z}, output_options);
  auto density = torch::zeros({shape_x, shape_y, shape_z}, output_options);
  if (means.size(0) == 0) {
    return {numerator, density};
  }
  const dim3 blocks(means.size(0));
  const auto stream = at::cuda::getCurrentCUDAStream(means.get_device());
  sparse_forward_kernel<<<blocks, kThreads, 0, stream>>>(
      means.data_ptr<float>(),
      intensities.data_ptr<float>(),
      inverse_covariances.data_ptr<float>(),
      origin.data_ptr<float>(),
      linear.data_ptr<float>(),
      world_to_index.data_ptr<float>(),
      static_cast<int>(means.size(0)),
      static_cast<int>(shape_x),
      static_cast<int>(shape_y),
      static_cast<int>(shape_z),
      static_cast<float>(support_sigma),
      numerator.data_ptr<float>(),
      density.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {numerator, density};
}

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
    double support_sigma) {
  check_inputs(
      means,
      intensities,
      inverse_covariances,
      origin,
      linear,
      world_to_index,
      shape_x,
      shape_y,
      shape_z,
      support_sigma);
  CHECK_CUDA(grad_numerator);
  CHECK_CUDA(grad_density);
  CHECK_CONTIGUOUS(grad_numerator);
  CHECK_CONTIGUOUS(grad_density);
  CHECK_FLOAT(grad_numerator);
  CHECK_FLOAT(grad_density);
  TORCH_CHECK(
      grad_numerator.dim() == 3 && grad_density.dim() == 3 &&
          grad_numerator.size(0) == shape_x && grad_numerator.size(1) == shape_y &&
          grad_numerator.size(2) == shape_z && grad_density.size(0) == shape_x &&
          grad_density.size(1) == shape_y && grad_density.size(2) == shape_z,
      "output gradients must match the raster shape");
  TORCH_CHECK(
      grad_numerator.device() == means.device() && grad_density.device() == means.device(),
      "output gradients must use the renderer CUDA device");
  const c10::cuda::CUDAGuard device_guard(means.device());
  auto grad_means = torch::zeros_like(means);
  auto grad_intensities = torch::zeros_like(intensities);
  auto grad_inverse_covariances = torch::zeros_like(inverse_covariances);
  if (means.size(0) == 0) {
    return {grad_means, grad_intensities, grad_inverse_covariances};
  }
  const dim3 blocks(means.size(0));
  const auto stream = at::cuda::getCurrentCUDAStream(means.get_device());
  sparse_backward_kernel<<<blocks, kThreads, 0, stream>>>(
      grad_numerator.data_ptr<float>(),
      grad_density.data_ptr<float>(),
      means.data_ptr<float>(),
      intensities.data_ptr<float>(),
      inverse_covariances.data_ptr<float>(),
      origin.data_ptr<float>(),
      linear.data_ptr<float>(),
      world_to_index.data_ptr<float>(),
      static_cast<int>(means.size(0)),
      static_cast<int>(shape_x),
      static_cast<int>(shape_y),
      static_cast<int>(shape_z),
      static_cast<float>(support_sigma),
      grad_means.data_ptr<float>(),
      grad_intensities.data_ptr<float>(),
      grad_inverse_covariances.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_means, grad_intensities, grad_inverse_covariances};
}
