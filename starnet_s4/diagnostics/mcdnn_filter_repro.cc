// Raw mcDNN backward filter, without importing Paddle or using CINN.
#include <cstdio>
#include <mcr/mc_runtime.h>
#include <mcdnn/mcdnn.h>

#define CHECK(call)                                                      \
  do {                                                                   \
    int rc = static_cast<int>(call);                                     \
    if (rc != 0) {                                                       \
      std::fprintf(stderr, "line %d: %s failed (%d)\n", __LINE__, #call, rc); \
      return rc;                                                         \
    }                                                                    \
  } while (0)

extern "C" int backward(const float* x, const float* dy, float* result,
                        const int* dims, int repeats, int* meta) {
  int n = dims[0], c = dims[1], h = dims[2], w = dims[3];
  int k = dims[4], r = dims[5], s = dims[6], oh = dims[7], ow = dims[8];
  size_t xb = sizeof(float) * n * c * h * w, yb = sizeof(float) * n * k * oh * ow;
  size_t wb = sizeof(float) * k * c * r * s, workspace_bytes = 0;
  CHECK(mcSetDevice(0));
  mcdnnHandle_t handle;
  mcdnnTensorDescriptor_t xd, yd;
  mcdnnFilterDescriptor_t fd;
  mcdnnConvolutionDescriptor_t cd;
  CHECK(mcdnnCreate(&handle));
  CHECK(mcdnnCreateTensorDescriptor(&xd));
  CHECK(mcdnnCreateTensorDescriptor(&yd));
  CHECK(mcdnnCreateFilterDescriptor(&fd));
  CHECK(mcdnnCreateConvolutionDescriptor(&cd));
  CHECK(mcdnnSetTensor4dDescriptor(xd, MCDNN_TENSOR_NCHW, MCDNN_DATA_FLOAT, n, c, h, w));
  CHECK(mcdnnSetTensor4dDescriptor(yd, MCDNN_TENSOR_NCHW, MCDNN_DATA_FLOAT, n, k, oh, ow));
  CHECK(mcdnnSetFilter4dDescriptor(fd, MCDNN_DATA_FLOAT, MCDNN_TENSOR_NCHW, k, c, r, s));
  CHECK(mcdnnSetConvolution2dDescriptor(cd, dims[9], dims[10], dims[11], dims[12],
                                      dims[13], dims[14], MCDNN_CROSS_CORRELATION, MCDNN_DATA_FLOAT));
  CHECK(mcdnnSetConvolutionMathType(cd, MCDNN_FMA_MATH));
  constexpr auto algo = MCDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
  constexpr int count = MCDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT;
  mcdnnConvolutionBwdFilterAlgoPerf_t perf[count]{};
  int returned = 0;
  int status = mcdnnGetConvolutionBackwardFilterAlgorithm_v7(
      handle, xd, yd, cd, fd, count, &returned, perf);
  meta[0] = status;
  meta[1] = returned;
  if (!status) {
    for (int i = 0; i < returned && i < count; ++i) {
      std::printf("v7 algo=%d status=%d determinism=%d math=%d workspace=%zu\n",
                  perf[i].algo, perf[i].status, perf[i].determinism, perf[i].mathType, perf[i].memory);
      if (perf[i].algo == algo && perf[i].status == MCDNN_STATUS_SUCCESS) {
        meta[2] = perf[i].determinism;
        meta[3] = perf[i].mathType;
      }
    }
  }
  CHECK(mcdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, algo, &workspace_bytes));
  std::printf("requested algo=%d math=%d workspace=%zu\n", algo, MCDNN_FMA_MATH, workspace_bytes);
  void *gx, *gy, *gw, *workspace = nullptr;
  CHECK(mcMalloc(&gx, xb));
  CHECK(mcMalloc(&gy, yb));
  CHECK(mcMalloc(&gw, wb));
  if (workspace_bytes) CHECK(mcMalloc(&workspace, workspace_bytes));
  CHECK(mcMemcpy(gx, x, xb, mcMemcpyHostToDevice));
  CHECK(mcMemcpy(gy, dy, yb, mcMemcpyHostToDevice));
  const float alpha = 1.f, beta = 0.f;
  for (int i = 0; i < repeats; ++i) {
    CHECK(mcMemset(gw, 0, wb));
    if (workspace_bytes) CHECK(mcMemset(workspace, 0, workspace_bytes));
    CHECK(mcdnnConvolutionBackwardFilter(handle, &alpha, xd, gx, yd, gy, cd, algo,
                                        workspace, workspace_bytes, &beta, fd, gw));
    CHECK(mcDeviceSynchronize());
    CHECK(mcMemcpy(result + i * (wb / sizeof(float)), gw, wb, mcMemcpyDeviceToHost));
  }
  if (workspace_bytes) CHECK(mcFree(workspace));
  CHECK(mcFree(gw));
  CHECK(mcFree(gy));
  CHECK(mcFree(gx));
  CHECK(mcdnnDestroyConvolutionDescriptor(cd));
  CHECK(mcdnnDestroyFilterDescriptor(fd));
  CHECK(mcdnnDestroyTensorDescriptor(yd));
  CHECK(mcdnnDestroyTensorDescriptor(xd));
  CHECK(mcdnnDestroy(handle));
  return 0;
}

#ifdef STANDALONE
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

// No framework, weights, Python or external fixtures required.
int main() {
  constexpr int n = 64, c = 1024, k = 256, h = 7, w = 7, trials = 32;
  int dims[] = {n, c, h, w, k, 1, 1, h, w, 0, 0, 1, 1, 1, 1};
  int meta[4] = {-1, -1, -1, -1};
  std::mt19937 rng(123);
  std::vector<float> x(n * c * h * w), dy(n * k * h * w), out(trials * k * c);
  // Fixed multiples of 2^-23 in [-1,1). No device-side RNG.
  auto sample = [&rng]() { return (int(rng() >> 8) - 8388608) * 0x1p-23f; };
  std::generate(x.begin(), x.end(), sample);
  std::generate(dy.begin(), dy.end(), sample);
  int rc = backward(x.data(), dy.data(), out.data(), dims, trials, meta);
  if (rc) return rc;
  int changed = 0;
  float worst = 0;
  for (int t = 0; t < trials; ++t) {
    int count = 0;
    float peak = 0;
    for (int j = 0; j < k * c; ++j) {
      const float v = out[t * k * c + j];
      if (!std::isfinite(v)) return 2;
      count += (v != out[j]);
      peak = std::max(peak, std::abs(v - out[j]));
    }
    std::printf("trial=%d changed_elements=%d max_abs=%.9g\n", t, count, peak);
    changed += (count > 0);
    worst = std::max(worst, peak);
  }
  std::printf("algo1_determinism=%d changed_vs_first=%d/%d max_abs=%.9g\n",
              meta[2], changed, trials - 1, worst);
  return 0;
}
#endif
