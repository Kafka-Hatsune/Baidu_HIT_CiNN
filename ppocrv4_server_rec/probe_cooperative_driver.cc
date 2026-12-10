// A small cu-bridge Driver API adapter for isolated generated-kernel replay.
#include <cuda.h>
#include <cstdint>

extern "C" {
int probe_driver_init(int* cooperative, int* sm_count) {
  CUdevice device;
  CUcontext context;
  CUresult status = cuInit(0);
  if (status != CUDA_SUCCESS) return status;
  if ((status = cuDeviceGet(&device, 0)) != CUDA_SUCCESS) return status;
  if ((status = cuDevicePrimaryCtxRetain(&context, device)) != CUDA_SUCCESS) return status;
  if ((status = cuCtxSetCurrent(context)) != CUDA_SUCCESS) return status;
  if ((status = cuDeviceGetAttribute(cooperative, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device)) != CUDA_SUCCESS) return status;
  return cuDeviceGetAttribute(sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
}
int probe_load(const char* path, const char* name, void** module, void** function) {
  CUmodule loaded;
  CUfunction kernel;
  CUresult status = cuModuleLoad(&loaded, path);
  if (status != CUDA_SUCCESS) return status;
  if ((status = cuModuleGetFunction(&kernel, loaded, name)) != CUDA_SUCCESS) return status;
  *module = (void*)loaded;
  *function = (void*)kernel;
  return 0;
}
int probe_alloc(uint64_t bytes, uint64_t* pointer) {
  CUdeviceptr allocated;
  CUresult status = cuMemAlloc(&allocated, bytes);
  *pointer = (uint64_t)allocated;
  return status;
}
int probe_h2d(uint64_t pointer, const void* source, uint64_t bytes) {
  return cuMemcpyHtoD((CUdeviceptr)pointer, source, bytes);
}
int probe_d2h(void* target, uint64_t pointer, uint64_t bytes) {
  return cuMemcpyDtoH(target, (CUdeviceptr)pointer, bytes);
}
int probe_occupancy(void* function, int threads, int shared, int* active, int* registers) {
  CUresult status = cuFuncGetAttribute(registers, CU_FUNC_ATTRIBUTE_NUM_REGS, (CUfunction)function);
  if (status != CUDA_SUCCESS) return status;
  return cuOccupancyMaxActiveBlocksPerMultiprocessor(active, (CUfunction)function, threads, shared);
}
int probe_launch(void* function, int x, int y, int threads, int shared, void** args, int cooperative) {
  if (cooperative) {
    return cuLaunchCooperativeKernel((CUfunction)function, x, y, 1, threads, 1, 1, shared, nullptr, args);
  }
  return cuLaunchKernel((CUfunction)function, x, y, 1, threads, 1, 1, shared, nullptr, args, nullptr);
}
int probe_sync() { return cuCtxSynchronize(); }
int probe_free(uint64_t pointer) { return cuMemFree((CUdeviceptr)pointer); }
int probe_unload(void* module) { return cuModuleUnload((CUmodule)module); }
const char* probe_error(int status) {
  const char* message = nullptr;
  cuGetErrorString((CUresult)status, &message);
  return message ? message : "unknown";
}
}
