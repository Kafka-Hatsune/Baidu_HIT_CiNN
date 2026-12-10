// Verify C500 cooperative launch and grid synchronization independently of CINN.
// Build with mxcc -x maca -O2 probe_cooperative_launch.cu -o probe_cooperative_launch
#include <mc_runtime.h>
#include <maca_cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(mcError_t status, const char* operation) {
  if (status != mcSuccess) {
    std::fprintf(stderr, "%s: %d %s\n", operation, int(status), mcGetErrorString(status));
    std::exit(1);
  }
}

__global__ void __launch_bounds__(1024, 2) grid_probe(
    int* partial, int* sums, int* valid, int use_sync) {
  int block = blockIdx.x + gridDim.x * blockIdx.y;
  int count = gridDim.x * gridDim.y;
  auto grid = cooperative_groups::this_grid();
  if (threadIdx.x == 0) {
    valid[block] = grid.is_valid();
    if (block == count - 1) {
      unsigned long long start = clock64();
      while (clock64() - start < 1000000ULL) {}
    }
    partial[block] = block + 1;
  }
  __syncthreads();
  if (use_sync) grid.sync();
  if (threadIdx.x == 0) {
    int sum = 0;
    for (int i = 0; i < count; ++i) sum += partial[i];
    sums[block] = sum;
  }
}

int main() {
  check(mcSetDevice(0), "set_device");
  mcDeviceProp_t prop{};
  check(mcGetDeviceProperties(&prop, 0), "get_properties");
  int coop = -1;
  check(mcDeviceGetAttribute(&coop, mcDeviceAttributeCooperativeLaunch, 0), "get_coop_attribute");
  std::printf("{\"kind\":\"device\",\"name\":\"%s\",\"cooperative_attribute\":%d,"
              "\"cooperative_property\":%d,\"sm_count\":%d,\"max_threads_per_sm\":%d,"
              "\"max_threads_per_block\":%d,\"warp_size\":%d}\n",
              prop.name, coop, prop.cooperativeLaunch, prop.multiProcessorCount,
              prop.maxThreadsPerMultiProcessor, prop.maxThreadsPerBlock, prop.warpSize);
  struct Case { const char* name; int x, y, threads, coop, sync; };
  Case cases[] = {
      {"ordinary_without_sync", 8, 1, 128, 0, 0},
      {"cooperative_without_sync", 8, 1, 128, 1, 0},
      {"cooperative_with_sync", 8, 1, 128, 1, 1},
      {"bn_grid_cooperative_with_sync", 128, 4, 1024, 1, 1},
  };
  for (const auto& c : cases) {
    int n = c.x * c.y;
    int *partial, *sums, *valid;
    check(mcMalloc(&partial, n * sizeof(int)), "malloc_partial");
    check(mcMalloc(&sums, n * sizeof(int)), "malloc_sums");
    check(mcMalloc(&valid, n * sizeof(int)), "malloc_valid");
    int active = 0;
    check(mcOccupancyMaxActiveBlocksPerMultiprocessor(&active, grid_probe, c.threads, 0), "occupancy");
    for (int repeat = 0; repeat < 5; ++repeat) {
      check(mcMemset(partial, 0, n * sizeof(int)), "clear_partial");
      check(mcMemset(sums, 0, n * sizeof(int)), "clear_sums");
      check(mcMemset(valid, 0, n * sizeof(int)), "clear_valid");
      int use_sync = c.sync;
      void* args[] = {&partial, &sums, &valid, &use_sync};
      mcError_t launched = c.coop
          ? mcLaunchCooperativeKernel((void*)grid_probe, dim3(c.x, c.y), dim3(c.threads), args, 0, nullptr)
          : mcLaunchKernel((void*)grid_probe, dim3(c.x, c.y), dim3(c.threads), args, 0, nullptr);
      int bad = -1, valid_count = -1;
      mcError_t synced = mcSuccess;
      if (launched == mcSuccess) {
        synced = mcDeviceSynchronize();
        check(synced, "synchronize");
        std::vector<int> host(n), group(n);
        check(mcMemcpy(host.data(), sums, n * sizeof(int), mcMemcpyDeviceToHost), "copy_sums");
        check(mcMemcpy(group.data(), valid, n * sizeof(int), mcMemcpyDeviceToHost), "copy_valid");
        bad = 0; valid_count = 0;
        for (int i = 0; i < n; ++i) {
          bad += host[i] != n * (n + 1) / 2;
          valid_count += group[i] == 1;
        }
      }
      std::printf("{\"kind\":\"case\",\"case\":\"%s\",\"repeat\":%d,\"blocks\":%d,"
                  "\"threads\":%d,\"resident_limit\":%d,\"launch_status\":%d,"
                  "\"launch_error\":\"%s\",\"sync_status\":%d,\"bad_sums\":%d,\"valid_grid_blocks\":%d}\n",
                  c.name, repeat + 1, n, c.threads, active * prop.multiProcessorCount,
                  int(launched), mcGetErrorString(launched), int(synced), bad, valid_count);
      std::fflush(stdout);
      if (launched != mcSuccess) { mcGetLastError(); break; }
    }
    check(mcFree(partial), "free_partial");
    check(mcFree(sums), "free_sums");
    check(mcFree(valid), "free_valid");
  }
}
