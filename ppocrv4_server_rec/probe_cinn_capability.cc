// Process-local diagnostic for the CINN cooperative-launch capability gate.
// Build: c++ -shared -fPIC -O2 probe_cinn_capability.cc -o capability_probe.so
// Use only in the isolated MetaX reproducer through LD_PRELOAD. This overrides
// the Target capability query for this process, without modifying Paddle files.
// The production patch must change CustomDeviceArch only, not other targets.
#include <atomic>
#include <cstdio>

extern "C" bool probe_cooperative_launch(const void*)
    asm("_ZNK4cinn6common6Target31get_supports_cooperative_launchEv");

extern "C" bool probe_cooperative_launch(const void*) {
  static std::atomic<unsigned> calls{0};
  if (calls.fetch_add(1) == 0) {
    std::fputs("BN_CAPABILITY_PROBE: forcing cooperative launch support false\n",
               stderr);
  }
  return false;
}
