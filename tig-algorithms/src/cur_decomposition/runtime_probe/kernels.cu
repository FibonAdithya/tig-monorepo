// Test-only kernel for runtime_probe's gpu_burn_then_save mode.
// Spins `iters` iterations per thread so GPU fuel dominates the cost of one launch.
extern "C" __global__ void probe_spin_kernel(unsigned long long iters, float *sink) {
    float x = 1.0f + (float)threadIdx.x;
    for (unsigned long long i = 0; i < iters; i++) {
        x = x * 1.0000001f + 1e-7f;
    }
    sink[threadIdx.x] = x;
}
