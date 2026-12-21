#include <type_traits>
#include <hip/hip_runtime.h>
#include <executorch/extension/llm/cache/gpu_mask.h>

using namespace muse_mask;

static __global__ void generate(const Cell* cells, int used, int queries, Target t) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= t.keys) return;
  for (int i = blockIdx.y; i < queries; i += gridDim.y) {
    static_cast<uint16_t*>(t.data)[size_t(i) * t.keys + j] =
        bias(cells, used, i, t.first + j, t.window, t.ring_rows);
  }
}

static __global__ void generate_tree(const Cell* cells, int used, int queries, TreeTarget tree) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y;
  const Target& t = tree.target;
  if (j < t.keys)
    static_cast<uint16_t*>(t.data)[size_t(i) * t.keys + j] =
        tree_bias(cells, used, queries, i, t.first + j, tree);
}

// Synchronous boundary like ggml_backend_tensor_set. No dependency on
// private ggml stream layout or on pointers retained by HIP graph capture.
struct Scratch {
  Cell* ptr = nullptr;
  size_t bytes = 0;
  hipStream_t stream = nullptr;
  int device = -1;
  ~Scratch() {
    if (stream) {
      int old;
      if (hipGetDevice(&old) != hipSuccess || hipSetDevice(device) != hipSuccess) return;
      (void)hipStreamDestroy(stream);
      if (ptr) (void)hipFree(ptr);
      (void)hipSetDevice(old);
    }
  }
};

#define CHECK(call) do { hipError_t e = (call); if (e != hipSuccess) return e; } while (0)
template<class T> static hipError_t fill(int device, const Cell* src, int used, int queries,
                       const T* targets, int count) {
  static thread_local Scratch devices[64];
  auto& s = devices[device];
  if (!s.stream) {
    CHECK(hipStreamCreateWithFlags(&s.stream, hipStreamNonBlocking));
    s.device = device;
  }
  if (s.device != device) return hipErrorInvalidDevice;
  const size_t bytes = (size_t(used) + queries) * sizeof(Cell);
  if (bytes > s.bytes) {
    if (s.ptr) CHECK(hipFree(s.ptr));
    s.ptr = nullptr;
    s.bytes = 0;
    const size_t capacity = bytes < 1048576 ? 1048576 : bytes;
    CHECK(hipMalloc(reinterpret_cast<void**>(&s.ptr), capacity));
    s.bytes = capacity;
  }
  CHECK(hipMemcpyAsync(s.ptr, src, bytes, hipMemcpyHostToDevice, s.stream));
  hipError_t status = hipSuccess;
  for (int n = 0; n < count; ++n) {
    if constexpr (std::is_same_v<T, TreeTarget>) {
      dim3 grid((targets[n].target.keys + 255u) / 256u, queries);
      generate_tree<<<grid, 256, 0, s.stream>>>(s.ptr, used, queries, targets[n]);
    } else {
      const Target t = targets[n];
      dim3 grid((t.keys + 255u) / 256u, queries < 65535 ? queries : 65535);
      generate<<<grid, 256, 0, s.stream>>>(s.ptr, used, queries, t);
    }
    status = hipGetLastError();
    if (status != hipSuccess) break;
  }
  const auto done = hipStreamSynchronize(s.stream);
  return status == hipSuccess ? done : status;
}

extern "C" int muse_mask_fill_v2(int device, const Cell* src, int used, int queries,
                                 const Target* targets, int count) {
  if (device < 0 || device >= 64) return hipErrorInvalidDevice;
  int old;
  CHECK(hipGetDevice(&old));
  CHECK(hipSetDevice(device));
  const auto result = fill(device, src, used, queries, targets, count);
  CHECK(hipSetDevice(old));
  return result;
}

extern "C" int muse_mask_fill_tree_v1(int device, const Cell* src, int used, int queries,
                                 const TreeTarget* targets, int count) {
  if (device < 0 || device >= 64) return hipErrorInvalidDevice;
  if (!src || !targets || count <= 0 || used < 0 || queries < 1 || queries > tree_limit)
    return hipErrorInvalidValue;
  int old;
  CHECK(hipGetDevice(&old));
  CHECK(hipSetDevice(device));
  const auto result = fill(device, src, used, queries, targets, count);
  CHECK(hipSetDevice(old));
  return result;
}
