// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// This file implements the experimental KV cache API.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/backends/native/runtime/engine/ggml/GgmlCache.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/runtime/platform/assert.h>
#include <executorch/runtime/platform/log.h>

namespace ptn {

namespace cache = executorch::extension::llm::cache;

namespace {

ggml_type kv_type(int kv_dtype) {
  switch (static_cast<ScalarType>(kv_dtype)) {
    case ScalarType::Float:
      return GGML_TYPE_F32;
    case ScalarType::Half:
      return GGML_TYPE_F16;
    default:
      throw std::invalid_argument(
          "ggml cache: kv_dtype must be Float or Half, got " +
          std::to_string(kv_dtype));
  }
}

// Each layer's storage: kv_dtype unless the config asks for a format. A Q4_1
// layer stores its blocks with kv_quant_impl = auto and its rounded rows in
// kv_dtype with emulated. A layer whose format the engine cannot provide
// refuses the whole cache rather than silently storing floats.
std::vector<GgmlKvPool::LayerType> layer_types(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  const ggml_type floating = kv_type(cfg.kv_dtype);
  const bool emulated = cfg.kv_quant_impl == cache::KVQuantImpl::Emulated;
  std::vector<GgmlKvPool::LayerType> out;
  out.reserve(geometry.layers.size());
  for (size_t i = 0; i < geometry.layers.size(); ++i) {
    const auto storage = cfg.storage_for(i);
    switch (storage) {
      case cache::KVStorage::FP32:
        out.push_back({.storage = floating});
        break;
      case cache::KVStorage::Q4_1:
        out.push_back(
            emulated ? GgmlKvPool::LayerType{floating, GGML_TYPE_Q4_1}
                     : GgmlKvPool::LayerType{GGML_TYPE_Q4_1});
        break;
      case cache::KVStorage::Q4_GS32_ZPF16:
      default:
        throw std::invalid_argument(
            "ggml cache: layer " + std::to_string(i) +
            " requests unsupported KV storage " +
            cache::kv_storage_traits(storage).value().name);
    }
  }
  const auto packed = std::count_if(out.begin(), out.end(), [](const auto& t) {
    return ggml_is_quantized(t.storage);
  });
  const auto emulated_layers =
      std::count_if(out.begin(), out.end(), [](const auto& t) {
        return t.emulate != GGML_TYPE_COUNT;
      });
  if (packed + emulated_layers > 0) {
    ET_LOG(
        Info,
        "ggml cache: %zd of %zu layers store packed quantized K/V, %zd store "
        "emulated quantized K/V in kv_dtype (no memory saving)",
        static_cast<ssize_t>(packed),
        out.size(),
        static_cast<ssize_t>(emulated_layers));
  }
  return out;
}

const cache::CacheGeometry& checked(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  if (!cache::valid(geometry, cfg)) {
    throw std::invalid_argument("ggml cache: invalid geometry or config");
  }
  return geometry;
}

const cache::CacheGeometry& checked_sequence(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  if (checked(geometry, cfg).dflash_block_size) {
    throw std::invalid_argument(
        "ggml cache: DFlash geometry needs a batched cell cache");
  }
  return geometry;
}

// SequenceCache's ring: window + max_write - 1 slots, max_write defaulting to
// the window. Positions below capacity never reach a slot past it.
std::vector<int> ring_rows(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  std::vector<int> out;
  out.reserve(geometry.layers.size());
  for (const cache::LayerGeometry& layer : geometry.layers) {
    const int window = layer.policy.window;
    out.push_back(
        layer.policy.kind == cache::LayerPolicy::Kind::Ring
            ? std::min(
                  window + cfg.max_write.value_or(window) - 1, cfg.capacity)
            : 0);
  }
  return out;
}

} // namespace

GgmlKvPool::GgmlKvPool(
    const cache::CacheGeometry& geometry,
    std::vector<LayerType> types,
    int initial_rows,
    int capacity,
    std::vector<int> ring_rows)
    : geometry_(geometry),
      ring_rows_(std::move(ring_rows)),
      types_(std::move(types)),
      initial_rows_(initial_rows),
      capacity_(capacity) {
  if (capacity_ < 1) {
    throw std::invalid_argument("ggml cache: capacity must be positive");
  }
  initial_rows_ = std::clamp(initial_rows_, 1, capacity_);
  // An all-ring draft already has its full storage. Growing its logical
  // extent must not allocate a second identical pool or invalidate graphs.
  if (std::all_of(ring_rows_.begin(), ring_rows_.end(), [](int n) { return n > 0; })) {
    initial_rows_ = capacity_;
  }
  if (types_.size() != geometry_.layers.size()) {
    throw std::invalid_argument("ggml cache: one storage type per layer");
  }
}

GgmlSequenceCache::GgmlSequenceCache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg)
    : SequenceCache(checked_sequence(geometry, cfg), cfg),
      pool_(
          geometry,
          layer_types(geometry, cfg),
          cfg.initial_capacity,
          cfg.capacity,
          ring_rows(geometry, cfg)) {}

void GgmlKvPool::check_packed_conversions(
    bool gpu,
    bool flash_attention,
    bool f32_attention_kv) const {
  if (!ggml_detail::converts_packed_kv(
          gpu,
          flash_attention,
          f32_attention_kv,
          std::numeric_limits<int64_t>::max())) {
    return;
  }
  for (size_t i = 0; i < types_.size(); ++i) {
    if (!ggml_is_quantized(types_[i].storage)) {
      continue;
    }
    const cache::LayerGeometry& layer = geometry_.layers[i];
    const int64_t rows = ring_rows_[i] > 0 ? ring_rows_[i] : capacity_;
    const int64_t elements =
        rows * layer.n_kv_heads * static_cast<int64_t>(layer.head_dim);
    if (elements > ggml_detail::kMaxQuantizedConversionElements) {
      throw std::invalid_argument(
          "ggml cache: layer " + std::to_string(i) + " holds " +
          std::to_string(elements) + " packed " +
          ggml_type_name(types_[i].storage) +
          " K/V elements (rows x KV heads x head dim), which attention would "
          "convert to floats in one op, more than ggml's conversion indexes (" +
          std::to_string(ggml_detail::kMaxQuantizedConversionElements) +
          "); lower the capacity");
    }
  }
}

bool GgmlKvPool::stores_f32() const {
  return std::all_of(types_.begin(), types_.end(), [](const LayerType& layer) {
    return layer.storage == GGML_TYPE_F32;
  });
}

namespace {

bool has_batched_device_copy(ggml_backend_t backend) {
  const auto reg =
      ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
  if (reg == nullptr) {
    return false;
  }
  const std::string_view name = ggml_backend_reg_name(reg);
  return name == "CUDA" || name == "ROCm";
}

void copy_device_rows(
    const GgmlKvPool::Storage& from_storage,
    const GgmlKvPool::Storage& to_storage) {
  const size_t views = std::accumulate(
      from_storage.layers.begin(),
      from_storage.layers.end(),
      size_t{0},
      [](size_t count, const auto& layer) {
        return count +
            (layer.ring ? 0 : 4 * static_cast<size_t>(layer.k->ne[2]));
      });
  ggml_context_ptr context(ggml_init({
      .mem_size = ggml_tensor_overhead() * (views + 1),
      .mem_buffer = nullptr,
      .no_alloc = true,
  }));
  if (!context) {
    throw std::runtime_error("ggml cache: failed to create copy views");
  }
  auto view = [&](ggml_tensor* tensor, int64_t rows, int64_t head) {
    ggml_tensor* out = ggml_view_2d(
        context.get(),
        tensor,
        tensor->ne[0],
        rows,
        tensor->nb[1],
        static_cast<size_t>(head) * tensor->nb[2]);
    if (ggml_backend_view_init(out) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("ggml cache: failed to bind a copy view");
    }
    return out;
  };
  std::vector<const ggml_tensor*> sources;
  std::vector<ggml_tensor*> destinations;
  for (size_t i = 0; i < from_storage.layers.size(); ++i) {
    const auto& old = from_storage.layers[i];
    // reserve() checks the identical layer count before dispatch.
    // @lint-ignore CLANGTIDY facebook-hte-ParameterUncheckedArrayBounds
    const auto& next = to_storage.layers[i];
    for (const auto& [from, to] :
         {std::pair{old.k, next.k}, std::pair{old.v, next.v}}) {
      if (old.ring) {
        sources.push_back(from);
        destinations.push_back(to);
        continue;
      }
      // The flat layer's head stride grows; copy one old-row prefix per head.
      for (int64_t head = 0; head < from->ne[2]; ++head) {
        sources.push_back(view(from, from->ne[1], head));
        destinations.push_back(view(to, from->ne[1], head));
      }
    }
  }
  // CUDA and ROCm complete the batched copies before returning.
  ggml_backend_tensor_copy_n(
      sources.data(), destinations.data(), sources.size());
}

void copy_host_rows(
    const GgmlKvPool::Storage& from_storage,
    const GgmlKvPool::Storage& to_storage) {
  // Each head's rows are contiguous, but a flat layer's head stride grows with
  // its rows. A ring layer keeps its size, so its rows land where they were.
  std::vector<uint8_t> staging;
  for (size_t i = 0; i < from_storage.layers.size(); ++i) {
    const auto& old = from_storage.layers[i];
    // reserve() checks the identical layer count before dispatch.
    // @lint-ignore CLANGTIDY facebook-hte-ParameterUncheckedArrayBounds
    const auto& next = to_storage.layers[i];
    for (const auto& [from, to] :
         {std::pair{old.k, next.k}, std::pair{old.v, next.v}}) {
      staging.resize(ggml_nbytes(from));
      ggml_backend_tensor_get(from, staging.data(), 0, staging.size());
      const size_t head_bytes = static_cast<size_t>(from->ne[1]) * from->nb[1];
      for (int64_t h = 0; h < from->ne[2]; ++h) {
        ggml_backend_tensor_set(
            to, staging.data() + h * from->nb[2], h * to->nb[2], head_bytes);
      }
    }
  }
}

// Bytes `context`'s tensors take in `buffer_type`, as one allocation.
size_t allocation_bytes(
    ggml_context* context,
    ggml_backend_buffer_type_t buffer_type) {
  const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    throw std::runtime_error("ggml cache: invalid backend buffer alignment");
  }
  constexpr size_t max_bytes = std::numeric_limits<size_t>::max();
  const size_t padding = alignment - 1;
  size_t bytes = 0;
  for (ggml_tensor* tensor = ggml_get_first_tensor(context); tensor != nullptr;
       tensor = ggml_get_next_tensor(context, tensor)) {
    const size_t raw = ggml_backend_buft_get_alloc_size(buffer_type, tensor);
    if (raw > max_bytes - padding) {
      throw ResourceExhausted("ggml cache: aligned K/V allocation overflows");
    }
    const size_t aligned = (raw + padding) & ~padding;
    if (aligned > max_bytes - bytes) {
      throw ResourceExhausted("ggml cache: total K/V allocation overflows");
    }
    bytes += aligned;
  }
  return bytes;
}

// A growth that cannot double takes a multiple of this many rows.
constexpr int kGrowthRowStep = 64;

ggml_backend_dev_t gpu_allocation_device(ggml_backend_t backend) {
  ggml_backend_dev_t device = ggml_backend_get_device(backend);
  if (device == nullptr) {
    return nullptr;
  }
  const enum ggml_backend_dev_type type = ggml_backend_dev_type(device);
  return type == GGML_BACKEND_DEVICE_TYPE_GPU ||
          type == GGML_BACKEND_DEVICE_TYPE_IGPU
      ? device
      : nullptr;
}

constexpr char kKvReserveEnv[] = "MUSE_VRAM_RESERVE_MIB";

size_t configured_kv_reserve_bytes() {
  const char* value = std::getenv(kKvReserveEnv);
  if (value == nullptr) {
    return 0;
  }
  constexpr size_t mib_bytes = size_t{1} << 20;
  const std::string_view text(value);
  size_t mib = 0;
  const char* const end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, mib);
  if (parsed.ec != std::errc{} || parsed.ptr != end ||
      mib > std::numeric_limits<size_t>::max() / mib_bytes) {
    throw std::invalid_argument(
        "ggml cache: MUSE_VRAM_RESERVE_MIB must be a valid unsigned MiB value");
  }
  return mib * mib_bytes;
}

// The free bytes of the backend's actual GPU. An explicitly configured
// reserve requires a usable sample. Preserve the legacy backend fallback
// when no explicit reserve was requested and the device reports no size.
std::optional<size_t> gpu_free_bytes(ggml_backend_t backend) {
  ggml_backend_dev_t device = gpu_allocation_device(backend);
  if (device == nullptr) {
    return std::nullopt;
  }
  size_t free = 0;
  size_t total = 0;
  ggml_backend_dev_memory(device, &free, &total);
  if (total == 0 || free > total) {
    if (std::getenv(kKvReserveEnv) != nullptr) {
      throw ResourceExhausted(
          "ggml cache: GPU memory unavailable for the configured VRAM reserve");
    }
    return std::nullopt;
  }
  return free;
}

} // namespace

GgmlKvPool::~GgmlKvPool() {
  ET_DCHECK_MSG(bindings_.empty(), "a KV pool must outlive its bindings");
}

GgmlKvPool::Binding::~Binding() {
  if (pool_ != nullptr) {
    std::erase(pool_->bindings_, this);
  }
}

void GgmlKvPool::Binding::observe_pool(GgmlKvPool& pool) {
  ET_DCHECK_MSG(pool_ == nullptr, "a KV binding observes one pool");
  pool.bindings_.push_back(this);
  pool_ = &pool;
}

std::shared_ptr<GgmlKvPool::Storage> GgmlKvPool::describe(int rows) const {
  auto next = std::make_shared<Storage>();
  next->rows = rows;

  ggml_init_params params{
      .mem_size = ggml_tensor_overhead() * (2 * geometry_.layers.size() + 1),
      .mem_buffer = nullptr,
      .no_alloc = true,
  };
  next->context.reset(ggml_init(params));
  if (!next->context) {
    throw std::runtime_error("ggml cache: failed to create tensor context");
  }
  for (size_t i = 0; i < geometry_.layers.size(); ++i) {
    const cache::LayerGeometry& layer = geometry_.layers[i];
    Layer out{
        .window = layer.policy.window,
        .ring = ring_rows_[i] > 0,
        .emulate = types_[i].emulate};
    for (ggml_tensor** t : {&out.k, &out.v}) {
      *t = ggml_new_tensor_3d(
          next->context.get(),
          types_[i].storage,
          layer.head_dim,
          ring_rows_[i] > 0 ? ring_rows_[i] : next->rows,
          layer.n_kv_heads);
      ggml_format_name(*t, "kv_cache.%s.%zu", t == &out.k ? "k" : "v", i);
    }
    next->layers.push_back(out);
  }
  return next;
}

std::optional<int> fit_kv_growth_rows(
    int least,
    int most,
    int step,
    size_t room,
    const std::function<size_t(int)>& bytes) {
  if (least <= 0 || most < least || step <= 0) {
    throw std::invalid_argument("ggml cache: invalid K/V growth bounds");
  }
  if (bytes(most) <= room) {
    return most;
  }
  // Multiples of `step` from `least` up to below `most`, searched by bisection.
  int low = 1 + (least - 1) / step;
  int high = (most - 1) / step;
  std::optional<int> fitted;
  while (low <= high) {
    const int middle = low + (high - low) / 2;
    if (bytes(middle * step) <= room) {
      fitted = middle * step;
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  if (!fitted && bytes(least) <= room) {
    fitted = least;
  }
  return fitted;
}

std::shared_ptr<GgmlKvPool::Storage> GgmlKvPool::fit_growth(
    ggml_backend_t backend,
    ggml_backend_buffer_type_t buffer_type,
    int rows,
    std::shared_ptr<Storage> next,
    const GgmlKvGrowthLimit& limit) const {
  const std::optional<size_t> free = gpu_free_bytes(backend);
  if (!free) {
    return next;
  }
  const size_t room =
      *free > limit.headroom_bytes ? *free - limit.headroom_bytes : 0;
  const auto bytes = [&](int n) {
    const std::shared_ptr<Storage> storage =
        n == next->rows ? next : describe(n);
    return allocation_bytes(storage->context.get(), buffer_type);
  };
  const std::optional<int> fitted = *free >= limit.headroom_bytes
      ? fit_kv_growth_rows(rows, next->rows, kGrowthRowStep, room, bytes)
      : std::nullopt;
  if (!fitted) {
    throw ResourceExhausted(
        "ggml cache: growing K/V storage to " + std::to_string(rows) +
        " rows takes " + std::to_string(bytes(rows)) + " of the device's " +
        std::to_string(*free) + " free bytes, leaving less than the " +
        std::to_string(limit.headroom_bytes) + " bytes it must keep");
  }
  if (*fitted == next->rows) {
    return next;
  }
  ET_LOG(
      Info,
      "ggml cache: growing K/V storage to %d rows instead of %d, to keep "
      "%zu bytes free",
      *fitted,
      next->rows,
      limit.headroom_bytes);
  return describe(*fitted);
}

void GgmlKvPool::reserve(
    ggml_backend_t backend,
    int rows,
    const GgmlKvGrowthLimit& limit) {
  ggml_backend_buffer_type_t buffer_type =
      ggml_backend_get_default_buffer_type(backend);
  if (storage_ && buffer_type != buffer_type_) {
    throw std::runtime_error(
        std::string("ggml cache: storage lives in ") +
        ggml_backend_buft_name(buffer_type_) + ", not " +
        ggml_backend_buft_name(buffer_type));
  }
  if (rows < 1) {
    throw std::out_of_range("ggml cache: row count must be positive");
  }
  if (rows > capacity_) {
    throw std::out_of_range(
        "ggml cache: " + std::to_string(rows) +
        " rows exceed the capacity of " + std::to_string(capacity_));
  }
  if (storage_ && rows <= storage_->rows) {
    return;
  }
  int64_t target = storage_ ? storage_->rows : initial_rows_;
  while (target < rows) {
    target *= 2;
  }
  const GgmlKvGrowthLimit effective{.headroom_bytes = std::max(
      limit.headroom_bytes,
      gpu_allocation_device(backend) ? configured_kv_reserve_bytes() : 0)};
  std::shared_ptr<Storage> next =
      describe(static_cast<int>(std::min<int64_t>(target, capacity_)));
  if (storage_) {
    next = fit_growth(backend, buffer_type, rows, std::move(next), effective);
  }
  // Initial rows are never reduced. Free already excludes storage_, which
  // must remain live through copying: admit the whole new buffer, not its
  // incremental size, and never charge the old buffer a second time.
  const auto before = gpu_free_bytes(backend);
  if (before) {
    const size_t bytes = allocation_bytes(next->context.get(), buffer_type);
    if (*before < effective.headroom_bytes ||
        bytes > *before - effective.headroom_bytes) {
      throw ResourceExhausted(
          "ggml cache: K/V storage of " + std::to_string(next->rows) +
          " rows takes " + std::to_string(bytes) + " of the device's " +
          std::to_string(*before) + " free bytes; requires " +
          std::to_string(effective.headroom_bytes) + " bytes left free");
    }
  }
  next->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(
      next->context.get(), buffer_type));
  if (!next->buffer) {
    throw ResourceExhausted(
        "ggml cache: failed to allocate K/V storage of " +
        std::to_string(next->rows) + " rows");
  }
  // Release only uncommitted storage if the actual charge exceeded the
  // estimate or memory changed. The old buffer and its bindings still live.
  const auto after = gpu_free_bytes(backend);
  if ((before && !after) || (after && *after < effective.headroom_bytes)) {
    throw ResourceExhausted(
        "ggml cache: fresh K/V allocation did not preserve " +
        std::to_string(effective.headroom_bytes) + " free device bytes");
  }
  ggml_backend_buffer_clear(next->buffer.get(), 0);

  if (storage_) {
    // Both allocations use this pool's immutable geometry.
    ET_DCHECK_MSG(
        next->layers.size() == storage_->layers.size(),
        "KV growth cannot change the layer count");
    if (has_batched_device_copy(backend)) {
      copy_device_rows(*storage_, *next);
    } else {
      copy_host_rows(*storage_, *next);
    }
    for (Binding* binding : bindings_) {
      binding->invalidate_kv_storage();
    }
  }

  buffer_type_ = buffer_type;
  storage_ = std::move(next);
}

void* GgmlSequenceCache::face(cache::FaceId id) {
  return cache::
      expose<cache::SequenceControl, cache::SequencePlanner, GgmlSequenceCache>(
          this, id);
}

GgmlCellCache::GgmlCellCache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg)
    : CellCache(checked(geometry, cfg), cfg),
      pool_(
          geometry,
          layer_types(geometry, cfg),
          cfg.initial_capacity,
          cfg.capacity,
          [&] {
            const char* opt = std::getenv("MUSE_LOCAL_ROLLING_KV");
            if (!opt || std::string_view(opt) != "1") {
              return std::vector<int>(geometry.layers.size(), 0);
            }
            if (!cfg.max_write) {
              throw std::invalid_argument("rolling KV requires bounded writes");
            }
            auto rows = enable_rolling(*cfg.max_write);
            const auto local = std::find_if(rows.begin(), rows.end(), [](int n) { return n > 0; });
            if (local != rows.end()) {
              ET_LOG(Info, "rolling KV: first local layer %d rows, max write %d, global capacity %d",
                     *local, *cfg.max_write, cfg.capacity);
            }
            return rows;
          }()),
      block_queries_(geometry.dflash_block_size.has_value()) {
  if (block_queries_) {
    mask_query_rows_only();
  } else if (const char* opt = std::getenv("MUSE_EXPERIMENT_SWA_SLICE");
             opt != nullptr && std::string_view(opt) == "1") {
    compact_window_masks();
  }
}

// Snapshots live on the host. Global K/V stays shared via CellCache owners.
namespace {
// Retain at most 256 additional physical rows of a rolling layer per saved
// host image. This changes neither the ring, its precision nor global KV.
int snapshot_rows(const GgmlKvPool::Layer& l) {
  static const bool extra = [] {
    const char* val = std::getenv("MUSE_PREFIX_RETAIN_256");
    return val && std::string_view(val) == "1";
  }();
  return static_cast<int>(std::min<int64_t>(l.k->ne[1], int64_t{l.window} + (extra ? 256 : 0)));
}
}  // namespace

std::shared_ptr<GgmlCellCache::Snapshot> GgmlCellCache::capture(int end) {
  if (!pool_.storage()) {
    throw std::logic_error("rolling KV: no storage to snapshot");
  }
  auto image = std::make_shared<Snapshot>();
  image->end = end;
  image->floor = rewind_floor_[active_];
  size_t size = 0;
  for (const auto& layer : pool_.storage()->layers) {
    if (!layer.ring) continue;
    const int count = std::min(end, snapshot_rows(layer));
    // A replay starting at p needs history [p-W+1,p). Never lower the
    // pre-existing high-water guard, even after a failed or rejected step.
    if (end > count) image->floor = std::max(image->floor, end - count + layer.window - 1);
    for (auto* t : {layer.k, layer.v}) {
      size += count * t->nb[1] * t->ne[2];
    }
  }
  image->bytes.resize(size);
  transfer(*image, false);
  return image;
}

void GgmlCellCache::transfer(Snapshot& image, bool restore) {
  size_t offset = 0;
  for (const auto& layer : pool_.storage()->layers) {
    if (!layer.ring) continue;
    for (auto* t : {layer.k, layer.v}) {
      const int rows = static_cast<int>(t->ne[1]);
      for (int h = 0; h < t->ne[2]; ++h) {
        int p = std::max(0, image.end - snapshot_rows(layer));
        while (p < image.end) {
          const int slot = p % rows;
          const int n = std::min(image.end - p, rows - slot);
          const size_t at = h * t->nb[2] + slot * t->nb[1];
          const size_t bytes = n * t->nb[1];
          auto* data = image.bytes.data() + offset;
          if (restore) {
            ggml_backend_tensor_set(t, data, at, bytes);
          } else {
            ggml_backend_tensor_get(t, data, at, bytes);
          }
          offset += bytes;
          p += n;
        }
      }
    }
  }
}

std::optional<int32_t> GgmlCellCache::seq_clone(
    int32_t src,
    std::optional<int> upto) {
  if (!rolling() || upto == 0) return CellCache::seq_clone(src, upto);
  const int end = upto.value_or(pos(src));
  if (end <= 0 || end > pos(src) || end < rewind_floor_[src]) {
    return std::nullopt;
  }
  // Capture before reserving an id: allocation failure must not leak owners.
  auto image = src == active_ ? capture(end) : saved_[src];
  if (!image || end < image->floor) return std::nullopt;
  auto dst = CellCache::seq_clone(src, end);
  if (dst) {
    rewind_floor_[*dst] = image->floor;
    saved_[*dst] = std::move(image);
  }
  return dst;
}

bool GgmlCellCache::declare_step(const std::vector<int32_t>& ids) {
  if (!CellCache::declare_step(ids)) return false;
  if (!rolling() || active_ == ids.front()) return true;
  const int next = ids.front();
  if (pos(next) && !saved_[next]) {
    throw std::logic_error("rolling KV: missing prefix snapshot");
  }
  if (active_ >= 0 && pos(active_)) {
    auto image = capture(pos(active_));
    rewind_floor_[active_] = image->floor;
    saved_[active_] = std::move(image);
  }
  if (pos(next)) transfer(*saved_[next], true);
  saved_[next].reset();
  active_ = next;
  return true;
}

bool GgmlCellCache::seq_rm(int32_t id) {
  if (!CellCache::seq_rm(id)) return false;
  saved_[id].reset();
  if (id == active_) active_ = -1;
  return true;
}

void GgmlCellCache::clear() {
  CellCache::clear();
  saved_.fill(nullptr);
  active_ = -1;
}

void* GgmlCellCache::face(cache::FaceId id) {
  return cache::expose<cache::BatchControl, cache::CellStepper, GgmlCellCache>(
      this, id);
}

namespace {

// CacheFactory::build reports a null cache as an error, so a cache the engine
// cannot serve comes back as one rather than as an exception.
template <typename CacheT>
cache::CacheBuilder builder() {
  return [](const cache::CacheGeometry& geometry,
            const cache::CacheConfig& cfg) -> std::shared_ptr<cache::Cache> {
    try {
      return std::make_shared<CacheT>(geometry, cfg);
    } catch (const std::exception& error) {
      ET_LOG(Error, "%s", error.what());
      return nullptr;
    }
  };
}

} // namespace

// cppcheck-suppress unusedFunction
void register_ggml_cache_builders() {
  // Registering twice is harmless; the first builder stays.
  (void)cache::CacheFactory::global().register_builder(
      kGgmlCacheBackendId, cache::kind::kSingle, builder<GgmlSequenceCache>());
  for (const char* kind : {cache::kind::kBatched, cache::kind::kBatchedCell}) {
    (void)cache::CacheFactory::global().register_builder(
        kGgmlCacheBackendId, kind, builder<GgmlCellCache>());
  }
}

} // namespace ptn
