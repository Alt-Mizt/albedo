#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <simd/simd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <errno.h>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace albedo_metalfx {

static constexpr char kShmMagic[8] = {'A', 'L', 'B', 'E', 'D', 'O', '0', '1'};
static constexpr size_t kShmHeaderSize = 32;
static constexpr uint32_t kShmDtypeF32 = 1;
static constexpr uint32_t kShmDtypeU8 = 2;
static constexpr uint32_t kMaxShmDimension = 65536;
static constexpr uint64_t kMaxShmPayloadBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;

static_assert(sizeof(_Float16) == 2, "_Float16 must be 16-bit IEEE 754 half precision");

// -----------------------------------------------------------------------------
// Minimal JSON formatting helpers (guaranteed valid single-line JSON output)
// -----------------------------------------------------------------------------

static std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

static void print_error_json(const std::string& msg) {
    std::printf("{\"ok\": false, \"error\": \"%s\"}\n", json_escape(msg).c_str());
    std::fflush(stdout);
}

static double elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// -----------------------------------------------------------------------------
// IEEE 754 f32 <-> f16 conversion with NaN/Inf/range clamping
// -----------------------------------------------------------------------------

static inline _Float16 float_to_f16(float v) {
    if (!std::isfinite(v)) {
        return static_cast<_Float16>(0.0f);
    }
    if (v > 65504.0f) {
        v = 65504.0f;
    } else if (v < -65504.0f) {
        v = -65504.0f;
    }
    return static_cast<_Float16>(v);
}

static inline float f16_to_float(_Float16 h) {
    float v = static_cast<float>(h);
    return std::isfinite(v) ? v : 0.0f;
}

static inline float sanitize_f32(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

// -----------------------------------------------------------------------------
// ALBEDO01 Binary SHM Frame (zero-copy mmap read + atomic rename write)
// -----------------------------------------------------------------------------

static inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

static inline uint64_t read_u64_le(const uint8_t* p) {
    return static_cast<uint64_t>(read_u32_le(p)) |
           (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

static inline void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static inline void write_u64_le(uint8_t* p, uint64_t v) {
    write_u32_le(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    write_u32_le(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFULL));
}

struct MmapShmFrame {
    void* mapped = nullptr;
    size_t file_size = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    uint32_t dtype = 0;
    uint64_t byte_len = 0;

    MmapShmFrame() = default;
    MmapShmFrame(const MmapShmFrame&) = delete;
    MmapShmFrame& operator=(const MmapShmFrame&) = delete;

    MmapShmFrame(MmapShmFrame&& other) noexcept
        : mapped(other.mapped),
          file_size(other.file_size),
          width(other.width),
          height(other.height),
          channels(other.channels),
          dtype(other.dtype),
          byte_len(other.byte_len) {
        other.mapped = nullptr;
        other.file_size = 0;
    }

    MmapShmFrame& operator=(MmapShmFrame&& other) noexcept {
        if (this != &other) {
            close_mapping();
            mapped = other.mapped;
            file_size = other.file_size;
            width = other.width;
            height = other.height;
            channels = other.channels;
            dtype = other.dtype;
            byte_len = other.byte_len;
            other.mapped = nullptr;
            other.file_size = 0;
        }
        return *this;
    }

    ~MmapShmFrame() {
        close_mapping();
    }

    void close_mapping() {
        if (mapped != nullptr && mapped != MAP_FAILED) {
            ::munmap(mapped, file_size);
        }
        mapped = nullptr;
        file_size = 0;
    }

    const uint8_t* payload_bytes() const {
        return static_cast<const uint8_t*>(mapped) + kShmHeaderSize;
    }

    const float* payload_f32() const {
        return reinterpret_cast<const float*>(payload_bytes());
    }

    const uint8_t* payload_u8() const {
        return payload_bytes();
    }

    bool open_file(const std::string& path, std::string& err) {
        close_mapping();

        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "Failed to open SHM file '" + path + "': " + std::strerror(errno);
            return false;
        }

        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            err = "Failed to stat SHM file '" + path + "': " + std::strerror(errno);
            ::close(fd);
            return false;
        }

        if (st.st_size < static_cast<off_t>(kShmHeaderSize)) {
            err = "SHM file '" + path + "' too small for 32-byte ALBEDO01 header";
            ::close(fd);
            return false;
        }

        const size_t total_size = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, total_size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);

        if (ptr == MAP_FAILED) {
            err = "Failed to mmap SHM file '" + path + "': " + std::strerror(errno);
            return false;
        }

        const uint8_t* hdr = static_cast<const uint8_t*>(ptr);
        if (std::memcmp(hdr, kShmMagic, 8) != 0) {
            ::munmap(ptr, total_size);
            err = "Invalid ALBEDO01 magic in '" + path + "'";
            return false;
        }

        const uint32_t w = read_u32_le(hdr + 8);
        const uint32_t h = read_u32_le(hdr + 12);
        const uint32_t c = read_u32_le(hdr + 16);
        const uint32_t dt = read_u32_le(hdr + 20);
        const uint64_t blen = read_u64_le(hdr + 24);

        if (w == 0 || h == 0 || w > kMaxShmDimension || h > kMaxShmDimension) {
            ::munmap(ptr, total_size);
            err = "Invalid SHM dimensions in '" + path + "'";
            return false;
        }
        if (c < 1 || c > 4) {
            ::munmap(ptr, total_size);
            err = "Unsupported SHM channel count (" + std::to_string(c) + ") in '" + path + "'";
            return false;
        }

        uint64_t elem_size = 0;
        if (dt == kShmDtypeF32) {
            elem_size = 4;
        } else if (dt == kShmDtypeU8) {
            elem_size = 1;
        } else {
            ::munmap(ptr, total_size);
            err = "Unsupported SHM dtype (" + std::to_string(dt) + ") in '" + path + "'";
            return false;
        }

        const uint64_t expected_len =
            static_cast<uint64_t>(w) * static_cast<uint64_t>(h) *
            static_cast<uint64_t>(c) * elem_size;
        if (expected_len > kMaxShmPayloadBytes || blen != expected_len) {
            ::munmap(ptr, total_size);
            err = "SHM byte_len mismatch in '" + path + "'";
            return false;
        }
        if (static_cast<uint64_t>(total_size) != kShmHeaderSize + expected_len) {
            ::munmap(ptr, total_size);
            err = "SHM file size mismatch in '" + path + "'";
            return false;
        }

        mapped = ptr;
        file_size = total_size;
        width = w;
        height = h;
        channels = c;
        dtype = dt;
        byte_len = blen;
        return true;
    }
};

static bool write_all_fd(int fd, const uint8_t* data, size_t len, std::string& err) {
    size_t offset = 0;
    while (offset < len) {
        ssize_t n = ::write(fd, data + offset, len - offset);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = std::string("write failed: ") + std::strerror(errno);
            return false;
        }
        offset += static_cast<size_t>(n);
    }
    return true;
}

static bool write_shm_f32_atomic(
    const std::string& out_path,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    const float* data,
    std::string& err) {
    const uint64_t payload_bytes =
        static_cast<uint64_t>(width) * static_cast<uint64_t>(height) *
        static_cast<uint64_t>(channels) * sizeof(float);

    uint8_t header[kShmHeaderSize];
    std::memcpy(header, kShmMagic, 8);
    write_u32_le(header + 8, width);
    write_u32_le(header + 12, height);
    write_u32_le(header + 16, channels);
    write_u32_le(header + 20, kShmDtypeF32);
    write_u64_le(header + 24, payload_bytes);

    NSString* ns_out_path = [NSString stringWithUTF8String:out_path.c_str()];
    NSString* parent_dir = [ns_out_path stringByDeletingLastPathComponent];
    if (parent_dir && [parent_dir length] > 0) {
        NSError* dir_err = nil;
        if (![[NSFileManager defaultManager] createDirectoryAtPath:parent_dir
                                       withIntermediateDirectories:YES
                                                        attributes:nil
                                                             error:&dir_err]) {
            err = "Failed to create output directory '" +
                  std::string([parent_dir UTF8String]) + "': " +
                  (dir_err ? std::string([[dir_err localizedDescription] UTF8String]) : "unknown");
            return false;
        }
    }

    static uint64_t tmp_seq = 0;
    const std::string tmp_path = out_path + ".tmp." + std::to_string(::getpid()) + "." +
                                 std::to_string(++tmp_seq);

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_TRUNC, 0644);
    if (fd < 0) {
        err = "Failed to create temp SHM file '" + tmp_path + "': " + std::strerror(errno);
        return false;
    }

    bool ok = write_all_fd(fd, header, kShmHeaderSize, err);
    if (ok) {
        ok = write_all_fd(
            fd,
            reinterpret_cast<const uint8_t*>(data),
            static_cast<size_t>(payload_bytes),
            err);
    }

    if (::close(fd) != 0 && ok) {
        err = std::string("close failed on temp SHM file: ") + std::strerror(errno);
        ok = false;
    }

    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }

    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        err = "Failed to atomically rename '" + tmp_path + "' to '" + out_path +
              "': " + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// SHM -> Metal texture upload & readback helpers
// -----------------------------------------------------------------------------

static inline float sample_channel(const MmapShmFrame& frame, size_t pixel_index, uint32_t ch) {
    const size_t idx = pixel_index * frame.channels + ch;
    if (frame.dtype == kShmDtypeF32) {
        return frame.payload_f32()[idx];
    }
    return static_cast<float>(frame.payload_u8()[idx]) * (1.0f / 255.0f);
}

static bool upload_rgba16f(
    const MmapShmFrame& frame,
    id<MTLTexture> tex,
    bool flip_y,
    float default_alpha,
    std::vector<_Float16>& scratch,
    std::string& err) {
    if (frame.channels != 4 && frame.channels != 3) {
        err = "Expected 3 or 4 channels for RGBA16Float texture, got " +
              std::to_string(frame.channels);
        return false;
    }
    const uint32_t w = frame.width;
    const uint32_t h = frame.height;
    scratch.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);

    if (frame.dtype == kShmDtypeF32 && frame.channels == 4) {
        const float* src = frame.payload_f32();
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const float* src_row = src + static_cast<size_t>(src_y) * w * 4;
            _Float16* dst_row = scratch.data() + static_cast<size_t>(y) * w * 4;
            const size_t n = static_cast<size_t>(w) * 4;
            for (size_t i = 0; i < n; ++i) {
                dst_row[i] = float_to_f16(src_row[i]);
            }
        }
    } else {
        const _Float16 alpha_h = float_to_f16(default_alpha);
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const size_t row_px = static_cast<size_t>(src_y) * w;
            _Float16* dst_row = scratch.data() + static_cast<size_t>(y) * w * 4;
            for (uint32_t x = 0; x < w; ++x) {
                const size_t px = row_px + x;
                dst_row[x * 4 + 0] = float_to_f16(sample_channel(frame, px, 0));
                dst_row[x * 4 + 1] = float_to_f16(sample_channel(frame, px, 1));
                dst_row[x * 4 + 2] = float_to_f16(sample_channel(frame, px, 2));
                dst_row[x * 4 + 3] = (frame.channels == 4)
                                         ? float_to_f16(sample_channel(frame, px, 3))
                                         : alpha_h;
            }
        }
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    [tex replaceRegion:region
           mipmapLevel:0
             withBytes:scratch.data()
           bytesPerRow:static_cast<NSUInteger>(w) * 4 * sizeof(_Float16)];
    return true;
}

static bool upload_r32f(
    const MmapShmFrame& frame,
    id<MTLTexture> tex,
    bool flip_y,
    std::vector<float>& scratch,
    std::string& err) {
    if (frame.channels < 1 || frame.channels > 4) {
        err = "Expected 1..4 channels for R32Float texture, got " +
              std::to_string(frame.channels);
        return false;
    }
    const uint32_t w = frame.width;
    const uint32_t h = frame.height;
    scratch.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

    if (frame.dtype == kShmDtypeF32) {
        const float* src = frame.payload_f32();
        const uint32_t stride = frame.channels;
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const float* src_row = src + static_cast<size_t>(src_y) * w * stride;
            float* dst_row = scratch.data() + static_cast<size_t>(y) * w;
            for (uint32_t x = 0; x < w; ++x) {
                dst_row[x] = sanitize_f32(src_row[static_cast<size_t>(x) * stride]);
            }
        }
    } else {
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const size_t row_px = static_cast<size_t>(src_y) * w;
            float* dst_row = scratch.data() + static_cast<size_t>(y) * w;
            for (uint32_t x = 0; x < w; ++x) {
                dst_row[x] = sanitize_f32(sample_channel(frame, row_px + x, 0));
            }
        }
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    [tex replaceRegion:region
           mipmapLevel:0
             withBytes:scratch.data()
           bytesPerRow:static_cast<NSUInteger>(w) * sizeof(float)];
    return true;
}

static bool upload_rg16f(
    const MmapShmFrame& frame,
    id<MTLTexture> tex,
    bool flip_y,
    std::vector<_Float16>& scratch,
    std::string& err) {
    if (frame.channels < 2 || frame.channels > 4) {
        err = "Expected 2..4 channels for RG16Float texture, got " +
              std::to_string(frame.channels);
        return false;
    }
    const uint32_t w = frame.width;
    const uint32_t h = frame.height;
    scratch.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 2);

    if (frame.dtype == kShmDtypeF32) {
        const float* src = frame.payload_f32();
        const uint32_t stride = frame.channels;
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const float* src_row = src + static_cast<size_t>(src_y) * w * stride;
            _Float16* dst_row = scratch.data() + static_cast<size_t>(y) * w * 2;
            for (uint32_t x = 0; x < w; ++x) {
                const size_t sidx = static_cast<size_t>(x) * stride;
                dst_row[x * 2 + 0] = float_to_f16(src_row[sidx + 0]);
                dst_row[x * 2 + 1] = float_to_f16(src_row[sidx + 1]);
            }
        }
    } else {
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const size_t row_px = static_cast<size_t>(src_y) * w;
            _Float16* dst_row = scratch.data() + static_cast<size_t>(y) * w * 2;
            for (uint32_t x = 0; x < w; ++x) {
                const size_t px = row_px + x;
                dst_row[x * 2 + 0] = float_to_f16(sample_channel(frame, px, 0));
                dst_row[x * 2 + 1] = float_to_f16(sample_channel(frame, px, 1));
            }
        }
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    [tex replaceRegion:region
           mipmapLevel:0
             withBytes:scratch.data()
           bytesPerRow:static_cast<NSUInteger>(w) * 2 * sizeof(_Float16)];
    return true;
}

static bool upload_r16f(
    const MmapShmFrame& frame,
    id<MTLTexture> tex,
    bool flip_y,
    std::vector<_Float16>& scratch,
    std::string& err) {
    if (frame.channels < 1 || frame.channels > 4) {
        err = "Expected 1..4 channels for R16Float texture, got " +
              std::to_string(frame.channels);
        return false;
    }
    const uint32_t w = frame.width;
    const uint32_t h = frame.height;
    scratch.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

    if (frame.dtype == kShmDtypeF32) {
        const float* src = frame.payload_f32();
        const uint32_t stride = frame.channels;
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const float* src_row = src + static_cast<size_t>(src_y) * w * stride;
            _Float16* dst_row = scratch.data() + static_cast<size_t>(y) * w;
            for (uint32_t x = 0; x < w; ++x) {
                dst_row[x] = float_to_f16(src_row[static_cast<size_t>(x) * stride]);
            }
        }
    } else {
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const size_t row_px = static_cast<size_t>(src_y) * w;
            _Float16* dst_row = scratch.data() + static_cast<size_t>(y) * w;
            for (uint32_t x = 0; x < w; ++x) {
                dst_row[x] = float_to_f16(sample_channel(frame, row_px + x, 0));
            }
        }
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    [tex replaceRegion:region
           mipmapLevel:0
             withBytes:scratch.data()
           bytesPerRow:static_cast<NSUInteger>(w) * sizeof(_Float16)];
    return true;
}

static void readback_rgba16f_to_f32(
    id<MTLTexture> shared_tex,
    uint32_t width,
    uint32_t height,
    bool flip_y,
    bool force_opaque_alpha,
    std::vector<float>& out_rgba) {
    std::vector<_Float16> raw(static_cast<size_t>(width) * static_cast<size_t>(height) * 4);
    MTLRegion region = MTLRegionMake2D(0, 0, width, height);
    [shared_tex getBytes:raw.data()
             bytesPerRow:static_cast<NSUInteger>(width) * 4 * sizeof(_Float16)
              fromRegion:region
             mipmapLevel:0];

    out_rgba.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 4);
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t dst_y = flip_y ? (height - 1 - y) : y;
        const _Float16* src_row = raw.data() + static_cast<size_t>(y) * width * 4;
        float* dst_row = out_rgba.data() + static_cast<size_t>(dst_y) * width * 4;
        for (uint32_t x = 0; x < width; ++x) {
            dst_row[x * 4 + 0] = f16_to_float(src_row[x * 4 + 0]);
            dst_row[x * 4 + 1] = f16_to_float(src_row[x * 4 + 1]);
            dst_row[x * 4 + 2] = f16_to_float(src_row[x * 4 + 2]);
            dst_row[x * 4 + 3] = force_opaque_alpha ? 1.0f : f16_to_float(src_row[x * 4 + 3]);
        }
    }
}

static id<MTLTexture> make_texture_2d(
    id<MTLDevice> dev,
    MTLPixelFormat fmt,
    uint32_t width,
    uint32_t height,
    MTLStorageMode storage,
    MTLTextureUsage usage) {
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.storageMode = storage;
    desc.usage = usage;
    return [dev newTextureWithDescriptor:desc];
}

static double command_buffer_gpu_ms(
    id<MTLCommandBuffer> cb,
    double fallback_wall_ms) {
    const double start_s = cb.GPUStartTime;
    const double end_s = cb.GPUEndTime;
    if (start_s > 0.0 && end_s >= start_s) {
        return (end_s - start_s) * 1000.0;
    }
    return fallback_wall_ms;
}

// -----------------------------------------------------------------------------
// Persistent MetalFX device, command queue, and bounded scaler cache
// -----------------------------------------------------------------------------

static constexpr size_t kMaxCachedScalers = 2;

struct SpatialCacheKey {
    uint32_t in_w = 0;
    uint32_t in_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    MTLFXSpatialScalerColorProcessingMode color_mode = MTLFXSpatialScalerColorProcessingModeHDR;

    bool operator==(const SpatialCacheKey& o) const {
        return in_w == o.in_w && in_h == o.in_h && out_w == o.out_w && out_h == o.out_h &&
               color_mode == o.color_mode;
    }
};

struct SpatialCacheEntry {
    SpatialCacheKey key;
    id<MTLFXSpatialScaler> scaler = nil;
    id<MTLTexture> in_tex = nil;
    id<MTLTexture> out_tex = nil;
    id<MTLTexture> readback_tex = nil;
};

struct DenoisedCacheKey {
    uint32_t in_w = 0;
    uint32_t in_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;

    bool operator==(const DenoisedCacheKey& o) const {
        return in_w == o.in_w && in_h == o.in_h && out_w == o.out_w && out_h == o.out_h;
    }
};

struct DenoisedCacheEntry {
    DenoisedCacheKey key;
    id<MTLTexture> color_tex = nil;
    id<MTLTexture> depth_tex = nil;
    id<MTLTexture> motion_tex = nil;
    id<MTLTexture> diffuse_tex = nil;
    id<MTLTexture> specular_tex = nil;
    id<MTLTexture> normal_tex = nil;
    id<MTLTexture> roughness_tex = nil;
    id<MTLTexture> out_tex = nil;
    id<MTLTexture> readback_tex = nil;
    id scaler_obj = nil;  // holds id<MTLFXTemporalDenoisedScaler> under macOS 26+
};

struct MetalFXContext {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    std::string dev_name = "unknown";
    std::deque<SpatialCacheEntry> spatial_cache;
    std::deque<DenoisedCacheEntry> denoised_cache;
    std::vector<_Float16> scratch_f16;
    std::vector<float> scratch_f32;
    std::vector<float> out_rgba;

    bool init(std::string& err) {
        if (dev && queue) {
            return true;
        }
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            err = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        queue = [dev newCommandQueue];
        if (!queue) {
            err = "Failed to create MTLCommandQueue";
            return false;
        }
        dev_name = dev.name ? std::string([dev.name UTF8String]) : "unknown";
        return true;
    }

    SpatialCacheEntry* get_or_create_spatial(
        const SpatialCacheKey& key,
        bool& cache_hit,
        std::string& err) {
        for (auto& entry : spatial_cache) {
            if (entry.key == key) {
                cache_hit = true;
                return &entry;
            }
        }
        cache_hit = false;

        if (![MTLFXSpatialScalerDescriptor supportsDevice:dev]) {
            err = "MTLFXSpatialScaler is not supported on this Metal device";
            return nullptr;
        }

        MTLFXSpatialScalerDescriptor* desc = [[MTLFXSpatialScalerDescriptor alloc] init];
        desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
        desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
        desc.inputWidth = key.in_w;
        desc.inputHeight = key.in_h;
        desc.outputWidth = key.out_w;
        desc.outputHeight = key.out_h;
        desc.colorProcessingMode = key.color_mode;

        id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:dev];
        if (!scaler) {
            err = "Failed to create MTLFXSpatialScaler (check dimensions/scale factor)";
            return nullptr;
        }

        SpatialCacheEntry entry;
        entry.key = key;
        entry.scaler = scaler;
        entry.in_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.colorTextureUsage | MTLTextureUsageShaderRead);
        entry.out_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.out_w,
            key.out_h,
            MTLStorageModePrivate,
            scaler.outputTextureUsage | MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite);
        entry.readback_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.out_w,
            key.out_h,
            MTLStorageModeShared,
            MTLTextureUsageShaderRead);

        if (!entry.in_tex || !entry.out_tex || !entry.readback_tex) {
            err = "Failed to allocate Metal textures for spatial scaling";
            return nullptr;
        }

        if (spatial_cache.size() >= kMaxCachedScalers) {
            spatial_cache.pop_front();
        }
        spatial_cache.push_back(std::move(entry));
        return &spatial_cache.back();
    }

    API_AVAILABLE(macos(26.0))
    DenoisedCacheEntry* get_or_create_denoised(
        const DenoisedCacheKey& key,
        bool& cache_hit,
        std::string& err) {
        for (auto& entry : denoised_cache) {
            if (entry.key == key) {
                cache_hit = true;
                return &entry;
            }
        }
        cache_hit = false;

        if (![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:dev]) {
            err = "MTLFXTemporalDenoisedScaler is not supported on this Metal device";
            return nullptr;
        }

        MTLFXTemporalDenoisedScalerDescriptor* desc =
            [[MTLFXTemporalDenoisedScalerDescriptor alloc] init];
        desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
        desc.depthTextureFormat = MTLPixelFormatR32Float;
        desc.motionTextureFormat = MTLPixelFormatRG16Float;
        desc.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
        desc.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
        desc.normalTextureFormat = MTLPixelFormatRGBA16Float;
        desc.roughnessTextureFormat = MTLPixelFormatR16Float;
        desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
        desc.inputWidth = key.in_w;
        desc.inputHeight = key.in_h;
        desc.outputWidth = key.out_w;
        desc.outputHeight = key.out_h;
        desc.autoExposureEnabled = NO;
        desc.requiresSynchronousInitialization = YES;

        id<MTLFXTemporalDenoisedScaler> scaler = [desc newTemporalDenoisedScalerWithDevice:dev];
        if (!scaler) {
            const float min_scale =
                [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:dev];
            const float max_scale =
                [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:dev];
            char msg_buf[256];
            std::snprintf(
                msg_buf,
                sizeof(msg_buf),
                "Failed to create MTLFXTemporalDenoisedScaler for %ux%u -> %ux%u "
                "(device supported scale range: %.2fx..%.2fx)",
                key.in_w,
                key.in_h,
                key.out_w,
                key.out_h,
                min_scale,
                max_scale);
            err = msg_buf;
            return nullptr;
        }

        DenoisedCacheEntry entry;
        entry.key = key;
        entry.scaler_obj = scaler;
        entry.color_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.colorTextureUsage | MTLTextureUsageShaderRead);
        entry.depth_tex = make_texture_2d(
            dev,
            MTLPixelFormatR32Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.depthTextureUsage | MTLTextureUsageShaderRead);
        entry.motion_tex = make_texture_2d(
            dev,
            MTLPixelFormatRG16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.motionTextureUsage | MTLTextureUsageShaderRead);
        entry.diffuse_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.diffuseAlbedoTextureUsage | MTLTextureUsageShaderRead);
        entry.specular_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.specularAlbedoTextureUsage | MTLTextureUsageShaderRead);
        entry.normal_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.normalTextureUsage | MTLTextureUsageShaderRead);
        entry.roughness_tex = make_texture_2d(
            dev,
            MTLPixelFormatR16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.roughnessTextureUsage | MTLTextureUsageShaderRead);
        entry.out_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.out_w,
            key.out_h,
            MTLStorageModePrivate,
            scaler.outputTextureUsage | MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite);
        entry.readback_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.out_w,
            key.out_h,
            MTLStorageModeShared,
            MTLTextureUsageShaderRead);

        if (!entry.color_tex || !entry.depth_tex || !entry.motion_tex || !entry.diffuse_tex ||
            !entry.specular_tex || !entry.normal_tex || !entry.roughness_tex || !entry.out_tex ||
            !entry.readback_tex) {
            err = "Failed to allocate Metal textures for temporal denoised scaler";
            return nullptr;
        }

        if (denoised_cache.size() >= kMaxCachedScalers) {
            denoised_cache.pop_front();
        }
        denoised_cache.push_back(std::move(entry));
        return &denoised_cache.back();
    }
};

// -----------------------------------------------------------------------------
// Subcommand: info
// -----------------------------------------------------------------------------

static int run_info(MetalFXContext& ctx) {
    std::string err;
    if (!ctx.init(err)) {
        print_error_json(err);
        return 1;
    }

    const BOOL spatial_supported = [MTLFXSpatialScalerDescriptor supportsDevice:ctx.dev];
    BOOL temporal_denoised_supported = NO;
    BOOL metal4_fx_supported = NO;

    if (@available(macOS 26.0, *)) {
        temporal_denoised_supported = [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:ctx.dev];
        metal4_fx_supported = [MTLFXSpatialScalerDescriptor supportsMetal4FX:ctx.dev] ||
                              [MTLFXTemporalDenoisedScalerDescriptor supportsMetal4FX:ctx.dev];
    }

    const uint64_t working_set = static_cast<uint64_t>(ctx.dev.recommendedMaxWorkingSetSize);

    std::printf(
        "{\"ok\": true, \"device\": \"%s\", \"spatial_supported\": %s, "
        "\"temporal_denoised_supported\": %s, \"metal4_fx_supported\": %s, "
        "\"recommended_max_working_set_bytes\": %llu}\n",
        json_escape(ctx.dev_name).c_str(),
        spatial_supported ? "true" : "false",
        temporal_denoised_supported ? "true" : "false",
        metal4_fx_supported ? "true" : "false",
        static_cast<unsigned long long>(working_set));
    std::fflush(stdout);
    return 0;
}

static int cmd_info() {
    MetalFXContext ctx;
    return run_info(ctx);
}

// -----------------------------------------------------------------------------
// Subcommand: spatial
// -----------------------------------------------------------------------------

static bool parse_u32_arg(const char* s, uint32_t& out) {
    if (!s || *s == '\0') {
        return false;
    }
    char* end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (end == s || *end != '\0' || v == 0 || v > kMaxShmDimension) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

static int run_spatial(
    MetalFXContext& ctx,
    const std::string& in_path,
    const std::string& out_path,
    uint32_t out_width,
    uint32_t out_height,
    const std::string& color_mode_str,
    bool flip_y) {
    const auto t_total_start = std::chrono::steady_clock::now();

    MTLFXSpatialScalerColorProcessingMode color_mode = MTLFXSpatialScalerColorProcessingModeHDR;
    if (color_mode_str == "hdr") {
        color_mode = MTLFXSpatialScalerColorProcessingModeHDR;
    } else if (color_mode_str == "linear") {
        color_mode = MTLFXSpatialScalerColorProcessingModeLinear;
    } else if (color_mode_str == "perceptual") {
        color_mode = MTLFXSpatialScalerColorProcessingModePerceptual;
    } else {
        print_error_json("Invalid --color-mode '" + color_mode_str +
                         "' (expected hdr, linear, or perceptual)");
        return 1;
    }

    std::string err;
    MmapShmFrame in_frame;
    if (!in_frame.open_file(in_path, err)) {
        print_error_json(err);
        return 1;
    }

    const uint32_t in_width = in_frame.width;
    const uint32_t in_height = in_frame.height;

    const auto t_init_start = std::chrono::steady_clock::now();
    if (!ctx.init(err)) {
        print_error_json(err);
        return 1;
    }

    bool cache_hit = false;
    const SpatialCacheKey key{in_width, in_height, out_width, out_height, color_mode};
    SpatialCacheEntry* entry = ctx.get_or_create_spatial(key, cache_hit, err);
    if (!entry) {
        print_error_json(err);
        return 1;
    }
    const auto t_init_end = std::chrono::steady_clock::now();

    if (!upload_rgba16f(in_frame, entry->in_tex, flip_y, 1.0f, ctx.scratch_f16, err)) {
        print_error_json(err);
        return 1;
    }

    entry->scaler.colorTexture = entry->in_tex;
    entry->scaler.outputTexture = entry->out_tex;
    entry->scaler.inputContentWidth = in_width;
    entry->scaler.inputContentHeight = in_height;

    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    if (!cb) {
        print_error_json("Failed to create MTLCommandBuffer");
        return 1;
    }

    [entry->scaler encodeToCommandBuffer:cb];

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:entry->out_tex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(out_width, out_height, 1)
                toTexture:entry->readback_tex
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    const auto t_gpu_wall_start = std::chrono::steady_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    const auto t_gpu_wall_end = std::chrono::steady_clock::now();

    if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
        std::string gpu_err = cb.error
                                  ? std::string([[cb.error localizedDescription] UTF8String])
                                  : "command buffer did not complete";
        print_error_json("Metal spatial execution failed: " + gpu_err);
        return 1;
    }

    const double gpu_ms =
        command_buffer_gpu_ms(cb, elapsed_ms(t_gpu_wall_start, t_gpu_wall_end));

    const bool force_opaque = (in_frame.channels == 3);
    readback_rgba16f_to_f32(
        entry->readback_tex, out_width, out_height, flip_y, force_opaque, ctx.out_rgba);

    if (!write_shm_f32_atomic(out_path, out_width, out_height, 4, ctx.out_rgba.data(), err)) {
        print_error_json(err);
        return 1;
    }

    const auto t_total_end = std::chrono::steady_clock::now();

    std::printf(
        "{\"ok\": true, \"mode\": \"spatial\", \"cached\": %s, \"device\": \"%s\", "
        "\"in_res\": [%u, %u], \"out_res\": [%u, %u], "
        "\"init_ms\": %.3f, \"gpu_ms\": %.3f, \"total_ms\": %.3f, "
        "\"out_path\": \"%s\"}\n",
        cache_hit ? "true" : "false",
        json_escape(ctx.dev_name).c_str(),
        in_width,
        in_height,
        out_width,
        out_height,
        elapsed_ms(t_init_start, t_init_end),
        gpu_ms,
        elapsed_ms(t_total_start, t_total_end),
        json_escape(out_path).c_str());
    std::fflush(stdout);
    return 0;
}

static int cmd_spatial(int argc, const char* argv[]) {
    std::string in_path;
    std::string out_path;
    uint32_t out_width = 0;
    uint32_t out_height = 0;
    std::string color_mode_str = "hdr";
    bool flip_y = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                print_error_json(std::string("Missing value for ") + flag);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--in") {
            const char* v = require_next("--in");
            if (!v) return 1;
            in_path = v;
        } else if (arg == "--out") {
            const char* v = require_next("--out");
            if (!v) return 1;
            out_path = v;
        } else if (arg == "--out-width") {
            const char* v = require_next("--out-width");
            if (!v || !parse_u32_arg(v, out_width)) {
                print_error_json("Invalid --out-width value");
                return 1;
            }
        } else if (arg == "--out-height") {
            const char* v = require_next("--out-height");
            if (!v || !parse_u32_arg(v, out_height)) {
                print_error_json("Invalid --out-height value");
                return 1;
            }
        } else if (arg == "--color-mode") {
            const char* v = require_next("--color-mode");
            if (!v) return 1;
            color_mode_str = v;
        } else if (arg == "--flip-y") {
            flip_y = true;
        } else {
            print_error_json("Unknown argument for spatial: " + arg);
            return 1;
        }
    }

    if (in_path.empty() || out_path.empty() || out_width == 0 || out_height == 0) {
        print_error_json(
            "Usage: albedo-metalfx spatial --in <color.shm> --out <out.shm> "
            "--out-width W --out-height H [--color-mode hdr|linear|perceptual] [--flip-y]");
        return 1;
    }

    MetalFXContext ctx;
    return run_spatial(ctx, in_path, out_path, out_width, out_height, color_mode_str, flip_y);
}

// -----------------------------------------------------------------------------
// Subcommand: denoised (MTLFXTemporalDenoisedScaler)
// -----------------------------------------------------------------------------

struct DenoisedFrameSpec {
    std::string color_path;
    std::string depth_path;
    std::string motion_path;
    std::string diffuse_albedo_path;
    std::string specular_albedo_path;
    std::string normal_path;
    std::string roughness_path;
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    float motion_scale_x = 1.0f;
    float motion_scale_y = 1.0f;
    bool has_reset_override = false;
    bool reset_override = false;
    simd_float4x4 world_to_view = matrix_identity_float4x4;
    simd_float4x4 view_to_clip = matrix_identity_float4x4;
};

static bool extract_required_string(
    NSDictionary* dict,
    NSString* key,
    std::string& out,
    std::string& err) {
    id val = dict[key];
    if (![val isKindOfClass:[NSString class]] || [(NSString*)val length] == 0) {
        err = std::string("Missing or invalid string field '") + [key UTF8String] + "'";
        return false;
    }
    out = std::string([(NSString*)val UTF8String]);
    return true;
}

static bool extract_optional_float(
    NSDictionary* dict,
    NSString* key,
    float default_val,
    float& out,
    std::string& err) {
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        out = default_val;
        return true;
    }
    if (![val isKindOfClass:[NSNumber class]]) {
        err = std::string("Field '") + [key UTF8String] + "' must be numeric";
        return false;
    }
    float f = [(NSNumber*)val floatValue];
    if (!std::isfinite(f)) {
        err = std::string("Field '") + [key UTF8String] + "' must be finite";
        return false;
    }
    out = f;
    return true;
}

static bool extract_optional_bool(
    NSDictionary* dict,
    NSString* key,
    bool default_val,
    bool& out,
    std::string& err) {
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        out = default_val;
        return true;
    }
    if (![val isKindOfClass:[NSNumber class]]) {
        err = std::string("Field '") + [key UTF8String] + "' must be boolean";
        return false;
    }
    out = [(NSNumber*)val boolValue] ? true : false;
    return true;
}

static bool extract_optional_mat4(
    NSDictionary* dict,
    NSString* key,
    simd_float4x4& out,
    std::string& err) {
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        out = matrix_identity_float4x4;
        return true;
    }
    if (![val isKindOfClass:[NSArray class]]) {
        err = std::string("Matrix field '") + [key UTF8String] + "' must be an array of 16 floats";
        return false;
    }
    NSArray* arr = (NSArray*)val;
    if ([arr count] != 16) {
        err = std::string("Matrix field '") + [key UTF8String] + "' must contain exactly 16 elements";
        return false;
    }
    float m[16];
    for (NSUInteger idx = 0; idx < 16; ++idx) {
        id elem = arr[idx];
        if (![elem isKindOfClass:[NSNumber class]]) {
            err = std::string("Matrix field '") + [key UTF8String] + "' contains non-numeric value";
            return false;
        }
        float f = [(NSNumber*)elem floatValue];
        if (!std::isfinite(f)) {
            err = std::string("Matrix field '") + [key UTF8String] + "' contains non-finite value";
            return false;
        }
        m[idx] = f;
    }
    out.columns[0] = simd_make_float4(m[0], m[1], m[2], m[3]);
    out.columns[1] = simd_make_float4(m[4], m[5], m[6], m[7]);
    out.columns[2] = simd_make_float4(m[8], m[9], m[10], m[11]);
    out.columns[3] = simd_make_float4(m[12], m[13], m[14], m[15]);
    return true;
}

static bool check_frame_dims(
    const MmapShmFrame& frame,
    const char* name,
    uint32_t expected_w,
    uint32_t expected_h,
    std::string& err) {
    if (frame.width != expected_w || frame.height != expected_h) {
        err = std::string("Frame buffer '") + name + "' resolution mismatch: got " +
              std::to_string(frame.width) + "x" + std::to_string(frame.height) + ", expected " +
              std::to_string(expected_w) + "x" + std::to_string(expected_h);
        return false;
    }
    return true;
}

static int run_denoised(
    MetalFXContext& ctx,
    const std::string& manifest_path,
    const std::string& out_path) {
    const auto t_total_start = std::chrono::steady_clock::now();

    if (@available(macOS 26.0, *)) {
        NSError* ns_err = nil;
        NSString* ns_manifest_path = [NSString stringWithUTF8String:manifest_path.c_str()];
        NSData* json_data = [NSData dataWithContentsOfFile:ns_manifest_path
                                                   options:0
                                                     error:&ns_err];
        if (!json_data) {
            std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                     : "failed to read manifest";
            print_error_json("Failed to read manifest '" + manifest_path + "': " + msg);
            return 1;
        }

        id root_obj = [NSJSONSerialization JSONObjectWithData:json_data options:0 error:&ns_err];
        if (!root_obj || ![root_obj isKindOfClass:[NSDictionary class]]) {
            std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                     : "manifest root must be a JSON object";
            print_error_json("Invalid manifest JSON: " + msg);
            return 1;
        }
        NSDictionary* root = (NSDictionary*)root_obj;

        id out_w_obj = root[@"out_width"];
        id out_h_obj = root[@"out_height"];
        if (![out_w_obj isKindOfClass:[NSNumber class]] ||
            ![out_h_obj isKindOfClass:[NSNumber class]]) {
            print_error_json("Manifest must specify numeric 'out_width' and 'out_height'");
            return 1;
        }
        const long long out_w_ll = [(NSNumber*)out_w_obj longLongValue];
        const long long out_h_ll = [(NSNumber*)out_h_obj longLongValue];
        if (out_w_ll <= 0 || out_w_ll > kMaxShmDimension ||
            out_h_ll <= 0 || out_h_ll > kMaxShmDimension) {
            print_error_json("Manifest 'out_width'/'out_height' out of valid range");
            return 1;
        }
        const uint32_t out_width = static_cast<uint32_t>(out_w_ll);
        const uint32_t out_height = static_cast<uint32_t>(out_h_ll);

        std::string err;
        bool flip_y = true;
        bool depth_reversed = false;
        float default_motion_scale_x = 1.0f;
        float default_motion_scale_y = 1.0f;
        if (!extract_optional_bool(root, @"flip_y", true, flip_y, err) ||
            !extract_optional_bool(root, @"depth_reversed", false, depth_reversed, err) ||
            !extract_optional_float(root, @"motion_vector_scale_x", 1.0f, default_motion_scale_x, err) ||
            !extract_optional_float(root, @"motion_vector_scale_y", 1.0f, default_motion_scale_y, err)) {
            print_error_json(err);
            return 1;
        }

        id frames_obj = root[@"frames"];
        if (![frames_obj isKindOfClass:[NSArray class]] || [(NSArray*)frames_obj count] == 0) {
            print_error_json("Manifest 'frames' must be a non-empty array");
            return 1;
        }
        NSArray* frames_arr = (NSArray*)frames_obj;

        std::vector<DenoisedFrameSpec> frames;
        frames.reserve([frames_arr count]);
        for (NSUInteger i = 0; i < [frames_arr count]; ++i) {
            id entry_obj = frames_arr[i];
            if (![entry_obj isKindOfClass:[NSDictionary class]]) {
                print_error_json("Manifest frames[" + std::to_string(i) + "] must be an object");
                return 1;
            }
            NSDictionary* entry = (NSDictionary*)entry_obj;
            DenoisedFrameSpec spec;
            if (!extract_required_string(entry, @"color", spec.color_path, err) ||
                !extract_required_string(entry, @"depth", spec.depth_path, err) ||
                !extract_required_string(entry, @"motion", spec.motion_path, err) ||
                !extract_required_string(entry, @"diffuse_albedo", spec.diffuse_albedo_path, err) ||
                !extract_required_string(entry, @"specular_albedo", spec.specular_albedo_path, err) ||
                !extract_required_string(entry, @"normal", spec.normal_path, err) ||
                !extract_required_string(entry, @"roughness", spec.roughness_path, err) ||
                !extract_optional_float(entry, @"jitter_x", 0.0f, spec.jitter_x, err) ||
                !extract_optional_float(entry, @"jitter_y", 0.0f, spec.jitter_y, err) ||
                !extract_optional_float(entry, @"motion_vector_scale_x", default_motion_scale_x, spec.motion_scale_x, err) ||
                !extract_optional_float(entry, @"motion_vector_scale_y", default_motion_scale_y, spec.motion_scale_y, err) ||
                !extract_optional_mat4(entry, @"world_to_view", spec.world_to_view, err) ||
                !extract_optional_mat4(entry, @"view_to_clip", spec.view_to_clip, err)) {
                print_error_json("frames[" + std::to_string(i) + "]: " + err);
                return 1;
            }
            id reset_val = entry[@"reset_history"];
            if (reset_val && reset_val != [NSNull null]) {
                if (![reset_val isKindOfClass:[NSNumber class]]) {
                    print_error_json("frames[" + std::to_string(i) + "]: 'reset_history' must be boolean");
                    return 1;
                }
                spec.has_reset_override = true;
                spec.reset_override = [(NSNumber*)reset_val boolValue] ? true : false;
            }
            frames.push_back(std::move(spec));
        }

        // Probe input dimensions from frames[0].color
        MmapShmFrame probe_color;
        if (!probe_color.open_file(frames[0].color_path, err)) {
            print_error_json(err);
            return 1;
        }
        const uint32_t in_width = probe_color.width;
        const uint32_t in_height = probe_color.height;
        probe_color.close_mapping();

        const auto t_init_start = std::chrono::steady_clock::now();
        if (!ctx.init(err)) {
            print_error_json(err);
            return 1;
        }

        bool cache_hit = false;
        const DenoisedCacheKey key{in_width, in_height, out_width, out_height};
        DenoisedCacheEntry* entry = ctx.get_or_create_denoised(key, cache_hit, err);
        if (!entry) {
            print_error_json(err);
            return 1;
        }
        id<MTLFXTemporalDenoisedScaler> scaler =
            static_cast<id<MTLFXTemporalDenoisedScaler>>(entry->scaler_obj);
        const auto t_init_end = std::chrono::steady_clock::now();

        double total_gpu_ms = 0.0;

        for (size_t i = 0; i < frames.size(); ++i) {
            @autoreleasepool {
                const DenoisedFrameSpec& f = frames[i];

                MmapShmFrame color_f, depth_f, motion_f, diff_f, spec_f, norm_f, rough_f;
                if (!color_f.open_file(f.color_path, err) ||
                    !depth_f.open_file(f.depth_path, err) ||
                    !motion_f.open_file(f.motion_path, err) ||
                    !diff_f.open_file(f.diffuse_albedo_path, err) ||
                    !spec_f.open_file(f.specular_albedo_path, err) ||
                    !norm_f.open_file(f.normal_path, err) ||
                    !rough_f.open_file(f.roughness_path, err)) {
                    print_error_json("frames[" + std::to_string(i) + "]: " + err);
                    return 1;
                }

                if (!check_frame_dims(color_f, "color", in_width, in_height, err) ||
                    !check_frame_dims(depth_f, "depth", in_width, in_height, err) ||
                    !check_frame_dims(motion_f, "motion", in_width, in_height, err) ||
                    !check_frame_dims(diff_f, "diffuse_albedo", in_width, in_height, err) ||
                    !check_frame_dims(spec_f, "specular_albedo", in_width, in_height, err) ||
                    !check_frame_dims(norm_f, "normal", in_width, in_height, err) ||
                    !check_frame_dims(rough_f, "roughness", in_width, in_height, err)) {
                    print_error_json("frames[" + std::to_string(i) + "]: " + err);
                    return 1;
                }

                if (!upload_rgba16f(color_f, entry->color_tex, flip_y, 1.0f, ctx.scratch_f16, err) ||
                    !upload_r32f(depth_f, entry->depth_tex, flip_y, ctx.scratch_f32, err) ||
                    !upload_rg16f(motion_f, entry->motion_tex, flip_y, ctx.scratch_f16, err) ||
                    !upload_rgba16f(diff_f, entry->diffuse_tex, flip_y, 1.0f, ctx.scratch_f16, err) ||
                    !upload_rgba16f(spec_f, entry->specular_tex, flip_y, 1.0f, ctx.scratch_f16, err) ||
                    !upload_rgba16f(norm_f, entry->normal_tex, flip_y, 0.0f, ctx.scratch_f16, err) ||
                    !upload_r16f(rough_f, entry->roughness_tex, flip_y, ctx.scratch_f16, err)) {
                    print_error_json("frames[" + std::to_string(i) + "]: " + err);
                    return 1;
                }

                scaler.colorTexture = entry->color_tex;
                scaler.depthTexture = entry->depth_tex;
                scaler.motionTexture = entry->motion_tex;
                scaler.diffuseAlbedoTexture = entry->diffuse_tex;
                scaler.specularAlbedoTexture = entry->specular_tex;
                scaler.normalTexture = entry->normal_tex;
                scaler.roughnessTexture = entry->roughness_tex;
                scaler.outputTexture = entry->out_tex;

                scaler.shouldResetHistory =
                    f.has_reset_override ? (f.reset_override ? YES : NO) : (i == 0 ? YES : NO);
                scaler.depthReversed = depth_reversed ? YES : NO;
                scaler.jitterOffsetX = f.jitter_x;
                scaler.jitterOffsetY = f.jitter_y;
                scaler.motionVectorScaleX = f.motion_scale_x;
                scaler.motionVectorScaleY = f.motion_scale_y;
                scaler.worldToViewMatrix = f.world_to_view;
                scaler.viewToClipMatrix = f.view_to_clip;

                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                if (!cb) {
                    print_error_json("Failed to create MTLCommandBuffer");
                    return 1;
                }

                [scaler encodeToCommandBuffer:cb];

                if (i + 1 == frames.size()) {
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromTexture:entry->out_tex
                              sourceSlice:0
                              sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake(out_width, out_height, 1)
                                toTexture:entry->readback_tex
                         destinationSlice:0
                         destinationLevel:0
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    [blit endEncoding];
                }

                const auto t_gpu_wall_start = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                const auto t_gpu_wall_end = std::chrono::steady_clock::now();

                if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
                    std::string gpu_err =
                        cb.error ? std::string([[cb.error localizedDescription] UTF8String])
                                 : "command buffer did not complete";
                    print_error_json("Metal denoised execution failed on frame " +
                                     std::to_string(i) + ": " + gpu_err);
                    return 1;
                }

                total_gpu_ms +=
                    command_buffer_gpu_ms(cb, elapsed_ms(t_gpu_wall_start, t_gpu_wall_end));
            }
        }

        readback_rgba16f_to_f32(entry->readback_tex, out_width, out_height, flip_y, true, ctx.out_rgba);

        if (!write_shm_f32_atomic(out_path, out_width, out_height, 4, ctx.out_rgba.data(), err)) {
            print_error_json(err);
            return 1;
        }

        const auto t_total_end = std::chrono::steady_clock::now();

        std::printf(
            "{\"ok\": true, \"mode\": \"denoised\", \"cached\": %s, \"frames\": %zu, \"device\": \"%s\", "
            "\"in_res\": [%u, %u], \"out_res\": [%u, %u], "
            "\"init_ms\": %.3f, \"gpu_ms\": %.3f, \"total_ms\": %.3f, "
            "\"out_path\": \"%s\"}\n",
            cache_hit ? "true" : "false",
            frames.size(),
            json_escape(ctx.dev_name).c_str(),
            in_width,
            in_height,
            out_width,
            out_height,
            elapsed_ms(t_init_start, t_init_end),
            total_gpu_ms,
            elapsed_ms(t_total_start, t_total_end),
            json_escape(out_path).c_str());
        std::fflush(stdout);
        return 0;
    } else {
        print_error_json("MTLFXTemporalDenoisedScaler requires macOS 26.0 or newer");
        return 1;
    }
}

static int cmd_denoised(int argc, const char* argv[]) {
    std::string manifest_path;
    std::string out_path;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                print_error_json(std::string("Missing value for ") + flag);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--manifest") {
            const char* v = require_next("--manifest");
            if (!v) return 1;
            manifest_path = v;
        } else if (arg == "--out") {
            const char* v = require_next("--out");
            if (!v) return 1;
            out_path = v;
        } else {
            print_error_json("Unknown argument for denoised: " + arg);
            return 1;
        }
    }

    if (manifest_path.empty() || out_path.empty()) {
        print_error_json("Usage: albedo-metalfx denoised --manifest <manifest.json> --out <out.shm>");
        return 1;
    }

    MetalFXContext ctx;
    return run_denoised(ctx, manifest_path, out_path);
}

// -----------------------------------------------------------------------------
// Subcommand: serve (persistent NDJSON worker keeping MetalFX pipelines warm)
// -----------------------------------------------------------------------------

static int cmd_serve() {
    MetalFXContext ctx;
    std::string init_err;
    if (!ctx.init(init_err)) {
        print_error_json(init_err);
        return 1;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        @autoreleasepool {
            NSError* ns_err = nil;
            NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
            id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&ns_err];
            if (!obj || ![obj isKindOfClass:[NSDictionary class]]) {
                std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                         : "request must be a JSON object";
                print_error_json("Invalid JSON request: " + msg);
                continue;
            }
            NSDictionary* req = (NSDictionary*)obj;
            std::string cmd;
            std::string err;
            if (!extract_required_string(req, @"cmd", cmd, err)) {
                print_error_json(err);
                continue;
            }

            if (cmd == "quit") {
                std::printf("{\"ok\": true, \"quit\": true}\n");
                std::fflush(stdout);
                return 0;
            } else if (cmd == "info") {
                run_info(ctx);
            } else if (cmd == "spatial") {
                std::string in_path, out_path;
                std::string color_mode_str = "hdr";
                bool flip_y = false;
                if (!extract_required_string(req, @"in", in_path, err) ||
                    !extract_required_string(req, @"out", out_path, err) ||
                    !extract_optional_bool(req, @"flip_y", false, flip_y, err)) {
                    print_error_json(err);
                    continue;
                }
                id cm_obj = req[@"color_mode"];
                if (cm_obj && cm_obj != [NSNull null]) {
                    if (![cm_obj isKindOfClass:[NSString class]]) {
                        print_error_json("Field 'color_mode' must be a string");
                        continue;
                    }
                    color_mode_str = std::string([(NSString*)cm_obj UTF8String]);
                }
                id ow_obj = req[@"out_width"];
                id oh_obj = req[@"out_height"];
                if (![ow_obj isKindOfClass:[NSNumber class]] ||
                    ![oh_obj isKindOfClass:[NSNumber class]]) {
                    print_error_json("Spatial request requires numeric 'out_width' and 'out_height'");
                    continue;
                }
                const long long ow_ll = [(NSNumber*)ow_obj longLongValue];
                const long long oh_ll = [(NSNumber*)oh_obj longLongValue];
                if (ow_ll <= 0 || ow_ll > kMaxShmDimension ||
                    oh_ll <= 0 || oh_ll > kMaxShmDimension) {
                    print_error_json("Spatial 'out_width'/'out_height' out of valid range");
                    continue;
                }
                run_spatial(
                    ctx,
                    in_path,
                    out_path,
                    static_cast<uint32_t>(ow_ll),
                    static_cast<uint32_t>(oh_ll),
                    color_mode_str,
                    flip_y);
            } else if (cmd == "denoised") {
                std::string manifest_path, out_path;
                if (!extract_required_string(req, @"manifest", manifest_path, err) ||
                    !extract_required_string(req, @"out", out_path, err)) {
                    print_error_json(err);
                    continue;
                }
                run_denoised(ctx, manifest_path, out_path);
            } else {
                print_error_json("Unknown serve cmd '" + cmd + "'");
            }
        }
    }
    return 0;
}

}  // namespace albedo_metalfx

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        if (argc < 2) {
            albedo_metalfx::print_error_json(
                "Usage: albedo-metalfx <info|spatial|denoised|serve> [options]");
            return 1;
        }

        const std::string cmd = argv[1];
        if (cmd == "info") {
            return albedo_metalfx::cmd_info();
        }
        if (cmd == "spatial") {
            return albedo_metalfx::cmd_spatial(argc, argv);
        }
        if (cmd == "denoised") {
            return albedo_metalfx::cmd_denoised(argc, argv);
        }
        if (cmd == "serve") {
            return albedo_metalfx::cmd_serve();
        }

        albedo_metalfx::print_error_json(
            "Unknown subcommand '" + cmd + "' (expected info, spatial, denoised, or serve)");
        return 1;
    }
}
