#include "ggml-pzcl.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#    include <dlfcn.h>
#endif

#define __CL_ENABLE_EXCEPTIONS
#include <CL/cl.hpp>

// kernel binary, compiled at build time and loaded at runtime
static const char * GGML_PZCL_KERNEL_NAME     = "ggml-pzcl-kernel.pz";
static const char * GGML_PZCL_FA_KERNEL_NAME  = "ggml-pzcl-fa-kernel.pz";
static const char * GGML_PZCL_F32_KERNEL_NAME = "ggml-pzcl-f32-kernel.pz";

static std::string pzcl_dirname(const std::string & path) {
    const size_t pos = path.find_last_of('/');
    return pos == std::string::npos ? std::string(".") : path.substr(0, pos);
}

// directory of the backend library, or of the executable for static builds
static std::string pzcl_self_dir() {
#if defined(__linux__)
    Dl_info info;
    if (dladdr((void *) &ggml_backend_pzcl_reg, &info) != 0 && info.dli_fname != nullptr) {
        return pzcl_dirname(info.dli_fname);
    }
#endif
    return std::string();
}

static bool pzcl_read_file(const std::string & path, std::vector<uint8_t> & data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }

    const std::streampos size = file.tellg();
    if (size <= 0) {
        return false;
    }

    file.seekg(0);
    data.resize((size_t) size);
    file.read((char *) data.data(), size);

    return file.good();
}

// tensors get a synthetic base address, the real address is the byte offset in the cl_mem
static const uintptr_t GGML_PZCL_BASE       = 0x1000;
static const size_t    GGML_PZCL_ALIGNMENT  = 64;
static const size_t    GGML_PZCL_IO_ALIGNMENT = 16;

#define PZCL_CHECK(call) do { cl_int pzcl_err_ = (call); \
    if (pzcl_err_ != CL_SUCCESS) { \
        GGML_ABORT("%s: %s failed with error %d", __func__, #call, (int) pzcl_err_); \
    } } while (0)

struct ggml_pzcl_device_context {
    bool available = false;

    cl::Platform   platform;
    cl::Device     device;
    std::string    name;
    size_t         global_mem = 0;
    size_t         global_work_size = 0;
    int            pe_count = 0;

    cl::Context      context;
    cl::CommandQueue queue;
    cl::Program      program;
    cl::Program      f32_program;
    cl::Kernel       k_mul_mat_A_BT;
    cl::Kernel       k_mul_mat_f16_f32;
    cl::Kernel       k_mul_mat_strided_f32;
    cl::Kernel       k_mul_mat_strided_f16;
    cl::Kernel       k_dup_bytes;
    cl::Kernel       k_add_f32;
    cl::Kernel       k_add_f16;
    cl::Kernel       k_mul_f32;
    cl::Kernel       k_mul_f16;
    cl::Kernel       k_rms_norm_f32;
    cl::Buffer       rms_scratch;
    cl::Kernel       k_rope_f32;
    cl::Kernel       k_rope_f16;
    cl::Kernel       k_swiglu_split_f32;
    cl::Kernel       k_swiglu_split_f16;
    cl::Kernel       k_soft_max_f32;
    cl::Kernel       k_get_rows_f16;
    cl::Kernel       k_get_rows_u32;
    cl::Kernel       k_set_rows_bytes_i32;
    cl::Kernel       k_set_rows_bytes_i64;
    cl::Kernel       k_set_rows_f32_to_f16_i32;
    cl::Kernel       k_set_rows_f32_to_f16_i64;

    // flash attention module (separate .pz: built with -pz-no-callee-saved)
    cl::Program      fa_program;
    bool             fa_available = false;
    cl::Kernel       k_flash_attn;
    cl::Kernel       k_flash_decode;
    bool             fa_decode_available = false;
    cl::Buffer       fa_scratch;
    size_t           fa_scratch_bytes = 0;

    std::mutex         mutex;
    std::atomic<size_t> used_bytes {0};
};

static ggml_pzcl_device_context & pzcl_ctx() {
    static ggml_pzcl_device_context * ctx = new ggml_pzcl_device_context();
    return *ctx;
}

static cl_int pzcl_set_stack(cl::Kernel & kernel, size_t bytes) {
    typedef cl_int (CL_API_CALL * pfn_set_stack)(cl_kernel, size_t);

    static pfn_set_stack fn = (pfn_set_stack) clGetExtensionFunctionAddress("pezy_set_per_thread_stack_size");
    if (fn == nullptr) {
        return CL_INVALID_OPERATION;
    }
    return fn(kernel(), bytes);
}

// dedicated buffer for the flash attention workspace (city KV buffers + K^T + mask table)
// graph_compute holds ctx.mutex; caller must not lock
static cl_mem pzcl_fa_scratch(ggml_pzcl_device_context & ctx, size_t bytes) {
    if (ctx.fa_scratch_bytes < bytes) {
        if (ctx.fa_scratch_bytes > 0) {
            PZCL_CHECK(clFinish(ctx.queue()));
            ctx.used_bytes -= ctx.fa_scratch_bytes;
            ctx.fa_scratch = cl::Buffer();
        }

        cl_int status = CL_SUCCESS;
        ctx.fa_scratch = cl::Buffer(ctx.context, CL_MEM_READ_WRITE, bytes, nullptr, &status);
        if (status != CL_SUCCESS) {
            GGML_ABORT("%s: failed to allocate %zu bytes (%d)", __func__, bytes, (int) status);
        }
        ctx.fa_scratch_bytes = bytes;
        ctx.used_bytes += bytes;
    }

    return ctx.fa_scratch();
}

static void pzcl_init_impl() {
    ggml_pzcl_device_context & ctx = pzcl_ctx();

    if (const char * disable = std::getenv("GGML_PZCL_DISABLE")) {
        if (std::strcmp(disable, "0") != 0) {
            GGML_LOG_INFO("%s: disabled by GGML_PZCL_DISABLE\n", __func__);
            return;
        }
    }

    try {
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        if (platforms.empty()) {
            GGML_LOG_INFO("%s: no PZCL platform found\n", __func__);
            return;
        }
        ctx.platform = platforms[0];

        std::vector<cl::Device> devices;
        try {
            ctx.platform.getDevices(CL_DEVICE_TYPE_DEFAULT, &devices);
        } catch (const cl::Error &) {
        }
        if (devices.empty()) {
            ctx.platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
        }
        if (devices.empty()) {
            GGML_LOG_INFO("%s: no PZCL device found\n", __func__);
            return;
        }
        ctx.device = devices[0];

        try {
            ctx.device.getInfo(CL_DEVICE_NAME, &ctx.name);
        } catch (const cl::Error &) {
        }
        if (ctx.name.empty()) {
            ctx.name = "PEZY-SC3s";
        }

        try {
            cl_ulong mem = 0;
            ctx.device.getInfo(CL_DEVICE_GLOBAL_MEM_SIZE, &mem);
            ctx.global_mem = (size_t) mem;
        } catch (const cl::Error &) {
        }

        size_t work_sizes[3] = { 0, 0, 0 };
        try {
            ctx.device.getInfo(CL_DEVICE_MAX_WORK_ITEM_SIZES, &work_sizes);
        } catch (const cl::Error &) {
        }
        ctx.global_work_size = work_sizes[0] > 0 ? work_sizes[0] : 4096;
        ctx.global_work_size &= ~(size_t) 127;
        if (ctx.global_work_size < 128) {
            GGML_LOG_INFO("%s: invalid work size %zu\n", __func__, ctx.global_work_size);
            return;
        }
        ctx.pe_count = (int) (ctx.global_work_size / 8);

        ctx.context = cl::Context(ctx.device);
        ctx.queue   = cl::CommandQueue(ctx.context, ctx.device, 0);

#ifdef GGML_PZCL_PROFILE
        // enable the PZCL runtime profile mode so that all kernels launched
        // by this backend are sampled (PE run/stall/wait + cache counters)
        {
            typedef cl_int (CL_API_CALL * pfn_set_profile)(cl_context, size_t, cl_bool);
            auto set_pe    = (pfn_set_profile) clGetExtensionFunctionAddress("pezy_set_profile");
            auto set_cache = (pfn_set_profile) clGetExtensionFunctionAddress("pezy_set_profile_cache");
            if (set_pe != nullptr) {
                PZCL_CHECK(set_pe(ctx.context(), 0, CL_TRUE));
            }
            if (set_cache != nullptr) {
                PZCL_CHECK(set_cache(ctx.context(), 0, CL_TRUE));
            }
            GGML_LOG_INFO("%s: PZCL kernel profiling enabled\n", __func__);
        }
#endif

        const char * env = std::getenv("GGML_PZCL_KERNEL");

        std::string pz_path;
        if (env != nullptr) {
            pz_path = env;
        } else {
            const std::string dir = pzcl_self_dir();
            pz_path = dir.empty() ? std::string(GGML_PZCL_KERNEL_NAME) : dir + "/" + GGML_PZCL_KERNEL_NAME;
        }

        std::vector<uint8_t> pz;
        if (!pzcl_read_file(pz_path, pz)) {
            // fall back to the current working directory, unless the path was given explicitly
            if (env != nullptr) {
                GGML_LOG_ERROR("%s: failed to read PZCL kernel '%s'\n", __func__, pz_path.c_str());
                return;
            }
            pz_path = GGML_PZCL_KERNEL_NAME;
            if (!pzcl_read_file(pz_path, pz)) {
                GGML_LOG_ERROR("%s: failed to read PZCL kernel '%s'\n", __func__, pz_path.c_str());
                return;
            }
        }

        GGML_LOG_INFO("%s: loading PZCL kernel '%s' (%zu bytes)\n", __func__, pz_path.c_str(), pz.size());

        cl::Program::Binaries binaries;
        binaries.push_back(std::make_pair((const void *) pz.data(), pz.size()));
        std::vector<cl::Device> devices_used = { ctx.device };
        ctx.program = cl::Program(ctx.context, devices_used, binaries, nullptr, nullptr);

        // optional flash attention module, built with -pz-no-callee-saved (1 KB thread stack)
        {
            const char * fa_env = std::getenv("GGML_PZCL_FA_KERNEL");
            std::string fa_path;
            if (fa_env != nullptr) {
                fa_path = fa_env;
            } else {
                const std::string dir = pzcl_self_dir();
                fa_path = dir.empty() ? std::string(GGML_PZCL_FA_KERNEL_NAME) : dir + "/" + GGML_PZCL_FA_KERNEL_NAME;
            }

            std::vector<uint8_t> fa_pz;
            if (!pzcl_read_file(fa_path, fa_pz) && fa_env == nullptr) {
                fa_path = GGML_PZCL_FA_KERNEL_NAME;
                pzcl_read_file(fa_path, fa_pz);
            }

            if (!fa_pz.empty()) {
                try {
                    GGML_LOG_INFO("%s: loading PZCL FA kernel '%s' (%zu bytes)\n", __func__, fa_path.c_str(), fa_pz.size());

                    cl::Program::Binaries fa_binaries;
                    fa_binaries.push_back(std::make_pair((const void *) fa_pz.data(), fa_pz.size()));
                    ctx.fa_program = cl::Program(ctx.context, devices_used, fa_binaries, nullptr, nullptr);

                    ctx.k_flash_attn = cl::Kernel(ctx.fa_program, "flash_attn_fwd_hdim128");
                    pzcl_set_stack(ctx.k_flash_attn, 1024);
                    ctx.fa_available = true;
                    try {
                        ctx.k_flash_decode = cl::Kernel(ctx.fa_program, "flash_decode_hdim128");
                        pzcl_set_stack(ctx.k_flash_decode, 2048);
                        ctx.fa_decode_available = true;
                    } catch (const cl::Error &) {
                        ctx.fa_decode_available = false;
                        ctx.k_flash_decode = cl::Kernel();
                    }
                } catch (const cl::Error & e) {
                    GGML_LOG_INFO("%s: failed to load FA kernel: %d (%s)\n", __func__, (int) e.err(), e.what());
                }
            } else {
                GGML_LOG_INFO("%s: FA kernel '%s' not found, FLASH_ATTN_EXT stays on CPU\n", __func__, fa_path.c_str());
            }
        }

        // dedicated f32 GEMM module, built with -pz-no-callee-saved (1 KB thread stack)
        {
            const char * f32_env = std::getenv("GGML_PZCL_F32_KERNEL");
            std::string f32_path;
            if (f32_env != nullptr) {
                f32_path = f32_env;
            } else {
                const std::string dir = pzcl_self_dir();
                f32_path = dir.empty() ? std::string(GGML_PZCL_F32_KERNEL_NAME) : dir + "/" + GGML_PZCL_F32_KERNEL_NAME;
            }

            std::vector<uint8_t> f32_pz;
            if (!pzcl_read_file(f32_path, f32_pz) && f32_env == nullptr) {
                f32_path = GGML_PZCL_F32_KERNEL_NAME;
                pzcl_read_file(f32_path, f32_pz);
            }

            if (f32_pz.empty()) {
                GGML_ABORT("%s: required PZCL f32 kernel '%s' not found", __func__, f32_path.c_str());
            }

            GGML_LOG_INFO("%s: loading PZCL f32 kernel '%s' (%zu bytes)\n", __func__, f32_path.c_str(), f32_pz.size());

            cl::Program::Binaries f32_binaries;
            f32_binaries.push_back(std::make_pair((const void *) f32_pz.data(), f32_pz.size()));
            ctx.f32_program = cl::Program(ctx.context, devices_used, f32_binaries, nullptr, nullptr);

            // single f32 kernel: computes D = A * B^T (activation * weight^T),
            // packing weight (B) tiles into 16 KB of the PE LM.
            ctx.k_mul_mat_A_BT = cl::Kernel(ctx.f32_program, "mul_mat_A_BT");
            PZCL_CHECK(pzcl_set_stack(ctx.k_mul_mat_A_BT, 1024));
            ctx.k_mul_mat_f16_f32 = cl::Kernel(ctx.f32_program, "mul_mat_f16_f32");
            PZCL_CHECK(pzcl_set_stack(ctx.k_mul_mat_f16_f32, 1024));
        }
        ctx.k_mul_mat_strided_f32 = cl::Kernel(ctx.program, "mul_mat_strided_f32");
        ctx.k_mul_mat_strided_f16 = cl::Kernel(ctx.program, "mul_mat_strided_f16");
        ctx.k_dup_bytes     = cl::Kernel(ctx.program, "dup_bytes");
        ctx.k_add_f32       = cl::Kernel(ctx.program, "add_f32");
        ctx.k_add_f16       = cl::Kernel(ctx.program, "add_f16");
        ctx.k_mul_f32       = cl::Kernel(ctx.program, "mul_f32");
        ctx.k_mul_f16       = cl::Kernel(ctx.program, "mul_f16");
        ctx.k_rms_norm_f32  = cl::Kernel(ctx.program, "rms_norm_f32");
        PZCL_CHECK(pzcl_set_stack(ctx.k_rms_norm_f32, 1024));
        ctx.k_rope_f32      = cl::Kernel(ctx.program, "rope_f32");
        ctx.k_rope_f16      = cl::Kernel(ctx.program, "rope_f16");
        PZCL_CHECK(pzcl_set_stack(ctx.k_rope_f32, 2048));
        PZCL_CHECK(pzcl_set_stack(ctx.k_rope_f16, 2048));
        ctx.k_swiglu_split_f32 = cl::Kernel(ctx.program, "swiglu_split_f32");
        ctx.k_swiglu_split_f16 = cl::Kernel(ctx.program, "swiglu_split_f16");
        ctx.k_soft_max_f32     = cl::Kernel(ctx.program, "soft_max_f32");
        ctx.k_get_rows_f16 = cl::Kernel(ctx.program, "get_rows_f16");
        ctx.k_get_rows_u32 = cl::Kernel(ctx.program, "get_rows_u32");
        ctx.k_set_rows_bytes_i32 = cl::Kernel(ctx.program, "set_rows_bytes_i32");
        ctx.k_set_rows_bytes_i64 = cl::Kernel(ctx.program, "set_rows_bytes_i64");
        ctx.k_set_rows_f32_to_f16_i32 = cl::Kernel(ctx.program, "set_rows_f32_to_f16_i32");
        ctx.k_set_rows_f32_to_f16_i64 = cl::Kernel(ctx.program, "set_rows_f32_to_f16_i64");

        // rms_norm PE partial sums: one double per PE
        ctx.rms_scratch = cl::Buffer(ctx.context, CL_MEM_READ_WRITE,
                                     (size_t) ctx.pe_count * sizeof(double));

        ctx.available = true;

        GGML_LOG_INFO("%s: PEZY device '%s', work size %zu, %d PEs\n",
                      __func__, ctx.name.c_str(), ctx.global_work_size, ctx.pe_count);
    } catch (const cl::Error & e) {
        GGML_LOG_INFO("%s: PZCL error %d (%s)\n", __func__, (int) e.err(), e.what());
    } catch (const std::exception & e) {
        GGML_LOG_INFO("%s: %s\n", __func__, e.what());
    }
}

static void pzcl_ensure_init() {
    static std::once_flag once;
    std::call_once(once, pzcl_init_impl);
}

// buffer

struct ggml_pzcl_buffer_context {
    cl_mem mem = nullptr;
    size_t size = 0;
};

static ggml_backend_buffer_type_t ggml_backend_pzcl_buffer_type(void);
ggml_backend_reg_t ggml_backend_pzcl_reg(void);
static ggml_backend_dev_t ggml_backend_pzcl_reg_get_device(ggml_backend_reg_t reg, size_t index);

static ggml_backend_buffer_t pzcl_tensor_buffer(const ggml_tensor * tensor) {
    return tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
}

static cl_mem pzcl_tensor_mem(const ggml_tensor * tensor) {
    ggml_backend_buffer_t buffer = pzcl_tensor_buffer(tensor);
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(buffer->buft == ggml_backend_pzcl_buffer_type());
    return ((ggml_pzcl_buffer_context *) buffer->context)->mem;
}

static size_t pzcl_tensor_offset(const ggml_tensor * tensor) {
    GGML_ASSERT((uintptr_t) tensor->data >= GGML_PZCL_BASE);
    return (size_t) ((uintptr_t) tensor->data - GGML_PZCL_BASE);
}

static void pzcl_write_range(ggml_pzcl_buffer_context * ctx, size_t off, size_t size, const void * data) {
    if (size == 0) {
        return;
    }
    GGML_ASSERT(off + size <= ctx->size);

    cl_command_queue queue = pzcl_ctx().queue();

    if (off % GGML_PZCL_IO_ALIGNMENT == 0 && size % GGML_PZCL_IO_ALIGNMENT == 0) {
        PZCL_CHECK(clEnqueueWriteBuffer(queue, ctx->mem, CL_TRUE, off, size, data, 0, nullptr, nullptr));
        return;
    }

    const size_t lo = off - (off % GGML_PZCL_IO_ALIGNMENT);
    size_t hi = off + size;
    hi = (hi + GGML_PZCL_IO_ALIGNMENT - 1) / GGML_PZCL_IO_ALIGNMENT * GGML_PZCL_IO_ALIGNMENT;
    if (hi > ctx->size) {
        hi = ctx->size;
    }

    std::vector<uint8_t> tmp(hi - lo);
    PZCL_CHECK(clEnqueueReadBuffer(queue, ctx->mem, CL_TRUE, lo, tmp.size(), tmp.data(), 0, nullptr, nullptr));
    std::memcpy(tmp.data() + (off - lo), data, size);
    PZCL_CHECK(clEnqueueWriteBuffer(queue, ctx->mem, CL_TRUE, lo, tmp.size(), tmp.data(), 0, nullptr, nullptr));
}

static void pzcl_read_range(ggml_pzcl_buffer_context * ctx, size_t off, size_t size, void * data) {
    if (size == 0) {
        return;
    }
    GGML_ASSERT(off + size <= ctx->size);

    cl_command_queue queue = pzcl_ctx().queue();

    if (off % GGML_PZCL_IO_ALIGNMENT == 0 && size % GGML_PZCL_IO_ALIGNMENT == 0) {
        PZCL_CHECK(clEnqueueReadBuffer(queue, ctx->mem, CL_TRUE, off, size, data, 0, nullptr, nullptr));
        return;
    }

    const size_t lo = off - (off % GGML_PZCL_IO_ALIGNMENT);
    size_t hi = off + size;
    hi = (hi + GGML_PZCL_IO_ALIGNMENT - 1) / GGML_PZCL_IO_ALIGNMENT * GGML_PZCL_IO_ALIGNMENT;
    if (hi > ctx->size) {
        hi = ctx->size;
    }

    std::vector<uint8_t> tmp(hi - lo);
    PZCL_CHECK(clEnqueueReadBuffer(queue, ctx->mem, CL_TRUE, lo, tmp.size(), tmp.data(), 0, nullptr, nullptr));
    std::memcpy(data, tmp.data() + (off - lo), size);
}

static void ggml_pzcl_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_pzcl_buffer_context * ctx = (ggml_pzcl_buffer_context *) buffer->context;

    {
        std::lock_guard<std::mutex> lock(pzcl_ctx().mutex);
        if (ctx->mem != nullptr) {
            clFinish(pzcl_ctx().queue());
            clReleaseMemObject(ctx->mem);
        }
    }
    pzcl_ctx().used_bytes -= ctx->size;

    delete ctx;
}

static void * ggml_pzcl_buffer_get_base(ggml_backend_buffer_t buffer) {
    return (void *) GGML_PZCL_BASE;

    GGML_UNUSED(buffer);
}

static enum ggml_status ggml_pzcl_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
}

static void ggml_pzcl_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_pzcl_buffer_context * ctx = (ggml_pzcl_buffer_context *) buffer->context;
    if (size == 0) {
        return;
    }

    std::vector<uint8_t> tmp(size, value);

    std::lock_guard<std::mutex> lock(pzcl_ctx().mutex);
    pzcl_write_range(ctx, pzcl_tensor_offset(tensor) + offset, size, tmp.data());
}

static void ggml_pzcl_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_pzcl_buffer_context * ctx = (ggml_pzcl_buffer_context *) buffer->context;
    if (size == 0 || ctx->mem == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(pzcl_ctx().mutex);
    pzcl_write_range(ctx, pzcl_tensor_offset(tensor) + offset, size, data);
}

static void ggml_pzcl_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_pzcl_buffer_context * ctx = (ggml_pzcl_buffer_context *) buffer->context;
    if (size == 0 || ctx->mem == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(pzcl_ctx().mutex);
    pzcl_read_range(ctx, pzcl_tensor_offset(tensor) + offset, size, data);
}

static void ggml_pzcl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_pzcl_buffer_context * ctx = (ggml_pzcl_buffer_context *) buffer->context;
    if (ctx->mem == nullptr || ctx->size == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(pzcl_ctx().mutex);

    // PZCL does not accept a 1-byte fill pattern, use chunked host writes
    const size_t chunk = std::min<size_t>(ctx->size, 1 << 20);
    std::vector<uint8_t> tmp(chunk, value);

    for (size_t off = 0; off < ctx->size; ) {
        const size_t n = std::min(chunk, ctx->size - off);
        PZCL_CHECK(clEnqueueWriteBuffer(pzcl_ctx().queue(), ctx->mem, CL_TRUE, off, n, tmp.data(), 0, nullptr, nullptr));
        off += n;
    }
}

static ggml_backend_buffer_i ggml_pzcl_buffer_i = {
    /* .free_buffer   = */ ggml_pzcl_buffer_free_buffer,
    /* .get_base      = */ ggml_pzcl_buffer_get_base,
    /* .init_tensor   = */ ggml_pzcl_buffer_init_tensor,
    /* .memset_tensor = */ ggml_pzcl_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_pzcl_buffer_set_tensor,
    /* .get_tensor    = */ ggml_pzcl_buffer_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ NULL,
    /* .clear         = */ ggml_pzcl_buffer_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL,
};

// buffer type

static const char * ggml_backend_pzcl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "PZCL";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_pzcl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    pzcl_ensure_init();
    ggml_pzcl_device_context & ctx = pzcl_ctx();

    if (!ctx.available) {
        GGML_LOG_ERROR("%s: PZCL backend is not available\n", __func__);
        return nullptr;
    }

    const size_t size_padded = GGML_PAD(size, GGML_PZCL_ALIGNMENT);

    ggml_pzcl_buffer_context * bctx = new ggml_pzcl_buffer_context();
    bctx->size = size_padded;

    if (size_padded > 0) {
        cl_int err = CL_SUCCESS;
        bctx->mem = clCreateBuffer(ctx.context(), CL_MEM_READ_WRITE, size_padded, nullptr, &err);
        if (bctx->mem == nullptr || err != CL_SUCCESS) {
            GGML_LOG_ERROR("%s: failed to allocate %zu bytes (error %d)\n", __func__, size_padded, (int) err);
            delete bctx;
            return nullptr;
        }
    }

    ctx.used_bytes += size_padded;

    return ggml_backend_buffer_init(buft, ggml_pzcl_buffer_i, bctx, size);
}

static size_t ggml_backend_pzcl_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return GGML_PZCL_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_pzcl_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_pzcl_buffer_type(void) {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ ggml_backend_pzcl_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_pzcl_buffer_type_alloc_buffer,
            /* .alloc_buffer_n   = */ NULL,
            /* .get_alignment    = */ ggml_backend_pzcl_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // SIZE_MAX, splitting into multi-buffers is not supported
            /* .get_alloc_size   = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host          = */ ggml_backend_pzcl_buffer_type_is_host,
        },
        /* .device  = */ NULL,
        /* .context = */ NULL,
    };

    buft.device = ggml_backend_pzcl_reg_get_device(ggml_backend_pzcl_reg(), 0);

    return &buft;
}

// backend

static ggml_guid_t ggml_backend_pzcl_guid(void) {
    static ggml_guid guid = { 0x70, 0x7a, 0x63, 0x6c, 0x2d, 0x73, 0x63, 0x33, 0x73, 0x2d, 0x70, 0x65, 0x7a, 0x79, 0x00, 0x01 };
    return &guid;
}

static const char * ggml_backend_pzcl_get_name(ggml_backend_t backend) {
    return "PZCL";

    GGML_UNUSED(backend);
}

static void ggml_backend_pzcl_free(ggml_backend_t backend) {
    delete backend;
}

static void ggml_backend_pzcl_synchronize(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(pzcl_ctx().mutex);
    PZCL_CHECK(clFinish(pzcl_ctx().queue()));

    GGML_UNUSED(backend);
}

static void ggml_pzcl_mul_mat(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(ne00 == ne10);
    GGML_ASSERT(ne0 == ne01 && ne1 == ne11 && ne2 == ne12 && ne3 == ne13);

    const int K = (int) ne00;
    const int M = (int) ne01;
    const int N = (int) ne11;
    const int planes = (int) (ne12 * ne13);

    const cl_mem a_mem = pzcl_tensor_mem(src0);
    const cl_mem b_mem = pzcl_tensor_mem(src1);
    const cl_mem d_mem = pzcl_tensor_mem(dst);

    const cl_ulong a_off = (cl_ulong) pzcl_tensor_offset(src0);
    const cl_ulong b_off = (cl_ulong) pzcl_tensor_offset(src1);
    const cl_ulong d_off = (cl_ulong) pzcl_tensor_offset(dst);

    ggml_pzcl_device_context & ctx = pzcl_ctx();

    const bool contiguous = ggml_is_contiguous(src0) && ggml_is_contiguous(src1);
    const bool use_abt = contiguous && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);

    cl_kernel kernel;
    if (contiguous) {
        kernel = src0->type == GGML_TYPE_F32 ? ctx.k_mul_mat_A_BT() : ctx.k_mul_mat_f16_f32();
    } else {
        kernel = src0->type == GGML_TYPE_F32 ? ctx.k_mul_mat_strided_f32() : ctx.k_mul_mat_strided_f16();
    }

    const cl_int   c_K     = K;
    const cl_int   c_M     = M;
    const cl_int   c_N     = N;
    const cl_int   c_ne12  = (cl_int) ne12;
    const cl_int   c_ne02  = (cl_int) ne02;
    const cl_int   c_r2    = (cl_int) (ne12 / ne02);
    const cl_int   c_r3    = (cl_int) (ne13 / ne03);
    const cl_int   c_planes   = planes;

    cl_uint i = 0;
    if (use_abt) {
        // Only the backend maps ggml tensors to kernel A/B:
        //   kernel A = activation src1, shape [K, M=ne11, a_ne_2, a_ne_3]
        //   kernel B = weight    src0, shape [K, N=ne01, b_ne_2, b_ne_3]
        const cl_mem   a_act_mem = b_mem;
        const cl_ulong a_act_off = b_off;
        const cl_mem   b_w_mem   = a_mem;
        const cl_ulong b_w_off   = a_off;
        const cl_int   c_M_abt   = (cl_int) ne11; // A rows (activation seq)
        const cl_int   c_N_abt   = (cl_int) ne01; // B rows (weight features)
        const cl_int   c_a_ne_2  = (cl_int) ne12;
        const cl_int   c_a_ne_3  = (cl_int) ne13;
        const cl_int   c_b_ne_2  = (cl_int) ne02;
        const cl_int   c_b_ne_3  = (cl_int) ne03;

        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &a_act_mem));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &a_act_off));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &b_w_mem));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &b_w_off));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &d_mem));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &d_off));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_K));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_M_abt));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_N_abt));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_a_ne_2));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_a_ne_3));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_b_ne_2));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_b_ne_3));
    } else {
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &a_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &a_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &b_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &b_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &d_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &d_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_K));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_M));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_N));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_ne12));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_ne02));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_r2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_r3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_planes));

    if (!contiguous) {
        const cl_long ab1 = src0->nb[1], ab2 = src0->nb[2], ab3 = src0->nb[3];
        const cl_long bb1 = src1->nb[1], bb2 = src1->nb[2], bb3 = src1->nb[3];
        const cl_long db1 = dst->nb[1],  db2 = dst->nb[2],  db3 = dst->nb[3];

        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &ab1));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &ab2));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &ab3));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &bb1));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &bb2));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &bb3));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &db1));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &db2));
        PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long), &db3));
    }
    }


    const size_t gws = ctx.global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(ctx.queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));

}

static void ggml_pzcl_dup(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const cl_mem   s_mem = pzcl_tensor_mem(src0);
    const cl_mem   d_mem = pzcl_tensor_mem(dst);
    const cl_ulong s_off = (cl_ulong) pzcl_tensor_offset(src0);
    const cl_ulong d_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_long ne0 = src0->ne[0];
    const cl_long ne1 = src0->ne[1];
    const cl_long ne2 = src0->ne[2];
    const cl_long ne3 = src0->ne[3];
    const cl_long sb0 = src0->nb[0];
    const cl_long sb1 = src0->nb[1];
    const cl_long sb2 = src0->nb[2];
    const cl_long sb3 = src0->nb[3];

    const cl_int c_ts = (cl_int) ggml_type_size(src0->type);

    cl_kernel kernel = pzcl_ctx().k_dup_bytes();

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &s_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &s_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &d_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &d_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_ts));

    const size_t gws = pzcl_ctx().global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(pzcl_ctx().queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
}

static void ggml_pzcl_binary(const ggml_tensor * dst, bool mul) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const cl_mem   a_mem = pzcl_tensor_mem(src0);
    const cl_mem   b_mem = pzcl_tensor_mem(src1);
    const cl_mem   d_mem = pzcl_tensor_mem(dst);
    const cl_ulong a_off = (cl_ulong) pzcl_tensor_offset(src0);
    const cl_ulong b_off = (cl_ulong) pzcl_tensor_offset(src1);
    const cl_ulong d_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_long ne0 = src0->ne[0];
    const cl_long ne1 = src0->ne[1];
    const cl_long ne2 = src0->ne[2];
    const cl_long ne3 = src0->ne[3];
    const cl_long ne10 = src1->ne[0];
    const cl_long ne11 = src1->ne[1];
    const cl_long ne12 = src1->ne[2];
    const cl_long ne13 = src1->ne[3];
    const cl_long ab0 = src0->nb[0], ab1 = src0->nb[1], ab2 = src0->nb[2], ab3 = src0->nb[3];
    const cl_long bb0 = src1->nb[0], bb1 = src1->nb[1], bb2 = src1->nb[2], bb3 = src1->nb[3];
    const cl_long db0 = dst->nb[0],  db1 = dst->nb[1],  db2 = dst->nb[2],  db3 = dst->nb[3];


    ggml_pzcl_device_context & ctx = pzcl_ctx();
    const bool f32 = src0->type == GGML_TYPE_F32;
    cl_kernel kernel = mul ? (f32 ? ctx.k_mul_f32() : ctx.k_mul_f16())
                           : (f32 ? ctx.k_add_f32() : ctx.k_add_f16());

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &a_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &a_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &b_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &b_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &d_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &d_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne10));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne11));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne12));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne13));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ab0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ab1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ab2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ab3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &bb0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &bb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &bb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &bb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db3));

    const size_t gws = ctx.global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(ctx.queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));

}

static void ggml_pzcl_rms_norm(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const cl_mem   x_mem = pzcl_tensor_mem(src0);
    const cl_mem   y_mem = pzcl_tensor_mem(dst);
    const cl_mem   w_mem = pzcl_ctx().rms_scratch();
    const cl_ulong x_off = (cl_ulong) pzcl_tensor_offset(src0);
    const cl_ulong y_off = (cl_ulong) pzcl_tensor_offset(dst);
    const cl_ulong w_off = 0;

    const cl_long ne0 = src0->ne[0];
    const cl_long ne1 = src0->ne[1];
    const cl_long ne2 = src0->ne[2];
    const cl_long ne3 = src0->ne[3];
    const cl_long xb1 = src0->nb[1], xb2 = src0->nb[2], xb3 = src0->nb[3];
    const cl_long yb1 = dst->nb[1],  yb2 = dst->nb[2],  yb3 = dst->nb[3];

    const float eps = ggml_get_op_params_f32(dst, 0);

    cl_kernel kernel = pzcl_ctx().k_rms_norm_f32();

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &x_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &x_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &y_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &y_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &w_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &w_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &yb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &yb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &yb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(float),    &eps));

    const size_t gws = pzcl_ctx().global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(pzcl_ctx().queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
}

static void ggml_pzcl_rope(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const cl_mem   x_mem = pzcl_tensor_mem(src0);
    const cl_mem   p_mem = pzcl_tensor_mem(src1);
    const cl_mem   y_mem = pzcl_tensor_mem(dst);
    const cl_ulong x_off = (cl_ulong) pzcl_tensor_offset(src0);
    const cl_ulong p_off = (cl_ulong) pzcl_tensor_offset(src1);
    const cl_ulong y_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_long ne0 = src0->ne[0];
    const cl_long ne1 = src0->ne[1];
    const cl_long ne2 = src0->ne[2];
    const cl_long ne3 = src0->ne[3];
    const cl_long xb1 = src0->nb[1], xb2 = src0->nb[2], xb3 = src0->nb[3];
    const cl_long yb1 = dst->nb[1],  yb2 = dst->nb[2],  yb3 = dst->nb[3];
    const cl_long pb0 = src1->nb[0];

    const cl_int   c_n_dims   = ggml_get_op_params_i32(dst, 1);
    const cl_int   c_mode     = ggml_get_op_params_i32(dst, 2);
    const cl_float c_freq_b   = ggml_get_op_params_f32(dst, 5);
    const cl_float c_freq_s   = ggml_get_op_params_f32(dst, 6);
    const cl_float c_attn_f   = ggml_get_op_params_f32(dst, 8);
    const cl_float c_theta_s  = (cl_float) std::pow(c_freq_b, -2.0f / (float) c_n_dims);

    cl_kernel kernel = src0->type == GGML_TYPE_F32 ? pzcl_ctx().k_rope_f32() : pzcl_ctx().k_rope_f16();

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &x_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &x_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &p_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &p_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &y_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &y_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &yb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &yb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &yb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &pb0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_n_dims));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_mode));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_theta_s));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_freq_s));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_attn_f));

    const size_t gws = pzcl_ctx().global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(pzcl_ctx().queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
}

static void ggml_pzcl_glu(const ggml_tensor * dst) {
    const ggml_tensor * gate = dst->src[0];
    const ggml_tensor * up   = dst->src[1];

    const cl_mem   g_mem = pzcl_tensor_mem(gate);
    const cl_mem   u_mem = pzcl_tensor_mem(up);
    const cl_mem   d_mem = pzcl_tensor_mem(dst);
    const cl_ulong g_off = (cl_ulong) pzcl_tensor_offset(gate);
    const cl_ulong u_off = (cl_ulong) pzcl_tensor_offset(up);
    const cl_ulong d_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_long ne0 = dst->ne[0];
    const cl_long ne1 = dst->ne[1];
    const cl_long ne2 = dst->ne[2];
    const cl_long ne3 = dst->ne[3];
    const cl_long gb1 = gate->nb[1], gb2 = gate->nb[2], gb3 = gate->nb[3];
    const cl_long ub1 = up->nb[1],   ub2 = up->nb[2],   ub3 = up->nb[3];
    const cl_long db1 = dst->nb[1],  db2 = dst->nb[2],  db3 = dst->nb[3];


    cl_kernel kernel = dst->type == GGML_TYPE_F32 ? pzcl_ctx().k_swiglu_split_f32()
                                                  : pzcl_ctx().k_swiglu_split_f16();

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &g_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &g_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &u_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &u_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &d_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &d_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &gb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &gb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &gb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ub1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ub2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ub3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db3));

    const size_t gws = pzcl_ctx().global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(pzcl_ctx().queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
}

static void ggml_pzcl_get_rows(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const cl_mem   s_mem = pzcl_tensor_mem(src0);
    const cl_mem   i_mem = pzcl_tensor_mem(src1);
    const cl_mem   d_mem = pzcl_tensor_mem(dst);
    const cl_ulong s_off = (cl_ulong) pzcl_tensor_offset(src0);
    const cl_ulong i_off = (cl_ulong) pzcl_tensor_offset(src1);
    const cl_ulong d_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_long nc   = src0->ne[0];
    const cl_long ne10 = src1->ne[0];
    const cl_long ne11 = src1->ne[1];
    const cl_long ne12 = src1->ne[2];
    const cl_long sb1 = src0->nb[1], sb2 = src0->nb[2], sb3 = src0->nb[3];
    const cl_long ib0 = src1->nb[0], ib1 = src1->nb[1], ib2 = src1->nb[2];


    ggml_pzcl_device_context & ctx = pzcl_ctx();
    cl_kernel kernel = src0->type == GGML_TYPE_F16 ? ctx.k_get_rows_f16() : ctx.k_get_rows_u32();

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &s_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &s_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &i_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &i_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &d_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &d_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &nc));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne10));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne11));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne12));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ib0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ib1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ib2));

    const size_t gws = ctx.global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(ctx.queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));

}

static void ggml_pzcl_set_rows(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // values
    const ggml_tensor * src1 = dst->src[1]; // indices

    const cl_mem   s_mem = pzcl_tensor_mem(src0);
    const cl_mem   i_mem = pzcl_tensor_mem(src1);
    const cl_mem   d_mem = pzcl_tensor_mem(dst);
    const cl_ulong s_off = (cl_ulong) pzcl_tensor_offset(src0);
    const cl_ulong i_off = (cl_ulong) pzcl_tensor_offset(src1);
    const cl_ulong d_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_long nc   = dst->ne[0];
    const cl_long nr   = src0->ne[1];
    const cl_long ne1  = dst->ne[1];
    const cl_long ne02 = dst->ne[2], ne03 = dst->ne[3];
    const cl_long ne11 = src1->ne[1], ne12 = src1->ne[2];
    const cl_long sb1 = src0->nb[1], sb2 = src0->nb[2], sb3 = src0->nb[3];
    const cl_long ib0 = src1->nb[0], ib1 = src1->nb[1], ib2 = src1->nb[2];
    const cl_long db1 = dst->nb[1],  db2 = dst->nb[2],  db3 = dst->nb[3];


    ggml_pzcl_device_context & ctx = pzcl_ctx();
    const bool conv = src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16;
    const bool i64  = src1->type == GGML_TYPE_I64;

    cl_kernel kernel;
    if (conv) {
        kernel = i64 ? ctx.k_set_rows_f32_to_f16_i64() : ctx.k_set_rows_f32_to_f16_i32();
    } else {
        kernel = i64 ? ctx.k_set_rows_bytes_i64() : ctx.k_set_rows_bytes_i32();
    }

    const cl_long nc_arg = conv ? nc : nc * (cl_long) ggml_type_size(dst->type);

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &s_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &s_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &i_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &i_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &d_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &d_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &nc_arg));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &nr));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne02));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne03));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne11));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne12));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &sb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ib0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ib1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ib2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db3));

    const size_t gws = ctx.global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(ctx.queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));

}

static void ggml_pzcl_soft_max(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * mask = dst->src[1];

    const cl_mem   x_mem = pzcl_tensor_mem(src0);
    const cl_ulong x_off = (cl_ulong) pzcl_tensor_offset(src0);
    const cl_mem   m_mem = mask != nullptr ? pzcl_tensor_mem(mask) : x_mem;
    const cl_ulong m_off = mask != nullptr ? (cl_ulong) pzcl_tensor_offset(mask) : 0;
    const cl_mem   d_mem = pzcl_tensor_mem(dst);
    const cl_ulong d_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_long ne0 = dst->ne[0];
    const cl_long ne1 = dst->ne[1];
    const cl_long ne2 = dst->ne[2];
    const cl_long ne3 = dst->ne[3];
    const cl_long xb1 = src0->nb[1], xb2 = src0->nb[2], xb3 = src0->nb[3];
    const cl_long db1 = dst->nb[1],  db2 = dst->nb[2],  db3 = dst->nb[3];
    const cl_long mb1 = mask != nullptr ? (cl_long) mask->nb[1] : 0;
    const cl_long mb2 = mask != nullptr ? (cl_long) mask->nb[2] : 0;
    const cl_long mb3 = mask != nullptr ? (cl_long) mask->nb[3] : 0;
    const cl_long m_ne12 = mask != nullptr ? mask->ne[2] : 1;
    const cl_long m_ne13 = mask != nullptr ? mask->ne[3] : 1;

    const cl_float c_scale    = ggml_get_op_params_f32(dst, 0);
    const cl_float c_max_bias = ggml_get_op_params_f32(dst, 1);
    const cl_int   c_has_mask = mask != nullptr ? 1 : 0;
    const cl_int   c_mask_f16 = mask != nullptr && mask->type == GGML_TYPE_F16 ? 1 : 0;

    cl_kernel kernel = pzcl_ctx().k_soft_max_f32();

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &x_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &x_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &m_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &d_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &d_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &ne3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &xb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &db3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &m_ne12));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &m_ne13));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_scale));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_max_bias));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_has_mask));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_int),   &c_mask_f16));

    const size_t gws = pzcl_ctx().global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(pzcl_ctx().queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
}

static void ggml_pzcl_flash_decode_ext(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    ggml_pzcl_device_context & ctx = pzcl_ctx();

    const cl_mem   q_mem = pzcl_tensor_mem(q);
    const cl_ulong q_off = (cl_ulong) pzcl_tensor_offset(q);
    const cl_mem   k_mem = pzcl_tensor_mem(k);
    const cl_ulong k_off = (cl_ulong) pzcl_tensor_offset(k);
    const cl_mem   v_mem = pzcl_tensor_mem(v);
    const cl_ulong v_off = (cl_ulong) pzcl_tensor_offset(v);
    const cl_mem   o_mem = pzcl_tensor_mem(dst);
    const cl_ulong o_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_mem   m_mem = mask  != nullptr ? pzcl_tensor_mem(mask)  : o_mem;
    const cl_ulong m_off = mask  != nullptr ? (cl_ulong) pzcl_tensor_offset(mask)  : (cl_ulong) 0;
    const cl_mem   s_mem = sinks != nullptr ? pzcl_tensor_mem(sinks) : o_mem;
    const cl_ulong s_off = sinks != nullptr ? (cl_ulong) pzcl_tensor_offset(sinks) : (cl_ulong) ~0ULL;

    const cl_long c_B    = (cl_long) q->ne[3];
    const cl_long c_H    = (cl_long) q->ne[2];
    const cl_long c_KV_H = (cl_long) k->ne[2];
    const cl_long c_nkv  = (cl_long) k->ne[1];

    const cl_long qb2 = (cl_long) q->nb[2], qb3 = (cl_long) q->nb[3];
    const cl_long kb1 = (cl_long) k->nb[1], kb2 = (cl_long) k->nb[2], kb3 = (cl_long) k->nb[3];
    const cl_long vb1 = (cl_long) v->nb[1], vb2 = (cl_long) v->nb[2], vb3 = (cl_long) v->nb[3];

    const cl_long mb1 = mask != nullptr ? (cl_long) mask->nb[1] : 0;
    const cl_long mb2 = mask != nullptr ? (cl_long) mask->nb[2] : 0;
    const cl_long mb3 = mask != nullptr ? (cl_long) mask->nb[3] : 0;
    const cl_long m_ne2 = mask != nullptr ? (cl_long) mask->ne[2] : 1;
    const cl_long m_ne3 = mask != nullptr ? (cl_long) mask->ne[3] : 1;

    const float sm_scale = ggml_get_op_params_f32(dst, 0);
    const float max_bias = ggml_get_op_params_f32(dst, 1);

    const int64_t n_head_log2 = (int64_t) 1 << (int64_t) floor(log2((double) q->ne[2]));
    const float   log2_m0 = -max_bias / (float) n_head_log2;
    const float   log2_m1 = -(max_bias / 2.0f) / (float) n_head_log2;

    const int64_t ncity = ctx.pe_count / 16;
    const size_t ws_bytes = (size_t) ncity * 66624;
    const cl_mem ws_mem = pzcl_fa_scratch(ctx, ws_bytes);

    const cl_float c_scale  = sm_scale;
    const cl_float c_lm0    = log2_m0;
    const cl_float c_lm1    = log2_m1;

    cl_kernel kernel = ctx.k_flash_decode();

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &q_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &q_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &k_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &k_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &v_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &v_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &o_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &m_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &s_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &s_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &ws_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_B));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_H));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_KV_H));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_nkv));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &qb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &qb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &kb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &kb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &kb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &vb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &vb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &vb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &m_ne2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &m_ne3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_scale));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_lm0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_lm1));

    const size_t gws = ctx.global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(ctx.queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
}

static void ggml_pzcl_flash_attn_ext(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    ggml_pzcl_device_context & ctx = pzcl_ctx();

    static const bool decode_disabled = [] {
        const char * e = std::getenv("GGML_PZCL_FA_DECODE");
        return e != nullptr && std::strcmp(e, "0") == 0;
    } ();
    if (q->ne[1] == 1 && ctx.fa_decode_available && !decode_disabled) {
        ggml_pzcl_flash_decode_ext(dst);
        return;
    }

    const cl_mem   q_mem = pzcl_tensor_mem(q);
    const cl_ulong q_off = (cl_ulong) pzcl_tensor_offset(q);
    const cl_mem   k_mem = pzcl_tensor_mem(k);
    const cl_ulong k_off = (cl_ulong) pzcl_tensor_offset(k);
    const cl_mem   v_mem = pzcl_tensor_mem(v);
    const cl_ulong v_off = (cl_ulong) pzcl_tensor_offset(v);
    const cl_mem   o_mem = pzcl_tensor_mem(dst);
    const cl_ulong o_off = (cl_ulong) pzcl_tensor_offset(dst);

    const cl_mem   m_mem = mask  != nullptr ? pzcl_tensor_mem(mask)  : o_mem;
    const cl_ulong m_off = mask  != nullptr ? (cl_ulong) pzcl_tensor_offset(mask)  : (cl_ulong) 0;
    const cl_mem   s_mem = sinks != nullptr ? pzcl_tensor_mem(sinks) : o_mem;
    const cl_ulong s_off = sinks != nullptr ? (cl_ulong) pzcl_tensor_offset(sinks) : (cl_ulong) ~0ULL;

    const cl_long c_B    = (cl_long) q->ne[3];
    const cl_long c_H    = (cl_long) q->ne[2];
    const cl_long c_KV_H = (cl_long) k->ne[2];
    const cl_long c_nkv  = (cl_long) k->ne[1];
    const cl_long c_nq   = (cl_long) q->ne[1];

    const cl_long qb1 = (cl_long) q->nb[1], qb2 = (cl_long) q->nb[2], qb3 = (cl_long) q->nb[3];
    const cl_long kb1 = (cl_long) k->nb[1], kb2 = (cl_long) k->nb[2], kb3 = (cl_long) k->nb[3];
    const cl_long vb1 = (cl_long) v->nb[1], vb2 = (cl_long) v->nb[2], vb3 = (cl_long) v->nb[3];

    const cl_long mb1 = mask != nullptr ? (cl_long) mask->nb[1] : 0;
    const cl_long mb2 = mask != nullptr ? (cl_long) mask->nb[2] : 0;
    const cl_long mb3 = mask != nullptr ? (cl_long) mask->nb[3] : 0;
    const cl_long m_ne2 = mask != nullptr ? (cl_long) mask->ne[2] : 1;
    const cl_long m_ne3 = mask != nullptr ? (cl_long) mask->ne[3] : 1;

    const float sm_scale = ggml_get_op_params_f32(dst, 0);
    const float max_bias = ggml_get_op_params_f32(dst, 1);

    // ALiBi: m0 = 2^(-max_bias/nhl2), m1 = 2^(-(max_bias/2)/nhl2); pass log2 values to avoid pow() on device
    const int64_t n_head_log2 = (int64_t) 1 << (int64_t) floor(log2((double) q->ne[2]));
    const float   log2_m0 = -max_bias / (float) n_head_log2;
    const float   log2_m1 = -(max_bias / 2.0f) / (float) n_head_log2;

    // workspace layout must match the kernel
    const int64_t ncity   = ctx.pe_count / 16;
    const int64_t n_kt    = (k->ne[1] + 63) / 64;

    const size_t city_bytes = (size_t) ncity * 32896;
    const size_t kt_off     = (city_bytes + 63) & ~(size_t) 63;
    const size_t kt_bytes   = (size_t) q->ne[3] * (size_t) k->ne[2] * 128 * (size_t) n_kt * 64 * sizeof(uint16_t);
    const size_t ws_bytes   = kt_off + kt_bytes;

    const cl_mem   ws_mem = pzcl_fa_scratch(ctx, ws_bytes);

    const cl_float c_scale  = sm_scale;
    const cl_float c_lm0    = log2_m0;
    const cl_float c_lm1    = log2_m1;

    cl_kernel kernel = ctx.k_flash_attn();

    cl_uint i = 0;
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &q_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &q_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &k_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &k_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &v_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &v_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &o_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &o_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &m_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &m_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &s_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &s_off));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &ws_mem));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_B));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_H));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_KV_H));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_nkv));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &c_nq));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &qb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &qb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &qb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &kb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &kb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &kb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &vb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &vb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &vb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb1));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &mb3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &m_ne2));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_long),  &m_ne3));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_scale));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_lm0));
    PZCL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_float), &c_lm1));

    const size_t gws = ctx.global_work_size;
    PZCL_CHECK(clEnqueueNDRangeKernel(ctx.queue(), kernel, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
}

static enum ggml_status ggml_backend_pzcl_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    ggml_pzcl_device_context & ctx = pzcl_ctx();

    std::lock_guard<std::mutex> lock(ctx.mutex);

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node)) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_MUL_MAT:
                ggml_pzcl_mul_mat(node);
                break;
            case GGML_OP_DUP:
            case GGML_OP_CONT:
                ggml_pzcl_dup(node);
                break;
            case GGML_OP_SOFT_MAX:
                ggml_pzcl_soft_max(node);
                break;
            case GGML_OP_ADD:
                ggml_pzcl_binary(node, false);
                break;
            case GGML_OP_MUL:
                ggml_pzcl_binary(node, true);
                break;
            case GGML_OP_RMS_NORM:
                ggml_pzcl_rms_norm(node);
                break;
            case GGML_OP_ROPE:
                ggml_pzcl_rope(node);
                break;
            case GGML_OP_GLU:
                ggml_pzcl_glu(node);
                break;
            case GGML_OP_GET_ROWS:
                ggml_pzcl_get_rows(node);
                break;
            case GGML_OP_SET_ROWS:
                ggml_pzcl_set_rows(node);
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                ggml_pzcl_flash_attn_ext(node);
                break;
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;
            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }

    PZCL_CHECK(clFinish(ctx.queue()));

    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(backend);
}

static ggml_backend_i ggml_backend_pzcl_i = {
    /* .get_name           = */ ggml_backend_pzcl_get_name,
    /* .free               = */ ggml_backend_pzcl_free,
    /* .set_tensor_async   = */ NULL,
    /* .get_tensor_async   = */ NULL,
    /* .set_tensor_2d_async= */ NULL,
    /* .get_tensor_2d_async= */ NULL,
    /* .cpy_tensor_async   = */ NULL,
    /* .synchronize        = */ ggml_backend_pzcl_synchronize,
    /* .graph_plan_create  = */ NULL,
    /* .graph_plan_free    = */ NULL,
    /* .graph_plan_update  = */ NULL,
    /* .graph_plan_compute = */ NULL,
    /* .graph_compute      = */ ggml_backend_pzcl_graph_compute,
    /* .event_record       = */ NULL,
    /* .event_wait         = */ NULL,
    /* .graph_optimize     = */ NULL,
};

// device

static const char * ggml_backend_pzcl_device_get_name(ggml_backend_dev_t dev) {
    return "PZCL0";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_pzcl_device_get_description(ggml_backend_dev_t dev) {
    return pzcl_ctx().name.c_str();

    GGML_UNUSED(dev);
}

static void ggml_backend_pzcl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    const ggml_pzcl_device_context & ctx = pzcl_ctx();
    const size_t used = ctx.used_bytes.load();
    *total = ctx.global_mem;
    *free  = ctx.global_mem > used ? ctx.global_mem - used : 0;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_pzcl_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_pzcl_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_pzcl_device_get_name(dev);
    props->description = ggml_backend_pzcl_device_get_description(dev);
    props->type        = ggml_backend_pzcl_device_get_type(dev);
    props->device_id   = nullptr;
    ggml_backend_pzcl_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                = */ false,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ false,
        /* .events               = */ false,
        /* .mmap_support         = */ false,
    };
}

static ggml_backend_t ggml_backend_pzcl_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    pzcl_ensure_init();
    if (!pzcl_ctx().available) {
        return nullptr;
    }

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_pzcl_guid(),
        /* .iface   = */ ggml_backend_pzcl_i,
        /* .device  = */ dev,
        /* .context = */ nullptr,
    };

    return backend;

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_pzcl_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_pzcl_buffer_type();

    GGML_UNUSED(dev);
}

static bool ggml_backend_pzcl_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];

            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
                return false;
            }
            if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                return false;
            }
            if (ggml_is_empty(src0) || ggml_is_empty(src1) || ggml_is_empty(op)) {
                return false;
            }
            if (!ggml_is_contiguous(op)) {
                return false;
            }
            if (src0->nb[0] != ggml_type_size(src0->type) ||
                src1->nb[0] != sizeof(float) ||
                op->nb[0]   != sizeof(float)) {
                return false;
            }
            if (src0->ne[0] != src1->ne[0]) {
                return false;
            }
            if (op->ne[0] != src0->ne[1] || op->ne[1] != src1->ne[1]) {
                return false;
            }
            if (src0->ne[2] == 0 || src0->ne[3] == 0) {
                return false;
            }
            if (op->ne[2] % src0->ne[2] != 0 || op->ne[3] % src0->ne[3] != 0) {
                return false;
            }
            if (src0->view_offs % ggml_type_size(src0->type) != 0 ||
                src1->view_offs % sizeof(float) != 0 ||
                op->view_offs   % sizeof(float) != 0) {
                return false;
            }
            if (src0->ne[0] > INT_MAX || src0->ne[1] > INT_MAX || src1->ne[1] > INT_MAX) {
                return false;
            }
            if (op->ne[2] * op->ne[3] > INT_MAX) {
                return false;
            }
            return true;
        }

        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (src0->type != src1->type || src0->type != op->type) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) {
                return false;
            }
            if (ggml_is_empty(src0) || ggml_is_empty(src1) || ggml_is_empty(op)) {
                return false;
            }
            const size_t ts = ggml_type_size(op->type);
            if (src0->nb[0] != ts || src1->nb[0] != ts || op->nb[0] != ts) {
                return false;
            }
            if (!ggml_are_same_shape(src0, op) || !ggml_can_repeat(src1, src0)) {
                return false;
            }
            if (src0->view_offs % ts != 0 || src1->view_offs % ts != 0 || op->view_offs % ts != 0) {
                return false;
            }
            return true;
        }

        case GGML_OP_GET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src0 == nullptr || src1 == nullptr || src1->type != GGML_TYPE_I32) {
                return false;
            }
            if (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32) {
                if (op->type != GGML_TYPE_F32) {
                    return false;
                }
            } else if (src0->type == GGML_TYPE_I32) {
                if (op->type != GGML_TYPE_I32) {
                    return false;
                }
            } else {
                return false;
            }
            if (ggml_is_empty(op) || !ggml_is_contiguous(op)) {
                return false;
            }
            const size_t ts = ggml_type_size(src0->type);
            if (src0->nb[0] != ts || src1->nb[0] != sizeof(int32_t) || op->nb[0] != sizeof(int32_t)) {
                return false;
            }
            if (src0->ne[2] != src1->ne[1] || src0->ne[3] != src1->ne[2] || src1->ne[3] != 1) {
                return false;
            }
            if (op->ne[0] != src0->ne[0]) {
                return false;
            }
            if (src0->view_offs % ts != 0 || src1->view_offs % 4 != 0 || op->view_offs % 4 != 0) {
                return false;
            }
            return true;
        }

        case GGML_OP_SET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
                return false;
            }
            if (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) {
                return false;
            }
            const bool conv = src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16;
            if (!conv && src0->type != op->type) {
                return false;
            }
            const size_t ts_src = ggml_type_size(src0->type);
            const size_t ts_dst = ggml_type_size(op->type);
            if (src0->nb[0] != ts_src || op->nb[0] != ts_dst) {
                return false;
            }
            if (op->ne[0] != src0->ne[0] || op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) {
                return false;
            }
            if (src0->ne[1] != src1->ne[0]) {
                return false;
            }
            if (src1->ne[1] == 0 || src1->ne[2] == 0) {
                return false;
            }
            if (op->ne[2] % src1->ne[1] != 0 || op->ne[3] % src1->ne[2] != 0 || src1->ne[3] != 1) {
                return false;
            }
            const size_t isz = src1->type == GGML_TYPE_I64 ? sizeof(int64_t) : sizeof(int32_t);
            if (src1->nb[0] != isz) {
                return false;
            }
            if (src0->view_offs % ts_src != 0 || op->view_offs % ts_dst != 0 || src1->view_offs % isz != 0) {
                return false;
            }
            if (ggml_is_empty(op)) {
                return false;
            }
            return true;
        }

        case GGML_OP_SOFT_MAX: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * mask = op->src[1];
            const struct ggml_tensor * sinks = op->src[2];
            if (src0 == nullptr || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (sinks != nullptr) {
                return false;
            }
            if (ggml_is_empty(op) || !ggml_are_same_shape(src0, op)) {
                return false;
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
                return false;
            }
            if (mask != nullptr) {
                if (mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) {
                    return false;
                }
                if (!ggml_is_contiguous(mask)) {
                    return false;
                }
                const size_t mts = ggml_type_size(mask->type);
                if (mask->nb[0] != mts || mask->view_offs % mts != 0) {
                    return false;
                }
                if (mask->ne[0] != op->ne[0] || mask->ne[1] < op->ne[1]) {
                    return false;
                }
                if (op->ne[2] % mask->ne[2] != 0 || op->ne[3] % mask->ne[3] != 0) {
                    return false;
                }
            }
            if (src0->view_offs % sizeof(float) != 0 || op->view_offs % sizeof(float) != 0) {
                return false;
            }
            return true;
        }

        case GGML_OP_GLU: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (ggml_get_op_params_i32(op, 0) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(op, 1) != 0) {
                return false;
            }
            if (src0->type != src1->type || src0->type != op->type) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) {
                return false;
            }
            if (ggml_is_empty(op) || !ggml_are_same_shape(src0, src1) || !ggml_are_same_shape(src0, op)) {
                return false;
            }
            const size_t ts = ggml_type_size(op->type);
            if (src0->nb[0] != ts || src1->nb[0] != ts || op->nb[0] != ts) {
                return false;
            }
            if (src0->view_offs % ts != 0 || src1->view_offs % ts != 0 || op->view_offs % ts != 0) {
                return false;
            }
            return true;
        }

        case GGML_OP_ROPE: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * src2 = op->src[2];
            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (src0->type != op->type || (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16)) {
                return false;
            }
            if (src1->type != GGML_TYPE_I32 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
                return false;
            }
            if (src1->nb[0] != sizeof(int32_t) || src1->ne[0] != src0->ne[2]) {
                return false;
            }
            if (src2 != nullptr) {
                return false;
            }
            const int   n_dims     = ggml_get_op_params_i32(op, 1);
            const int   mode       = ggml_get_op_params_i32(op, 2);
            const int   n_offs     = ggml_get_op_params_i32(op, 15);
            const float ext_factor = ggml_get_op_params_f32(op, 7);
            const float freq_base  = ggml_get_op_params_f32(op, 5);
            if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
                return false;
            }
            if (n_dims <= 0 || n_dims % 2 != 0 || n_dims > src0->ne[0] || src0->ne[0] % 2 != 0) {
                return false;
            }
            if (ext_factor != 0.0f || n_offs != 0 || freq_base <= 0.0f) {
                return false;
            }
            const size_t ts = ggml_type_size(op->type);
            if (src0->nb[0] != ts || op->nb[0] != ts) {
                return false;
            }
            if (src0->view_offs % ts != 0 || op->view_offs % ts != 0 || src1->view_offs % 4 != 0) {
                return false;
            }
            if (ggml_is_empty(op)) {
                return false;
            }
            return true;
        }

        case GGML_OP_RMS_NORM: {
            const struct ggml_tensor * src0 = op->src[0];
            if (src0 == nullptr || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (ggml_is_empty(op) || !ggml_are_same_shape(src0, op)) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
                return false;
            }
            if (src0->view_offs % sizeof(float) != 0 || op->view_offs % sizeof(float) != 0) {
                return false;
            }
            return true;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            // fa kernel only supports head_dim 128, q f32, k/v f16, f16 mask
            if (!pzcl_ctx().fa_available) return false;
            if (op->src[5] != nullptr) return false;          // kv_rows is not supported
            const ggml_tensor * q     = op->src[0];
            const ggml_tensor * k     = op->src[1];
            const ggml_tensor * v     = op->src[2];
            const ggml_tensor * mask  = op->src[3];
            const ggml_tensor * sinks = op->src[4];
            if (q->type != GGML_TYPE_F32) return false;
            if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) return false;
            if (q->ne[0] != 128 || v->ne[0] != 128) return false;
            if (q->ne[1] <= 0 || k->ne[1] <= 0) return false;
            if (q->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (k->nb[0] != sizeof(ggml_fp16_t) || v->nb[0] != sizeof(ggml_fp16_t)) return false;
            if (q->ne[2] % k->ne[2] != 0 || q->ne[2] % v->ne[2] != 0) return false;
            if (q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3]) return false;
            if (ggml_get_op_params_f32(op, 2) != 0.0f) return false;   // logit_softcap is not supported
            if (mask != nullptr) {
                if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask)) return false;
                if (mask->ne[0] < k->ne[1]) return false;
                if (mask->ne[1] != q->ne[1]) return false;
                if (q->ne[2] % mask->ne[2] != 0 || q->ne[3] % mask->ne[3] != 0) return false;
            }
            if (sinks != nullptr) {
                if (sinks->type != GGML_TYPE_F32) return false;
                if (sinks->ne[0] != q->ne[2] || sinks->nb[0] != sizeof(float)) return false;
            }
            if (pzcl_ctx().pe_count % 16 != 0) return false;
            return true;
        }
        case GGML_OP_DUP:
        case GGML_OP_CONT: {
            const struct ggml_tensor * src0 = op->src[0];
            if (src0 == nullptr || src0->type != op->type) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16 &&
                op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_I16) {
                return false;
            }
            if (ggml_is_empty(op) || !ggml_is_contiguous(op)) {
                return false;
            }
            const size_t ts = ggml_type_size(op->type);
            if (op->nb[0] != ts || src0->view_offs % ts != 0 || op->view_offs % ts != 0) {
                return false;
            }
            return true;
        }

        default:
            return false;
    }

    GGML_UNUSED(dev);
}

static bool ggml_backend_pzcl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == ggml_backend_pzcl_buffer_type();

    GGML_UNUSED(dev);
}

static ggml_backend_device_i ggml_backend_pzcl_device_i = {
    /* .get_name             = */ ggml_backend_pzcl_device_get_name,
    /* .get_description      = */ ggml_backend_pzcl_device_get_description,
    /* .get_memory           = */ ggml_backend_pzcl_device_get_memory,
    /* .get_type             = */ ggml_backend_pzcl_device_get_type,
    /* .get_props            = */ ggml_backend_pzcl_device_get_props,
    /* .init_backend         = */ ggml_backend_pzcl_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_pzcl_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_pzcl_device_supports_op,
    /* .supports_buft        = */ ggml_backend_pzcl_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// registry

static const char * ggml_backend_pzcl_reg_get_name(ggml_backend_reg_t reg) {
    return "PZCL";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_pzcl_reg_get_device_count(ggml_backend_reg_t reg) {
    pzcl_ensure_init();
    return pzcl_ctx().available ? 1 : 0;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_pzcl_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device dev = {
        /* .iface   = */ ggml_backend_pzcl_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &dev;

    GGML_UNUSED(index);
}

static ggml_backend_reg_i ggml_backend_pzcl_reg_i = {
    /* .get_name         = */ ggml_backend_pzcl_reg_get_name,
    /* .get_device_count = */ ggml_backend_pzcl_reg_get_device_count,
    /* .get_device       = */ ggml_backend_pzcl_reg_get_device,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_pzcl_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_pzcl_reg_i,
        /* .context     = */ nullptr,
    };

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_pzcl_reg)
