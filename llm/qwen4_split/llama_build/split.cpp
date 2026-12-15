// One half of Qwen 4 under llama.cpp, for llm/qwen4_split/llama.py (ctypes). The other half runs on the other PC.
// Needs llama.dll built with qwen4-split.patch; the ggml DLLs are the official ones of the same release.
#include "llama.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define API extern "C" __declspec(dllexport)

struct half {
    llama_model     * model = nullptr;
    llama_context   * ctx   = nullptr;
    llama_batch_ext * batch = nullptr;
    int part = 0, n_vocab = 0, n_wide = 0;
};

static std::string g_err;
static bool g_quiet = true;

static void on_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) { g_err += text; }
    if (!g_quiet || level == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); }
}

API const char * sp_error() { return g_err.c_str(); }

API void sp_close(half * h) {
    if (!h) { return; }
    if (h->batch) { llama_batch_ext_free(h->batch); }
    if (h->ctx)   { llama_free(h->ctx); }
    if (h->model) { llama_model_free(h->model); }
    delete h;
}

// dir: the folder of the ggml DLLs; part: 0 whole model, 1 first layers, 2 last layers;
// ram: pattern of the weights kept in RAM and computed by the processor ("" for none)
API half * sp_open(const char * dir, const char * path, int part, const char * device, const char * ram,
                   int threads, int n_ctx, int n_ubatch, int wide, int verbose) {
    g_err.clear();
    g_quiet = !verbose;
    llama_log_set(on_log, nullptr);
    static bool loaded = false;
    if (!loaded) { ggml_backend_load_all_from_path(dir); llama_backend_init(); loaded = true; }

    const bool cpu = strcmp(device, "CPU") == 0;            // only for checks: no card at all
    ggml_backend_dev_t devs[2] = { cpu ? nullptr : ggml_backend_dev_by_name(device), nullptr };
    if (!devs[0] && !cpu) { g_err += std::string("no device ") + device; return nullptr; }

    auto mp = llama_model_default_params();
    mp.devices = devs;
    mp.n_gpu_layers = cpu ? 0 : 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    // the load mode stays the mapped one: LLAMA_LOAD_MODE_NONE gave a half that wrote only "!!!!"
    const std::string pattern = ram;
    llama_model_tensor_buft_override over[2] = { { pattern.c_str(), ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    if (!pattern.empty()) { mp.tensor_buft_overrides = over; }

    half * h = new half;
    h->part = part;
    h->n_wide = wide;
    h->model = llama_model_load_from_file(path, mp);
    if (!h->model) { sp_close(h); return nullptr; }
    h->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(h->model));

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = cp.n_ubatch = n_ubatch;
    cp.n_seq_max = 1;
    cp.n_outputs_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = true;
    h->ctx = llama_init_from_model(h->model, cp);
    if (!h->ctx) { sp_close(h); return nullptr; }
    if (part == 1) { llama_set_embeddings_nextn(h->ctx, true, false); }
    h->batch = llama_batch_ext_init(h->ctx);
    return h;
}

API int sp_vocab(half * h) { return h->n_vocab; }

// n tokens from position past on. part 1 writes n*wide numbers (the streams), part 2 and the whole
// model the scores after the last token. streams: part 2's input, n*wide numbers.
API int sp_step(half * h, const int32_t * ids, const float * streams, int n, int past, float * out) {
    g_err.clear();
    llama_batch_ext_clear(h->batch);
    for (int i = 0; i < n; ++i) {
        const int at = llama_batch_ext_add_token(h->batch, 0, ids[i]);
        const llama_pos pos = past + i;
        if (at < 0 || !llama_batch_ext_set_pos(h->batch, at, &pos)) { g_err += "batch"; return -100; }
        if (h->part == 2) {
            const llama_embd e = { streams + (size_t) i * h->n_wide, 1, (size_t) h->n_wide };
            if (!llama_batch_ext_set_embd_state(h->batch, at, e)) { g_err += "streams"; return -101; }
        }
        if (h->part != 1 && i == n - 1) { llama_batch_ext_set_output_logits(h->batch, at, true); }
    }
    const int rc = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, h->batch);
    if (rc != 0) { return rc; }
    const float * r = h->part == 1 ? llama_get_embeddings_nextn(h->ctx) : llama_get_logits_ith(h->ctx, -1);
    if (!r) { g_err += "no result"; return -102; }
    memcpy(out, r, sizeof(float) * (h->part == 1 ? (size_t) n * h->n_wide : (size_t) h->n_vocab));
    return 0;
}

API void   sp_reset(half * h)                                    { llama_memory_clear(llama_get_memory(h->ctx), false); }
API size_t sp_state_size(half * h)                               { return llama_state_seq_get_size_ext(h->ctx, 0, 0); }
API size_t sp_state_get(half * h, uint8_t * to, size_t size)     { return llama_state_seq_get_data_ext(h->ctx, to, size, 0, 0); }
API size_t sp_state_set(half * h, const uint8_t * from, size_t size) {
    llama_memory_clear(llama_get_memory(h->ctx), false);
    return llama_state_seq_set_data_ext(h->ctx, from, size, 0, 0);
}
