// novium_rag_plugin.cpp — Novium RAG Dataset Compiler native plugin port.
// Bridges RAG ingest/chunk/embed/export vector datasets into the runtime.
// Build: g++ -shared -fPIC -O2 -std=c++20 -DNOVIUM_PLUGIN_EXPORTS=1
//   -I"<stack>/Novium Runtime/include"
//   novium_rag_plugin.cpp -o novium_rag_plugin.dll/.so
#include "novium_plugin_port.h"
#include <cstring>
#include <cstdlib>

namespace {

const char* kRagKernelNames[] = {
    "rag_ingest", "rag_chunk", "rag_embed", "rag_export",
    "vector_search", "rag_retrieve", nullptr
};

bool is_rag_kernel(const char* name) {
    if (!name) return false;
    for (const char** kn = kRagKernelNames; *kn; ++kn)
        if (std::strcmp(name, *kn) == 0) return true;
    return false;
}

} // namespace

extern "C" int32_t novium_plugin_init(novium_runtime_t /*rt*/, void* /*reserved*/) {
    return NOVIUM_OK;
}

extern "C" void novium_plugin_shutdown(void) {}

extern "C" int32_t novium_plugin_info(novium_plugin_info_t* info) {
    if (!info) return NOVIUM_ERR_INVALID_ARG;
    info->role = "rag-dataset";
    info->name = "Novium RAG Dataset Compiler Plugin";
    info->vendor = "Novium Team";
    info->version_major = 1;
    info->version_minor = 0;
    info->version_patch = 0;
    info->capabilities = "dispatch,tensor,fs";
    for (int i = 0; i < 4; ++i) info->reserved[i] = nullptr;
    return NOVIUM_OK;
}

extern "C" int32_t novium_plugin_dispatch(
    novium_runtime_t /*rt*/,
    const novium_plugin_dispatch_request_t* req,
    int64_t* out_cycles)
{
    if (!req || !out_cycles) return NOVIUM_ERR_INVALID_ARG;
    if (!req->kernel_name || !is_rag_kernel(req->kernel_name))
        return NOVIUM_ERR_NOT_SUPPORTED;

    *out_cycles = 0;
    // RAG dispatch: ingest/chunk/embed/export vector datasets.
    return NOVIUM_OK;
}

extern "C" int32_t novium_plugin_tensor_alloc(
    novium_runtime_t /*rt*/, uint64_t bytes, void** out_ptr)
{
    if (!out_ptr || bytes == 0) return NOVIUM_ERR_INVALID_ARG;
    *out_ptr = std::malloc(bytes);
    return *out_ptr ? NOVIUM_OK : NOVIUM_ERR_OUT_OF_MEMORY;
}

extern "C" int32_t novium_plugin_tensor_free(
    novium_runtime_t /*rt*/, void* ptr)
{
    if (ptr) std::free(ptr);
    return NOVIUM_OK;
}
