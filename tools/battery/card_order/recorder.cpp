// Every driver call that orders or touches card memory, written to a file in the order the program made them.
//
// One row a call: seven 64-bit words (kind and word count, sequence number, step and call, stream, a, b, c), then the
// words that belong to it.  reader.py names the kinds in the same order.  Built and used by check.py; nothing of the
// forecast loads it.
#include <cuda.h>
#include <cupti.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

enum Kind : uint32_t {
    LAUNCH = 1, H2D, H2DSYNC, COPY, SET, RECORD, WAIT, EVSYNC, STSYNC, CTXSYNC, EVQUERY, STQUERY, D2H, D2HSYNC, COPY3D,
    BEGINCAP, ENDCAP, GRAPH, INST, BATCH, STREAM, SETSYNC, COPYSYNC, CUALLOC, CUFREE, EVNEW, EXDESTROY, BATCHOP, GLOBAL,
    UNLOAD
};

static std::recursive_mutex lock_;
static FILE *rows_, *names_;
static uint64_t sequence_, place_;
static bool recording_;
static thread_local int inside_;
static CUpti_SubscriberHandle subscriber_;
static std::map<std::string, uint64_t> calls_;

struct Kernel {
    std::vector<uint32_t> sizes;  // bytes of each argument
    bool rectangle = false;       // tile_copy_words: its rectangle travels as seven 32-bit numbers behind the pairs
};
static std::unordered_map<uint64_t, Kernel> kernels_;

static void put(Kind kind, uint64_t stream, uint64_t a, uint64_t b, uint64_t c, const uint64_t *words = nullptr,
                uint32_t count = 0) {
    const uint64_t head[7] = {(uint64_t(kind) << 32) | count, ++sequence_, place_, stream, a, b, c};
    fwrite(head, 8, 7, rows_);
    if (count) fwrite(words, 8, count, rows_);
}

static const Kernel &kernel_of(CUfunction function) {
    const auto key = (uint64_t)function;
    const auto known = kernels_.find(key);
    if (known != kernels_.end()) return known->second;
    Kernel kernel;
    const char *name = "?";
    CUmodule module = nullptr;  // a launch reads its module's constant memory though no argument names it
    cuFuncGetName(&name, function);
    const bool cupys = !strncmp(name, "cupy_", 5);
    for (size_t i = 0; i < 4096; ++i) {
        size_t offset, size;
        if (cuFuncGetParamInfo(function, i, &offset, &size) != CUDA_SUCCESS) break;
        // CuPy's CIndexer<N> (carray.cuh) is a size, N extents and N indices, 8 (1 + 2 N) bytes; its arrays have
        // 8 (2 + 2 N). The kernel sets the indices itself and CuPy sends them as its memory held them: an address
        // left there named a block the kernel never sees.
        if (cupys && size >= 24 && size % 16 == 8) size = 8 + (size - 8) / 2;
        kernel.sizes.push_back((uint32_t)size);
    }
    cuFuncGetModule(&module, function);
    fprintf(names_, "%llu %s %llu\n", (unsigned long long)key, name, (unsigned long long)module);
    kernel.rectangle = !strcmp(name, "tile_copy_words") && kernel.sizes.size() == 8;
    return kernels_[key] = kernel;
}

static void launch(CUfunction function, CUstream stream, void **arguments) {
    static thread_local std::vector<uint64_t> words;
    words.clear();
    const Kernel &kernel = kernel_of(function);
    uint64_t tail = 0;
    if (arguments) {
        size_t i = 0;
        for (const uint32_t size : kernel.sizes) {
            const char *value = (const char *)arguments[i++];
            for (uint32_t offset = 0; offset + 8 <= size; offset += 8) {
                uint64_t word;
                memcpy(&word, value + offset, 8);
                if (word >> 24) words.push_back(word);
            }
        }
        if (kernel.rectangle)
            for (; tail < 7; ++tail) words.push_back(*(const uint32_t *)arguments[tail + 1]);
    }
    put(LAUNCH, (uint64_t)stream, (uint64_t)function, arguments != nullptr, tail, words.data(), words.size());
}

static void upload(Kind kind, uint64_t stream, uint64_t target, const void *source, size_t bytes) {
    static thread_local uint64_t words[4096];  // small uploads travel with their words: they may be tables of addresses
    uint32_t count = 0;
    if (source && bytes <= sizeof(words) && bytes % 8 == 0) {
        memcpy(words, source, bytes);
        count = bytes / 8;
    }
    put(kind, stream, target, bytes, (uint64_t)source, words, count);
}

static uint64_t span(uint64_t width, uint64_t height, uint64_t depth, uint64_t pitch, uint64_t rows) {
    return width + pitch * ((height ? height - 1 : 0) + rows * (depth ? depth - 1 : 0));
}

static void copy3d(uint64_t stream, const CUDA_MEMCPY3D &p) {
    uint64_t target = 0, source = 0;
    if (p.dstMemoryType != CU_MEMORYTYPE_HOST)
        target = (uint64_t)p.dstDevice + p.dstXInBytes + p.dstPitch * (p.dstY + p.dstHeight * p.dstZ);
    if (p.srcMemoryType != CU_MEMORYTYPE_HOST)
        source = (uint64_t)p.srcDevice + p.srcXInBytes + p.srcPitch * (p.srcY + p.srcHeight * p.srcZ);
    const uint64_t height = p.Height ? p.Height : 1, depth = p.Depth ? p.Depth : 1;
    const uint64_t words[7] = {p.WidthInBytes, height, depth, p.dstPitch, p.dstHeight, p.srcPitch, p.srcHeight};
    put(COPY3D, stream, target, span(p.WidthInBytes, height, depth, p.dstPitch, p.dstHeight), source, words, 7);
}

static void batch(uint64_t stream, size_t count, const CUDA_MEMCPY3D_BATCH_OP *list) {
    put(BATCH, stream, count, 0, 0);
    for (size_t i = 0; i < count; ++i) {
        const auto &to = list[i].dst.op.ptr, &from = list[i].src.op.ptr;
        const auto &size = list[i].extent;
        const uint64_t height = size.height ? size.height : 1, depth = size.depth ? size.depth : 1;
        const uint64_t words[7] = {size.width, height, depth, to.rowLength, to.layerHeight, from.rowLength,
                                   from.layerHeight};
        put(BATCHOP, stream, (uint64_t)to.ptr, span(size.width, height, depth, to.rowLength, to.layerHeight),
            (uint64_t)from.ptr, words, 7);
    }
}

static void constant(CUmodule module, const char *name) {
    CUdeviceptr address = 0;
    size_t bytes = 0;
    if (cuModuleGetGlobal_v2(&address, &bytes, module, name) != CUDA_SUCCESS || !address) return;
    put(GLOBAL, 0, (uint64_t)address, bytes, (uint64_t)module);
    fprintf(names_, "@ %llu %s\n", (unsigned long long)address, name);
}

static void on_call(void *, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void *raw) {
    if (domain != CUPTI_CB_DOMAIN_DRIVER_API || inside_) return;
    const auto *data = (const CUpti_CallbackData *)raw;
    std::lock_guard<std::recursive_mutex> guard(lock_);
    if (!recording_) return;
    ++inside_;
    const bool before = data->callbackSite == CUPTI_API_ENTER;
    const bool done = !before && *(CUresult *)data->functionReturnValue == CUDA_SUCCESS;
    if (before) ++calls_[data->functionName];
    const void *q = data->functionParams;
#define ON(name) case CUPTI_DRIVER_TRACE_CBID_##name:
#define PARAMS(name) const auto *p = (const name##_params *)q
// BEFORE: written when the program calls, so the order of the file is the order of the calls.  AFTER: calls whose
// result matters, or that hold the host until the card is through.
#define BEFORE(name, ...) { if (before) { PARAMS(name); __VA_ARGS__; } } break
#define AFTER(name, ...) { if (done) { PARAMS(name); __VA_ARGS__; } } break
    switch (id) {
        ON(cuLaunchKernel) ON(cuLaunchKernel_ptsz) BEFORE(cuLaunchKernel, launch(p->f, p->hStream, p->kernelParams));
        ON(cuLaunchKernelEx) ON(cuLaunchKernelEx_ptsz)
            BEFORE(cuLaunchKernelEx, launch(p->f, p->config->hStream, p->kernelParams));
        ON(cuMemcpyHtoDAsync_v2) ON(cuMemcpyHtoDAsync_v2_ptsz)
            BEFORE(cuMemcpyHtoDAsync_v2, upload(H2D, (uint64_t)p->hStream, p->dstDevice, p->srcHost, p->ByteCount));
        ON(cuMemcpyHtoD_v2) ON(cuMemcpyHtoD_v2_ptds)
            BEFORE(cuMemcpyHtoD_v2, upload(H2DSYNC, 0, p->dstDevice, p->srcHost, p->ByteCount));
        ON(cuMemcpyDtoDAsync_v2) ON(cuMemcpyDtoDAsync_v2_ptsz)
            BEFORE(cuMemcpyDtoDAsync_v2, put(COPY, (uint64_t)p->hStream, p->dstDevice, p->ByteCount, p->srcDevice));
        ON(cuMemcpyDtoD_v2) ON(cuMemcpyDtoD_v2_ptds)
            BEFORE(cuMemcpyDtoD_v2, put(COPYSYNC, 0, p->dstDevice, p->ByteCount, p->srcDevice));
        ON(cuMemcpyAsync) ON(cuMemcpyAsync_ptsz)
            BEFORE(cuMemcpyAsync, put(COPY, (uint64_t)p->hStream, p->dst, p->ByteCount, p->src));
        ON(cuMemcpyDtoHAsync_v2) ON(cuMemcpyDtoHAsync_v2_ptsz)
            BEFORE(cuMemcpyDtoHAsync_v2,
                   put(D2H, (uint64_t)p->hStream, p->srcDevice, p->ByteCount, (uint64_t)p->dstHost));
        ON(cuMemcpyDtoH_v2) ON(cuMemcpyDtoH_v2_ptds)
            BEFORE(cuMemcpyDtoH_v2, put(D2HSYNC, 0, p->srcDevice, p->ByteCount, (uint64_t)p->dstHost));
        ON(cuMemsetD8Async) ON(cuMemsetD8Async_ptsz)
            BEFORE(cuMemsetD8Async, put(SET, (uint64_t)p->hStream, p->dstDevice, p->N, 0));
        ON(cuMemsetD8_v2) ON(cuMemsetD8_v2_ptds) BEFORE(cuMemsetD8_v2, put(SETSYNC, 0, p->dstDevice, p->N, 0));
        ON(cuMemcpy3DAsync_v2) ON(cuMemcpy3DAsync_v2_ptsz)
            BEFORE(cuMemcpy3DAsync_v2, copy3d((uint64_t)p->hStream, *p->pCopy));
        ON(cuMemcpy3DBatchAsync_v2) ON(cuMemcpy3DBatchAsync_v2_ptsz)
            BEFORE(cuMemcpy3DBatchAsync_v2, batch((uint64_t)p->hStream, p->numOps, p->opList));
        ON(cuEventRecord) ON(cuEventRecord_ptsz)
            BEFORE(cuEventRecord, put(RECORD, (uint64_t)p->hStream, (uint64_t)p->hEvent, 0, 0));
        ON(cuEventRecordWithFlags) ON(cuEventRecordWithFlags_ptsz)
            BEFORE(cuEventRecordWithFlags, put(RECORD, (uint64_t)p->hStream, (uint64_t)p->hEvent, 0, 0));
        ON(cuStreamWaitEvent) ON(cuStreamWaitEvent_ptsz)
            BEFORE(cuStreamWaitEvent, put(WAIT, (uint64_t)p->hStream, (uint64_t)p->hEvent, 0, 0));
        ON(cuEventSynchronize) AFTER(cuEventSynchronize, put(EVSYNC, 0, (uint64_t)p->hEvent, 0, 0));
        ON(cuEventQuery) AFTER(cuEventQuery, put(EVQUERY, 0, (uint64_t)p->hEvent, 0, 0));
        ON(cuStreamSynchronize) ON(cuStreamSynchronize_ptsz)
            AFTER(cuStreamSynchronize, put(STSYNC, (uint64_t)p->hStream, 0, 0, 0));
        ON(cuStreamQuery) ON(cuStreamQuery_ptsz) AFTER(cuStreamQuery, put(STQUERY, (uint64_t)p->hStream, 0, 0, 0));
        ON(cuCtxSynchronize) ON(cuCtxSynchronize_v2) if (done) put(CTXSYNC, 0, 0, 0, 0);
        break;
        ON(cuStreamCreate) AFTER(cuStreamCreate, put(STREAM, (uint64_t)*p->phStream, p->Flags, 0, 0));
        ON(cuStreamCreateWithPriority)
            AFTER(cuStreamCreateWithPriority, put(STREAM, (uint64_t)*p->phStream, p->flags, 0, 0));
        ON(cuStreamBeginCapture_v2) ON(cuStreamBeginCapture_v2_ptsz)
            AFTER(cuStreamBeginCapture_v2, put(BEGINCAP, (uint64_t)p->hStream, 0, 0, 0));
        ON(cuStreamBeginCaptureToGraph) ON(cuStreamBeginCaptureToGraph_ptsz)
            AFTER(cuStreamBeginCaptureToGraph, put(BEGINCAP, (uint64_t)p->hStream, (uint64_t)p->hGraph, 0, 0));
        ON(cuStreamEndCapture) ON(cuStreamEndCapture_ptsz)
            AFTER(cuStreamEndCapture, put(ENDCAP, (uint64_t)p->hStream, (uint64_t)*p->phGraph, 0, 0));
        ON(cuGraphInstantiateWithFlags)
            AFTER(cuGraphInstantiateWithFlags, put(INST, 0, (uint64_t)*p->phGraphExec, (uint64_t)p->hGraph, 0));
        ON(cuGraphInstantiate_v2)
            AFTER(cuGraphInstantiate_v2, put(INST, 0, (uint64_t)*p->phGraphExec, (uint64_t)p->hGraph, 0));
        ON(cuGraphInstantiateWithParams) ON(cuGraphInstantiateWithParams_ptsz)
            AFTER(cuGraphInstantiateWithParams, put(INST, 0, (uint64_t)*p->phGraphExec, (uint64_t)p->hGraph, 0));
        ON(cuGraphLaunch) ON(cuGraphLaunch_ptsz)
            BEFORE(cuGraphLaunch, put(GRAPH, (uint64_t)p->hStream, (uint64_t)p->hGraph, 0, 0));
        ON(cuGraphExecDestroy) BEFORE(cuGraphExecDestroy, put(EXDESTROY, 0, (uint64_t)p->hGraphExec, 0, 0));
        ON(cuMemAlloc_v2) AFTER(cuMemAlloc_v2, put(CUALLOC, 0, (uint64_t)*p->dptr, p->bytesize, 0));
        ON(cuMemFree_v2) BEFORE(cuMemFree_v2, put(CUFREE, 0, (uint64_t)p->dptr, 0, 0));
        ON(cuEventCreate) AFTER(cuEventCreate, put(EVNEW, 0, (uint64_t)*p->phEvent, p->Flags, 0));
        ON(cuModuleGetGlobal_v2) AFTER(cuModuleGetGlobal_v2, constant(p->hmod, p->name));
        ON(cuModuleUnload) BEFORE(cuModuleUnload, put(UNLOAD, 0, (uint64_t)p->hmod, 0, 0); kernels_.clear());
        default: break;
    }
    --inside_;
}

extern "C" int record_start(const char *path) {
    const std::string name(path);
    rows_ = fopen(name.c_str(), "wb");
    names_ = fopen((name + ".names").c_str(), "w");
    if (!rows_ || !names_) return -1;
    setvbuf(rows_, nullptr, _IOFBF, 1 << 24);
    int answer = cuptiSubscribe(&subscriber_, (CUpti_CallbackFunc)on_call, nullptr);
    if (!answer) answer = cuptiEnableDomain(1, subscriber_, CUPTI_CB_DOMAIN_DRIVER_API);
    recording_ = !answer;
    return answer;
}

extern "C" void record_place(uint64_t place) {
    std::lock_guard<std::recursive_mutex> guard(lock_);
    place_ = place;
}

extern "C" uint64_t record_sequence() {
    std::lock_guard<std::recursive_mutex> guard(lock_);
    return sequence_;
}

extern "C" void record_stop() {
    std::lock_guard<std::recursive_mutex> guard(lock_);
    if (!recording_) return;
    recording_ = false;
    cuptiUnsubscribe(subscriber_);
    for (const auto &call : calls_) fprintf(names_, "# %s %llu\n", call.first.c_str(), (unsigned long long)call.second);
    fclose(rows_);
    fclose(names_);
}
