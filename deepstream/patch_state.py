#!/usr/bin/env python3
"""Give nvinfer a memory per camera: an engine with an input `state` and an output `state_out` (same shape, batch first) gets, in each row, the
`state_out` that the camera of that row produced the last time it was inferred (zeros the first time). The copies stay on the GPU, on nvinfer's own stream.
Stock nvinfer fills a second input once, when the context loads, and does not tell the library which camera a row holds; so two sources are patched:
  gst-nvinfer: hands the pad index of every row to the library before it queues a batch
  nvdsinfer:   keeps one buffer per pad index, copies it into `state` before the engine runs and `state_out` back after; `state_out` is not copied to the host
Engines without those two tensors run as before.

    python3 patch_state.py <copy of sources/libs/nvdsinfer> <copy of sources/gst-plugins/gst-nvinfer>     (after patch_nvdsinfer.py)
"""
import os, sys


def patch(path, edits):
    src = open(path).read()
    assert "NvDsInferSetBatchSources" not in src and "m_StateStore" not in src, f"{path} is already patched"
    for old, new, count in edits:
        assert src.count(old) == count, f"{path}: expected {count} of {old!r}, found {src.count(old)} (another DeepStream version?)"
        src = src.replace(old, new, 1)
    open(path, "w").write(src)
    print(f"patched {os.path.basename(path)}: {len(edits)} places")


ENQUEUE = """    RETURN_NVINFER_ERROR(m_BackendContext->enqueueBuffer(backendBuffer,
                             *m_InferStream, m_InputConsumedEvent.get()),
        "Infer context enqueue buffer failed");
"""

patch(os.path.join(sys.argv[1], "nvdsinfer_context_impl.h"), [
    ("#include <queue>\n", "#include <queue>\n#include <unordered_map>\n", 1),
    ("    std::vector<void *> m_BindingBuffers;\n", """    std::vector<void *> m_BindingBuffers;

    /* state per source: the binding indexes of `state` and `state_out` (-1 not looked up yet, -2 the engine has none), bytes per row, one buffer per pad index */
    int m_StateIn = -1, m_StateOut = -1;
    size_t m_StateRow = 0;
    std::unordered_map<unsigned, void *> m_StateStore;
    std::vector<unsigned> m_StateSources;
    NvDsInferStatus loadState(uint32_t batchSize);
    NvDsInferStatus saveState(std::vector<void*>& bindings, uint32_t batchSize);
""", 1),
])

patch(os.path.join(sys.argv[1], "nvdsinfer_context_impl.cpp"), [
    ('#include "nvdsinfer_context_impl.h"\n', '#include <cstring>\n#include "nvdsinfer_context_impl.h"\n', 1),
    ("        if (!info.isInput && needOutputCopyB4Processing())\n", '        if (!info.isInput && needOutputCopyB4Processing() && strcmp(info.layerName, "state_out"))\n', 1),
    ("NvDsInferStatus\nNvDsInferContextImpl::queueInputBatch(NvDsInferContextBatchInput &batchInput)\n", """static thread_local std::vector<unsigned> gBatchSources;

/* Called by gst-nvinfer on the thread that then calls queueInputBatch: the pad index of every row of that batch. */
extern "C" __attribute__((visibility("default"))) void NvDsInferSetBatchSources(const unsigned *ids, unsigned n)
{
    gBatchSources.assign(ids, ids + n);
}

NvDsInferStatus
NvDsInferContextImpl::loadState(uint32_t batchSize)
{
    if (m_StateIn == -1)
    {
        m_StateIn = -2;
        int in = -2, out = -2;
        for (const auto& layer : m_AllLayerInfo)
        {
            if (layer.isInput && !strcmp(layer.layerName, "state"))
                in = layer.bindingIndex;
            if (!layer.isInput && !strcmp(layer.layerName, "state_out"))
                out = layer.bindingIndex;
        }
        if (in >= 0 && out >= 0)
        {
            m_StateIn = in;
            m_StateOut = out;
            m_StateRow = m_AllLayerInfo[in].inferDims.numElements * getElementSize(m_AllLayerInfo[in].dataType);
        }
    }
    if (m_StateIn < 0)
        return NVDSINFER_SUCCESS;
    m_StateSources.assign(batchSize, 0);
    for (uint32_t i = 0; i < batchSize; i++)
    {
        m_StateSources[i] = i < gBatchSources.size() ? gBatchSources[i] : i;
        void*& row = m_StateStore[m_StateSources[i]];
        if (!row)
        {
            RETURN_CUDA_ERR(cudaMalloc(&row, m_StateRow), "Failed to allocate the state of a source");
            RETURN_CUDA_ERR(cudaMemsetAsync(row, 0, m_StateRow, *m_InferStream), "Failed to clear the state of a source");
        }
        RETURN_CUDA_ERR(cudaMemcpyAsync((uint8_t *)m_BindingBuffers[m_StateIn] + i * m_StateRow, row, m_StateRow,
                            cudaMemcpyDeviceToDevice, *m_InferStream), "Failed to copy the state of a source in");
    }
    return NVDSINFER_SUCCESS;
}

NvDsInferStatus
NvDsInferContextImpl::saveState(std::vector<void*>& bindings, uint32_t batchSize)
{
    if (m_StateIn < 0)
        return NVDSINFER_SUCCESS;
    for (uint32_t i = 0; i < batchSize; i++)
    {
        RETURN_CUDA_ERR(cudaMemcpyAsync(m_StateStore[m_StateSources[i]], (uint8_t *)bindings[m_StateOut] + i * m_StateRow, m_StateRow,
                            cudaMemcpyDeviceToDevice, *m_InferStream), "Failed to copy the state of a source out");
    }
    return NVDSINFER_SUCCESS;
}

NvDsInferStatus
NvDsInferContextImpl::queueInputBatch(NvDsInferContextBatchInput &batchInput)
""", 1),
    # the first of the two: queueInputBatch (the other is queueInputBatchPreprocessed, tensors from nvdspreprocess)
    (ENQUEUE, """    RETURN_NVINFER_ERROR(loadState(batchSize), "Failed to load the state of the sources");
""" + ENQUEUE + """    RETURN_NVINFER_ERROR(saveState(bindings, batchSize), "Failed to save the state of the sources");
""", 2),
    ("    m_BackendContext.reset();\n\n    m_InferStream.reset();\n", """    m_BackendContext.reset();

    for (auto& row : m_StateStore)
        cudaFree(row.second);
    m_StateStore.clear();

    m_InferStream.reset();
""", 1),
])

patch(os.path.join(sys.argv[2], "gstnvinfer.cpp"), [
    ('#include "gstnvinfer.h"\n', '#include "gstnvinfer.h"\n\nextern "C" void NvDsInferSetBatchSources (const unsigned *ids, unsigned n);\n', 1),
    ("    status = nvdsinfer_ctx->queueInputBatch (input_batch);\n", """    {
      std::vector < unsigned > sources;
      for (auto & frame : batch->frames)
        sources.push_back (frame.frame_meta ? frame.frame_meta->pad_index : 0);
      NvDsInferSetBatchSources (sources.data (), sources.size ());
    }
    status = nvdsinfer_ctx->queueInputBatch (input_batch);
""", 1),
])
