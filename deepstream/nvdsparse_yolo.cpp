// The nvinfer side of the YOLO + background engine (model.py): libnvdsparse_yolo.so
//   NvDsInferParseYolo               detections [300,6] float32  x1 y1 x2 y2 score class, in network pixels, already free of duplicates (YOLO26 is NMS-free)
//                                    score threshold: pre-cluster-threshold, or the number in $CELIA_CONF_FILE when set (re-read while running)
//   NvDsInferInitializeInputLayers   nvinfer wants every extra input filled once: `state` starts at zeros, the patched nvinfer then keeps it per camera
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "nvdsinfer_custom_impl.h"

// The score threshold can be moved while the pipeline runs without reloading nvinfer (a reload would empty the backgrounds):
// when $CELIA_CONF_FILE names a file holding one number, that number replaces pre-cluster-threshold. Read at most twice a second.
static float liveThreshold(float fallback)
{
    static float value = -1;
    static std::chrono::steady_clock::time_point last;
    static const char *path = getenv("CELIA_CONF_FILE");
    auto now = std::chrono::steady_clock::now();
    if (path && now - last > std::chrono::milliseconds(500)) {
        last = now;
        float v;
        if (FILE *f = fopen(path, "r")) {
            if (fscanf(f, "%f", &v) == 1)
                value = v;
            fclose(f);
        }
    }
    return value >= 0 ? value : fallback;
}

extern "C" bool NvDsInferParseYolo(std::vector<NvDsInferLayerInfo> const &layers, NvDsInferNetworkInfo const &net,
                                   NvDsInferParseDetectionParams const &params, std::vector<NvDsInferObjectDetectionInfo> &objects)
{
    for (auto const &l : layers) {
        if (strcmp(l.layerName, "detections"))
            continue;
        const float *d = (const float *)l.buffer;
        bool live = getenv("CELIA_CONF_FILE");
        for (unsigned i = 0; i < l.inferDims.d[0]; i++, d += 6) {
            int cls = (int)d[5];
            if (cls < 0 || cls >= (int)params.numClassesConfigured || d[4] < (live ? liveThreshold(params.perClassPreclusterThreshold[cls]) : params.perClassPreclusterThreshold[cls]))
                continue;
            float x1 = std::clamp(d[0], 0.f, (float)net.width), y1 = std::clamp(d[1], 0.f, (float)net.height);
            float x2 = std::clamp(d[2], 0.f, (float)net.width), y2 = std::clamp(d[3], 0.f, (float)net.height);
            if (x2 - x1 < 1 || y2 - y1 < 1)
                continue;
            NvDsInferObjectDetectionInfo o{};
            o.classId = cls;
            o.detectionConfidence = d[4];
            o.left = x1, o.top = y1, o.width = x2 - x1, o.height = y2 - y1;
            objects.push_back(o);
        }
        return true;
    }
    return false;
}

extern "C" bool NvDsInferInitializeInputLayers(std::vector<NvDsInferLayerInfo> const &layers, NvDsInferNetworkInfo const &, unsigned int maxBatchSize)
{
    for (auto const &l : layers)
        memset(l.buffer, 0, (size_t)l.inferDims.numElements * maxBatchSize * (l.dataType == HALF ? 2 : l.dataType == INT8 ? 1 : 4));
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYolo);
