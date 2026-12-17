#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdbool.h>
#include <assert.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#include "QNN/QnnInterface.h"
#include "QNN/System/QnnSystemInterface.h"
#include "QNN/HTP/QnnHtpDevice.h"
#include "QNN/HTP/QnnHtpPerfInfrastructure.h"
#include "QNN/HTP/QnnHtpMem.h"

extern void *dlopen(const char *, int);
extern void *dlsym(void *, const char *);
extern char *dlerror(void);
extern void __libc_init(void *raw_args, void (*onexit)(void),
                        int (*slingshot)(int, char **, char **), void *structors);

#define RTLD_NOW 2
#define MAX_MODELS 24
#define MAX_TENSORS 16

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static inline uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float f16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

typedef void *(*rpcmem_alloc_fn)(int heapid, uint32_t flags, int size);
typedef void (*rpcmem_free_fn)(void *po);
typedef int (*rpcmem_to_fd_fn)(void *po);
static rpcmem_alloc_fn g_rpcmem_alloc = NULL;
static rpcmem_free_fn g_rpcmem_free = NULL;
static rpcmem_to_fd_fn g_rpcmem_to_fd = NULL;
static int g_rpcmem_ready = 0;

static void init_rpcmem(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "RPCMEM: dlopen(libcdsprpc.so) failed: %s\n", dlerror());
        return;
    }
    g_rpcmem_alloc = (rpcmem_alloc_fn)dlsym(lib, "rpcmem_alloc");
    g_rpcmem_free = (rpcmem_free_fn)dlsym(lib, "rpcmem_free");
    g_rpcmem_to_fd = (rpcmem_to_fd_fn)dlsym(lib, "rpcmem_to_fd");
    if (g_rpcmem_alloc && g_rpcmem_free && g_rpcmem_to_fd) {
        g_rpcmem_ready = 1;
        fprintf(stderr, "RPCMEM: libcdsprpc.so loaded\n");
    }
}

typedef struct {
    Qnn_Tensor_t tensor;
    size_t num_elems;
    size_t byte_size;
    Qnn_DataType_t dtype;
    float scale;
    int32_t offset;
    void *buf;
    size_t shm_off;
    uint32_t rank;
    uint32_t dims[8];
    Qnn_MemHandle_t mem_handle;
    int is_rpcmem;
    void *ion_buf;
    char name[128];
} TensorBuf;

typedef struct {
    Qnn_ContextHandle_t ctx;
    int owns_ctx;
    Qnn_GraphHandle_t graph;
    char graph_name[128];
    uint32_t num_in;
    uint32_t num_out;
    TensorBuf ins[MAX_TENSORS];
    TensorBuf outs[MAX_TENSORS];
    Qnn_Tensor_t q_ins[MAX_TENSORS];
    Qnn_Tensor_t q_outs[MAX_TENSORS];
    void *rpcmem_slab;
    size_t rpcmem_slab_sz;
} LoadedModel;

static size_t dtype_size(Qnn_DataType_t dt) {
    switch (dt) {
        case QNN_DATATYPE_FLOAT_32:
        case QNN_DATATYPE_INT_32:
        case QNN_DATATYPE_UINT_32:
            return 4;
        case QNN_DATATYPE_FLOAT_16:
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:
        case QNN_DATATYPE_INT_16:
        case QNN_DATATYPE_UINT_16:
            return 2;
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_INT_8:
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_BOOL_8:
            return 1;
        default:
            return 4;
    }
}

static void init_tensor_buf(TensorBuf *tb, const Qnn_Tensor_t *src, Qnn_Tensor_t *dst) {
    memset(tb, 0, sizeof(*tb));
    memcpy(dst, src, sizeof(Qnn_Tensor_t));
    uint32_t rank = 0;
    uint32_t *dims = NULL;
    const char *name = "";
    Qnn_DataType_t dt = QNN_DATATYPE_FLOAT_32;
    Qnn_QuantizeParams_t qp = QNN_QUANTIZE_PARAMS_INIT;

    if (src->version == QNN_TENSOR_VERSION_1) {
        rank = src->v1.rank;
        dims = src->v1.dimensions;
        name = src->v1.name ? src->v1.name : "";
        dt = src->v1.dataType;
        qp = src->v1.quantizeParams;
    } else if (src->version == QNN_TENSOR_VERSION_2) {
        rank = src->v2.rank;
        dims = src->v2.dimensions;
        name = src->v2.name ? src->v2.name : "";
        dt = src->v2.dataType;
        qp = src->v2.quantizeParams;
    }
    size_t elems = 1;
    for (uint32_t i = 0; i < rank && i < 8; i++) { tb->dims[i] = dims[i]; elems *= dims[i]; }
    size_t bsz = elems * dtype_size(dt);
    void *buf = calloc(1, bsz > 0 ? bsz : 16);

    tb->rank = rank;
    tb->num_elems = elems;
    tb->byte_size = bsz;
    tb->dtype = dt;
    tb->buf = buf;
    tb->scale = 1.0f;
    tb->offset = 0;
    if (qp.encodingDefinition == QNN_DEFINITION_DEFINED &&
        qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        tb->scale = qp.scaleOffsetEncoding.scale;
        tb->offset = qp.scaleOffsetEncoding.offset;
    }
    snprintf(tb->name, sizeof(tb->name), "%s", name);

    if (dst->version == QNN_TENSOR_VERSION_1) {
        dst->v1.name = tb->name;
        dst->v1.dimensions = tb->dims;
        dst->v1.memType = QNN_TENSORMEMTYPE_RAW;
        dst->v1.clientBuf.data = buf;
        dst->v1.clientBuf.dataSize = (uint32_t)bsz;
    } else if (dst->version == QNN_TENSOR_VERSION_2) {
        dst->v2.name = tb->name;
        dst->v2.dimensions = tb->dims;
        dst->v2.isDynamicDimensions = NULL;
        dst->v2.memType = QNN_TENSORMEMTYPE_RAW;
        dst->v2.clientBuf.data = buf;
        dst->v2.clientBuf.dataSize = (uint32_t)bsz;
    }
}

static void set_qnn_tensor_memhandle(Qnn_Tensor_t *qt, Qnn_MemHandle_t mh) {
    if (qt->version == QNN_TENSOR_VERSION_1) {
        qt->v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        qt->v1.memHandle = mh;
    } else if (qt->version == QNN_TENSOR_VERSION_2) {
        qt->v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        qt->v2.memHandle = mh;
    }
}

static void register_model_rpcmem(const QNN_INTERFACE_VER_TYPE *qnn, LoadedModel *lm, int m_idx) {
    if (!g_rpcmem_ready || !qnn->memRegister) return;
    const char *disable = getenv("QNN_DISABLE_RPCMEM");
    if (disable && disable[0] == 49) return;

    size_t slab_sz = 0;
    size_t in_offs[MAX_TENSORS], out_offs[MAX_TENSORS];
    for (uint32_t i = 0; i < lm->num_in; i++) {
        slab_sz = (slab_sz + 63u) & ~(size_t)63u;
        in_offs[i] = slab_sz;
        slab_sz += lm->ins[i].byte_size ? lm->ins[i].byte_size : 64u;
    }
    for (uint32_t i = 0; i < lm->num_out; i++) {
        slab_sz = (slab_sz + 63u) & ~(size_t)63u;
        out_offs[i] = slab_sz;
        slab_sz += lm->outs[i].byte_size ? lm->outs[i].byte_size : 64u;
    }
    slab_sz = (slab_sz + 4095u) & ~(size_t)4095u;
    if (slab_sz == 0) return;

    void *slab = g_rpcmem_alloc(25, 1, (int)slab_sz);
    int slab_fd = slab ? g_rpcmem_to_fd(slab) : -1;
    if (slab && slab_fd >= 0) {
        memset(slab, 0, slab_sz);
        int ok = 1;
        uint32_t reg_in = 0, reg_out = 0;
        Qnn_ErrorHandle_t last_rc = QNN_SUCCESS;

        for (uint32_t i = 0; i < lm->num_in && ok; i++) {
            TensorBuf *tb = &lm->ins[i];
            QnnMemHtp_Descriptor_t htp_desc;
            memset(&htp_desc, 0, sizeof(htp_desc));
            htp_desc.type = QNN_HTP_MEM_SHARED_BUFFER;
            htp_desc.size = (uint64_t)slab_sz;
            htp_desc.sharedBufferConfig.fd = slab_fd;
            htp_desc.sharedBufferConfig.offset = (uint64_t)in_offs[i];

            Qnn_MemDescriptor_t mdesc = QNN_MEM_DESCRIPTOR_INIT;
            mdesc.memShape.numDim = tb->rank;
            mdesc.memShape.dimSize = tb->dims;
            mdesc.memShape.shapeConfig = NULL;
            mdesc.dataType = tb->dtype;
            mdesc.memType = QNN_MEM_TYPE_CUSTOM;
            mdesc.customInfo = &htp_desc;

            Qnn_MemHandle_t mh = NULL;
            last_rc = qnn->memRegister(lm->ctx, &mdesc, 1, &mh);
            if (last_rc != QNN_SUCCESS || !mh) ok = 0;
            else { tb->mem_handle = mh; reg_in++; }
        }
        for (uint32_t i = 0; i < lm->num_out && ok; i++) {
            TensorBuf *tb = &lm->outs[i];
            QnnMemHtp_Descriptor_t htp_desc;
            memset(&htp_desc, 0, sizeof(htp_desc));
            htp_desc.type = QNN_HTP_MEM_SHARED_BUFFER;
            htp_desc.size = (uint64_t)slab_sz;
            htp_desc.sharedBufferConfig.fd = slab_fd;
            htp_desc.sharedBufferConfig.offset = (uint64_t)out_offs[i];

            Qnn_MemDescriptor_t mdesc = QNN_MEM_DESCRIPTOR_INIT;
            mdesc.memShape.numDim = tb->rank;
            mdesc.memShape.dimSize = tb->dims;
            mdesc.memShape.shapeConfig = NULL;
            mdesc.dataType = tb->dtype;
            mdesc.memType = QNN_MEM_TYPE_CUSTOM;
            mdesc.customInfo = &htp_desc;

            Qnn_MemHandle_t mh = NULL;
            last_rc = qnn->memRegister(lm->ctx, &mdesc, 1, &mh);
            if (last_rc != QNN_SUCCESS || !mh) ok = 0;
            else { tb->mem_handle = mh; reg_out++; }
        }
        if (ok) {
            lm->rpcmem_slab = slab;
            lm->rpcmem_slab_sz = slab_sz;
            for (uint32_t i = 0; i < lm->num_in; i++) {
                if (lm->ins[i].buf) free(lm->ins[i].buf);
                lm->ins[i].buf = (uint8_t *)slab + in_offs[i];
                lm->ins[i].is_rpcmem = 1;
                set_qnn_tensor_memhandle(&lm->q_ins[i], lm->ins[i].mem_handle);
            }
            for (uint32_t i = 0; i < lm->num_out; i++) {
                if (lm->outs[i].buf) free(lm->outs[i].buf);
                lm->outs[i].buf = (uint8_t *)slab + out_offs[i];
                lm->outs[i].is_rpcmem = 1;
                set_qnn_tensor_memhandle(&lm->q_outs[i], lm->outs[i].mem_handle);
            }
            fprintf(stderr, "RPCMEM[%d] SHARED_BUFFER (%u in + %u out, %.2f MB)\n",
                    m_idx, lm->num_in, lm->num_out, slab_sz / (1024.0 * 1024.0));
            return;
        }
        for (uint32_t i = 0; i < reg_in; i++) {
            if (lm->ins[i].mem_handle && qnn->memDeRegister) qnn->memDeRegister(&lm->ins[i].mem_handle, 1);
            lm->ins[i].mem_handle = NULL;
        }
        for (uint32_t i = 0; i < reg_out; i++) {
            if (lm->outs[i].mem_handle && qnn->memDeRegister) qnn->memDeRegister(&lm->outs[i].mem_handle, 1);
            lm->outs[i].mem_handle = NULL;
        }
        g_rpcmem_free(slab);
    } else if (slab) {
        g_rpcmem_free(slab);
    }
}

static void load_f32_from_ptr(const float *src, TensorBuf *tb) {
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        memcpy(tb->buf, src, tb->byte_size);
        return;
    }
    float inv_s = (tb->scale != 0.0f) ? (1.0f / tb->scale) : 1.0f;
    if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        __fp16 *dst = (__fp16 *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = (__fp16)src[i];
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        uint16_t *dst = (uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < 0.0f) v = 0.0f;
            if (v > 65535.0f) v = 65535.0f;
            dst[i] = (uint16_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        uint8_t *dst = (uint8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            dst[i] = (uint8_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        int16_t *dst = (int16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < -32768.0f) v = -32768.0f;
            if (v > 32767.0f) v = 32767.0f;
            dst[i] = (int16_t)v;
        }
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        int8_t *dst = (int8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) {
            float v = roundf(src[i] * inv_s) - (float)tb->offset;
            if (v < -128.0f) v = -128.0f;
            if (v > 127.0f) v = 127.0f;
            dst[i] = (int8_t)v;
        }
    }
}

static void save_tensor_to_ptr(float *dst, const TensorBuf *tb) {
    if (tb->dtype == QNN_DATATYPE_FLOAT_32) {
        memcpy(dst, tb->buf, tb->byte_size);
        return;
    }
    if (tb->dtype == QNN_DATATYPE_FLOAT_16) {
        const __fp16 *src = (const __fp16 *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = (float)src[i];
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_16) {
        const uint16_t *src = (const uint16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_UFIXED_POINT_8) {
        const uint8_t *src = (const uint8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        const int16_t *src = (const int16_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    } else if (tb->dtype == QNN_DATATYPE_SFIXED_POINT_8) {
        const int8_t *src = (const int8_t *)tb->buf;
        for (size_t i = 0; i < tb->num_elems; i++) dst[i] = ((float)src[i] + (float)tb->offset) * tb->scale;
    }
}

typedef Qnn_ErrorHandle_t (*QnnInterfaceGetProvidersFn)(const QnnInterface_t ***providerList, uint32_t *numProviders);
typedef Qnn_ErrorHandle_t (*QnnSystemInterfaceGetProvidersFn)(const QnnSystemInterface_t ***providerList, uint32_t *numProviders);

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <ctx0.bin> [ctx1.bin ...]\n", argv[0]);
        return 1;
    }
    const char *backend_lib_name = getenv("QNN_BACKEND_LIB");
    if (!backend_lib_name || !backend_lib_name[0]) backend_lib_name = "libQnnHtp.so";
    int is_gpu = (strstr(backend_lib_name, "Gpu") != NULL);

    void *be_lib = dlopen(backend_lib_name, RTLD_NOW);
    void *sys_lib = dlopen("libQnnSystem.so", RTLD_NOW);
    if (!be_lib || !sys_lib) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", backend_lib_name, dlerror());
        return 2;
    }
    QnnInterfaceGetProvidersFn get_prov = (QnnInterfaceGetProvidersFn)dlsym(be_lib, "QnnInterface_getProviders");
    QnnSystemInterfaceGetProvidersFn get_sys_prov = (QnnSystemInterfaceGetProvidersFn)dlsym(sys_lib, "QnnSystemInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t nprov = 0;
    const QnnSystemInterface_t **sprovs = NULL; uint32_t nsprov = 0;
    if (!get_prov || get_prov(&provs, &nprov) != QNN_SUCCESS || nprov == 0) return 3;
    if (!get_sys_prov || get_sys_prov(&sprovs, &nsprov) != QNN_SUCCESS || nsprov == 0) return 4;
    const QNN_INTERFACE_VER_TYPE *qnn = &provs[0]->QNN_INTERFACE_VER_NAME;
    const QNN_SYSTEM_INTERFACE_VER_TYPE *qsys = &sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    if (!is_gpu) init_rpcmem();

    Qnn_BackendHandle_t backend = NULL;
    Qnn_DeviceHandle_t device = NULL;
    if (qnn->backendCreate(NULL, NULL, &backend) != QNN_SUCCESS) return 5;
    if (!is_gpu && qnn->deviceCreate && qnn->deviceCreate(NULL, NULL, &device) != QNN_SUCCESS) return 6;

    if (!is_gpu && qnn->deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t dev_infra = NULL;
        if (qnn->deviceGetInfrastructure(&dev_infra) == QNN_SUCCESS && dev_infra) {
            QnnHtpDevice_Infrastructure_t *htp_infra = (QnnHtpDevice_Infrastructure_t *)dev_infra;
            if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                QnnHtpDevice_PerfInfrastructure_t *perf = &htp_infra->perfInfra;
                uint32_t power_cfg_id = 0;
                if (perf->createPowerConfigId && perf->createPowerConfigId(0, 0, &power_cfg_id) == QNN_SUCCESS) {
                    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
                    dcvs.dcvsV3Config.contextId = power_cfg_id;
                    dcvs.dcvsV3Config.setDcvsEnable = 1;
                    dcvs.dcvsV3Config.dcvsEnable = 0;
                    dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
                    dcvs.dcvsV3Config.setSleepLatency = 1;
                    dcvs.dcvsV3Config.sleepLatency = 40;
                    dcvs.dcvsV3Config.setBusParams = 1;
                    dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.setCoreParams = 1;
                    dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

                    QnnHtpPerfInfrastructure_PowerConfig_t rpc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    rpc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
                    rpc.rpcControlLatencyConfig = 100;

                    const QnnHtpPerfInfrastructure_PowerConfig_t *cfgs[] = { &dcvs, &rpc, NULL };
                    if (perf->setPowerConfig(power_cfg_id, cfgs) == QNN_SUCCESS) {
                        fprintf(stderr, "HTP BURST power mode enabled!\n");
                    }
                }
            }
        }
    }

    int num_files = argc - 1;
    int num_models = 0;
    LoadedModel models[MAX_MODELS];
    memset(models, 0, sizeof(models));

    for (int f = 0; f < num_files && num_models < MAX_MODELS; f++) {
        FILE *fp = fopen(argv[f + 1], "rb");
        if (!fp) return 7;
        fseek(fp, 0, SEEK_END);
        size_t sz = (size_t)ftell(fp);
        fseek(fp, 0, SEEK_SET);
        void *bin = malloc(sz);
        if (fread(bin, 1, sz, fp) != sz) return 8;
        fclose(fp);

        QnnSystemContext_Handle_t sctx = NULL;
        qsys->systemContextCreate(&sctx);
        const QnnSystemContext_BinaryInfo_t *binfo = NULL;
        Qnn_ContextBinarySize_t binfo_sz = 0;
        if (qsys->systemContextGetBinaryInfo(sctx, bin, (uint64_t)sz, &binfo, &binfo_sz) != QNN_SUCCESS) return 9;

        Qnn_ContextHandle_t ctx = NULL;
        if (qnn->contextCreateFromBinary(backend, device, NULL, bin, (uint64_t)sz, &ctx, NULL) != QNN_SUCCESS) return 10;

        uint32_t ngraphs = 0;
        const QnnSystemContext_GraphInfo_t *graphs = NULL;
        if (binfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
            ngraphs = binfo->contextBinaryInfoV1.numGraphs;
            graphs = binfo->contextBinaryInfoV1.graphs;
        } else if (binfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
            ngraphs = binfo->contextBinaryInfoV2.numGraphs;
            graphs = binfo->contextBinaryInfoV2.graphs;
        } else if (binfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
            ngraphs = binfo->contextBinaryInfoV3.numGraphs;
            graphs = binfo->contextBinaryInfoV3.graphs;
        }

        for (uint32_t g = 0; g < ngraphs && num_models < MAX_MODELS; g++) {
            LoadedModel *lm = &models[num_models];
            lm->ctx = ctx;
            lm->owns_ctx = (g == 0);
            const char *gname = NULL;
            const Qnn_Tensor_t *ins = NULL, *outs = NULL;
            uint32_t nin = 0, nout = 0;
            if (graphs[g].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
                gname = graphs[g].graphInfoV1.graphName;
                ins = graphs[g].graphInfoV1.graphInputs; nin = graphs[g].graphInfoV1.numGraphInputs;
                outs = graphs[g].graphInfoV1.graphOutputs; nout = graphs[g].graphInfoV1.numGraphOutputs;
            } else if (graphs[g].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
                gname = graphs[g].graphInfoV2.graphName;
                ins = graphs[g].graphInfoV2.graphInputs; nin = graphs[g].graphInfoV2.numGraphInputs;
                outs = graphs[g].graphInfoV2.graphOutputs; nout = graphs[g].graphInfoV2.numGraphOutputs;
            } else if (graphs[g].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
                gname = graphs[g].graphInfoV3.graphName;
                ins = graphs[g].graphInfoV3.graphInputs; nin = graphs[g].graphInfoV3.numGraphInputs;
                outs = graphs[g].graphInfoV3.graphOutputs; nout = graphs[g].graphInfoV3.numGraphOutputs;
            }
            snprintf(lm->graph_name, sizeof(lm->graph_name), "%s", gname ? gname : "");
            if (qnn->graphRetrieve(ctx, lm->graph_name, &lm->graph) != QNN_SUCCESS) return 11;
            lm->num_in = nin < MAX_TENSORS ? nin : MAX_TENSORS;
            lm->num_out = nout < MAX_TENSORS ? nout : MAX_TENSORS;
            for (uint32_t i = 0; i < lm->num_in; i++) init_tensor_buf(&lm->ins[i], &ins[i], &lm->q_ins[i]);
            for (uint32_t i = 0; i < lm->num_out; i++) init_tensor_buf(&lm->outs[i], &outs[i], &lm->q_outs[i]);
            if (!is_gpu) register_model_rpcmem(qnn, lm, num_models);
            num_models++;
        }
        qsys->systemContextFree(sctx);
        free(bin);
    }

    const char *shm_path = getenv("QNN_SHM_PATH");
    uint8_t *shm_base = NULL;
    size_t shm_total = 0;
    int shm_fd = -1;
    if (shm_path && shm_path[0]) {
        for (int m = 0; m < num_models; m++) {
            for (uint32_t i = 0; i < models[m].num_in; i++) {
                models[m].ins[i].shm_off = shm_total;
                shm_total += models[m].ins[i].num_elems * sizeof(float);
            }
            for (uint32_t i = 0; i < models[m].num_out; i++) {
                models[m].outs[i].shm_off = shm_total;
                shm_total += models[m].outs[i].num_elems * sizeof(float);
            }
        }
        if (shm_total == 0) shm_total = 4096;
        shm_fd = open(shm_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (shm_fd < 0 || ftruncate(shm_fd, (off_t)shm_total) != 0) return 12;
        shm_base = (uint8_t *)mmap(NULL, shm_total, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
        if (shm_base == MAP_FAILED) return 13;
        printf("READY SHM %zu", shm_total);
        for (int m = 0; m < num_models; m++) {
            printf(" ");
            for (uint32_t i = 0; i < models[m].num_in; i++)
                printf("%s%zu:%zu", i ? "," : "", models[m].ins[i].shm_off, models[m].ins[i].num_elems);
            printf("|");
            for (uint32_t i = 0; i < models[m].num_out; i++)
                printf("%s%zu:%zu", i ? "," : "", models[m].outs[i].shm_off, models[m].outs[i].num_elems);
        }
        printf("\n");
    } else {
        printf("READY\n");
    }
    fflush(stdout);

    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == 10 || line[len - 1] == 13)) line[--len] = 0;
        if (len == 0) continue;
        if (strcmp(line, "QUIT") == 0) break;

        if (strncmp(line, "COPY ", 5) == 0) {
            int sm = -1, so = -1, dm = -1, di = -1;
            char *ce = line + 5; sm = (int)strtol(ce, &ce, 10); so = (int)strtol(ce, &ce, 10); dm = (int)strtol(ce, &ce, 10); di = (int)strtol(ce, &ce, 10); if (
                sm < 0 || sm >= num_models || dm < 0 || dm >= num_models ||
                so < 0 || (uint32_t)so >= models[sm].num_out ||
                di < 0 || (uint32_t)di >= models[dm].num_in) {
                printf("ERR bad copy args\n"); fflush(stdout); continue;
            }
            TensorBuf *src = &models[sm].outs[so];
            TensorBuf *dst = &models[dm].ins[di];
            if (src->num_elems != dst->num_elems) {
                printf("ERR copy nelem mismatch\n"); fflush(stdout); continue;
            }
            double t0 = now_ms();
            if (src->dtype == dst->dtype && src->byte_size == dst->byte_size &&
                src->scale == dst->scale && src->offset == dst->offset) {
                memcpy(dst->buf, src->buf, src->byte_size);
            } else {
                float *tmp = (float *)malloc(src->num_elems * sizeof(float));
                save_tensor_to_ptr(tmp, src);
                load_f32_from_ptr(tmp, dst);
                free(tmp);
            }
            printf("OK %.2f\n", now_ms() - t0);
            fflush(stdout);
            continue;
        }

        if (strncmp(line, "RUNM ", 5) == 0) {
            if (!shm_base) { printf("ERR no shm\n"); fflush(stdout); continue; }
            int idx = -1;
            uint32_t in_mask = 0xFFFFFFFFu, out_mask = 0xFFFFFFFFu;
            char *re = line + 5, *re2 = NULL; idx = (int)strtol(re, &re2, 10); if (re2 == re || idx < 0 || idx >= num_models) {
                printf("ERR bad idx\n"); fflush(stdout); continue;
            }
            while (*re2 == 32) re2++; if (*re2) { in_mask = (uint32_t)strtoul(re2, &re, 16); while (*re == 32) re++; if (*re) out_mask = (uint32_t)strtoul(re, NULL, 16); }
            LoadedModel *lm = &models[idx];
            for (uint32_t i = 0; i < lm->num_in; i++) {
                if (in_mask & (1u << i)) {
                    const float *src = (const float *)(shm_base + lm->ins[i].shm_off);
                    load_f32_from_ptr(src, &lm->ins[i]);
                }
            }
            double t0 = now_ms();
            Qnn_ErrorHandle_t rc = qnn->graphExecute(lm->graph, lm->q_ins, lm->num_in, lm->q_outs, lm->num_out, NULL, NULL);
            double dt = now_ms() - t0;
            if (rc != QNN_SUCCESS) {
                printf("ERR graphExecute=%lu\n", (unsigned long)rc);
                fflush(stdout);
                continue;
            }
            for (uint32_t i = 0; i < lm->num_out; i++) {
                if (out_mask & (1u << i)) {
                    float *dst = (float *)(shm_base + lm->outs[i].shm_off);
                    save_tensor_to_ptr(dst, &lm->outs[i]);
                }
            }
            printf("OK %.2f\n", dt);
            fflush(stdout);
            continue;
        }
    }

    if (shm_base && shm_base != MAP_FAILED) munmap(shm_base, shm_total);
    if (shm_fd >= 0) close(shm_fd);
    for (int m = 0; m < num_models; m++) {
        for (uint32_t i = 0; i < models[m].num_in; i++) {
            if (models[m].ins[i].mem_handle && qnn->memDeRegister)
                qnn->memDeRegister(&models[m].ins[i].mem_handle, 1);
            if (!models[m].ins[i].is_rpcmem && models[m].ins[i].buf) free(models[m].ins[i].buf);
        }
        for (uint32_t i = 0; i < models[m].num_out; i++) {
            if (models[m].outs[i].mem_handle && qnn->memDeRegister)
                qnn->memDeRegister(&models[m].outs[i].mem_handle, 1);
            if (!models[m].outs[i].is_rpcmem && models[m].outs[i].buf) free(models[m].outs[i].buf);
        }
        if (models[m].rpcmem_slab && g_rpcmem_free) g_rpcmem_free(models[m].rpcmem_slab);
    }
    for (int m = 0; m < num_models; m++) {
        if (models[m].owns_ctx && models[m].ctx) qnn->contextFree(models[m].ctx, NULL);
    }
    if (device && qnn->deviceFree) qnn->deviceFree(device);
    if (backend) qnn->backendFree(backend);
    return 0;
}

__asm__(
    ".global _start\n"
    "_start:\n"
    "  mov x0, sp\n"
    "  mov x1, #0\n"
    "  adrp x2, main\n"
    "  add x2, x2, :lo12:main\n"
    "  adrp x3, _qnn_dummy_structors\n"
    "  add x3, x3, :lo12:_qnn_dummy_structors\n"
    "  b __libc_init\n"
    ".data\n"
    "_qnn_dummy_structors: .quad 0, 0, 0, 0\n"
);
