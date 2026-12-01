// C side of package hailort: keeps the HailoRT handles of one model, runs every HailoRT
// call with asynchronous signals blocked (see shim.c), and flattens what cgo can't reach
// directly (the anonymous union in hailo_vstream_info_t).
#ifndef GO_HAILORT_SHIM_H
#define GO_HAILORT_SHIM_H

#include <stddef.h>
#include <stdint.h>
#include <hailo/hailort.h>

#define GHRT_MAX_OUT 16
#define GHRT_MAX_INFOS 64 // input + output vstreams of one HEF

typedef struct {
    hailo_vdevice vdev;
    int owns_vdev; // created for this model alone (released with it)
    hailo_hef hef;
    hailo_configured_network_group ng;
    hailo_input_vstream in;
    size_t n_out;
    hailo_output_vstream out[GHRT_MAX_OUT];
} ghrt_model;

typedef struct {
    char name[HAILO_MAX_STREAM_NAME_SIZE];
    int type;                  // hailo_format_type_t of the host buffer
    int order;                 // hailo_format_order_t of the host buffer
    int is_nms;                // order is HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS
    uint32_t height, width, features;           // image shape (when not NMS)
    uint32_t nms_classes, nms_max_per_class;    // NMS shape (when NMS)
    float qp_zp, qp_scale;
    size_t frame_size;         // bytes per frame on the host side
} ghrt_stream_info;

// Functions return a hailo_status (0 = success). Those that call into the runtime run with
// asynchronous signals blocked (see shim.c).
//
// ghrt_open loads the HEF on a vdevice with the round-robin scheduler (network groups
// activate themselves). Input UINT8; outputs FLOAT32, raw ones in NHWC order. On failure
// *op names the step that failed and nothing is left open.
int ghrt_open(const char *path, uint16_t batch, uint32_t queue, ghrt_model *m, const char **op);
// ghrt_device_open creates a vdevice (round-robin scheduler) for several models to share:
// load each with ghrt_open_on, close them all, then ghrt_device_close it. A process can
// create only one vdevice on a single accelerator.
int ghrt_device_open(hailo_vdevice *v, const char **op);
int ghrt_device_close(hailo_vdevice v);
int ghrt_open_on(hailo_vdevice v, const char *path, uint16_t batch, uint32_t queue, ghrt_model *m, const char **op);
int ghrt_input_info(ghrt_model *m, ghrt_stream_info *out);
int ghrt_output_info(ghrt_model *m, size_t i, ghrt_stream_info *out);
int ghrt_set_nms_score_threshold(ghrt_model *m, size_t i, float th);
int ghrt_write(ghrt_model *m, const void *buf, size_t n);
int ghrt_read(ghrt_model *m, size_t i, void *buf, size_t n);
int ghrt_close(ghrt_model *m); // releases everything; returns the first failed release
int ghrt_library_version(uint32_t *major, uint32_t *minor, uint32_t *revision);
const char *ghrt_status_message(int status);

#endif
