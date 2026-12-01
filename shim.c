#include "shim.h"

#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

// Signals. The Go runtime signals its own threads (SIGURG for goroutine preemption, and
// others). HailoRT waits on its queues with poll() and treats EINTR as fatal ("poll failed
// with errno=4", then HAILO_INTERNAL_FAILURE). So every HailoRT call runs with the
// asynchronous signals blocked on the calling thread, and the threads HailoRT starts for
// itself are created inside ghrt_open (or ghrt_device_open), under that mask, so they
// inherit it. Synchronous
// (crash) signals stay deliverable, so a crash still gets a Go traceback.
static void block_signals(sigset_t *old) {
    sigset_t s;
    sigfillset(&s);
    sigdelset(&s, SIGSEGV);
    sigdelset(&s, SIGBUS);
    sigdelset(&s, SIGFPE);
    sigdelset(&s, SIGILL);
    sigdelset(&s, SIGTRAP);
    sigdelset(&s, SIGABRT);
    pthread_sigmask(SIG_BLOCK, &s, old);
}

static void restore_signals(const sigset_t *old) {
    pthread_sigmask(SIG_SETMASK, old, NULL);
}

static int is_nms_order(hailo_format_order_t o) {
    return o == HAILO_FORMAT_ORDER_HAILO_NMS || o == HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS ||
           o == HAILO_FORMAT_ORDER_HAILO_NMS_BY_SCORE || o == HAILO_FORMAT_ORDER_HAILO_NMS_WITH_BYTE_MASK ||
           o == HAILO_FORMAT_ORDER_HAILO_NMS_ON_CHIP;
}

static void fill_info(const hailo_vstream_info_t *vi, size_t frame_size, int type, int order,
                      ghrt_stream_info *out) {
    memset(out, 0, sizeof(*out));
    strncpy(out->name, vi->name, sizeof(out->name) - 1);
    out->type = type;
    out->order = order;
    out->is_nms = order == HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS;
    if (out->is_nms) {
        out->nms_classes = vi->nms_shape.number_of_classes;
        out->nms_max_per_class = vi->nms_shape.max_bboxes_per_class;
    } else {
        out->height = vi->shape.height;
        out->width = vi->shape.width;
        out->features = vi->shape.features;
    }
    out->qp_zp = vi->quant_info.qp_zp;
    out->qp_scale = vi->quant_info.qp_scale;
    out->frame_size = frame_size;
}

// close_model releases everything; it returns the first release that failed (0 if none),
// but always releases the rest.
static int close_model(ghrt_model *m) {
    hailo_status first = HAILO_SUCCESS, st;
#define KEEP_FIRST(call)                                        \
    do {                                                        \
        st = (call);                                            \
        if (st != HAILO_SUCCESS && first == HAILO_SUCCESS)      \
            first = st;                                         \
    } while (0)
    if (m->n_out > 0) KEEP_FIRST(hailo_release_output_vstreams(m->out, m->n_out));
    if (m->in != NULL) KEEP_FIRST(hailo_release_input_vstreams(&m->in, 1));
    if (m->hef != NULL) KEEP_FIRST(hailo_release_hef(m->hef));
    if (m->vdev != NULL && m->owns_vdev) KEEP_FIRST(hailo_release_vdevice(m->vdev));
#undef KEEP_FIRST
    memset(m, 0, sizeof(*m));
    return (int)first;
}

#define TRY(step, call)                  \
    do {                                 \
        hailo_status st_ = (call);       \
        if (st_ != HAILO_SUCCESS) {      \
            *op = (step);                \
            (void)close_model(m);        \
            return (int)st_;             \
        }                                \
    } while (0)

static hailo_status create_vdevice(hailo_vdevice *v) {
    hailo_vdevice_params_t vp;
    hailo_status st = hailo_init_vdevice_params(&vp);
    if (st != HAILO_SUCCESS) return st;
    vp.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;
    return hailo_create_vdevice(&vp, v);
}

// open_model loads the HEF on vdev, or on a vdevice of its own when vdev is NULL.
static int open_model(hailo_vdevice vdev, const char *path, uint16_t batch, uint32_t queue, ghrt_model *m,
                      const char **op) {
    memset(m, 0, sizeof(*m));

    if (vdev == NULL) {
        TRY("create vdevice", create_vdevice(&m->vdev));
        m->owns_vdev = 1;
    } else {
        m->vdev = vdev;
    }
    TRY("load HEF", hailo_create_hef_file(&m->hef, path));

    // hailo_configure_params_t is large (per-stream arrays): keep it off the stack.
    hailo_configure_params_t *cp = calloc(1, sizeof(*cp));
    if (cp == NULL) {
        *op = "allocate configure params";
        (void)close_model(m);
        return (int)HAILO_OUT_OF_HOST_MEMORY;
    }
    hailo_status st = hailo_init_configure_params_by_vdevice(m->hef, m->vdev, cp);
    if (st == HAILO_SUCCESS) {
        for (size_t i = 0; i < cp->network_group_params_count; i++)
            cp->network_group_params[i].batch_size = batch;
        size_t ng_count = 1;
        st = hailo_configure_vdevice(m->vdev, m->hef, cp, &m->ng, &ng_count);
    }
    free(cp);
    TRY("configure", st);

    hailo_input_vstream_params_by_name_t ip[4];
    size_t ic = 4;
    TRY("input vstream params", hailo_make_input_vstream_params(m->ng, false, HAILO_FORMAT_TYPE_UINT8, ip, &ic));
    if (ic != 1) {
        *op = "model must have exactly one input";
        (void)close_model(m);
        return (int)HAILO_INVALID_ARGUMENT;
    }
    ip[0].params.queue_size = queue;

    hailo_output_vstream_params_by_name_t o[GHRT_MAX_OUT];
    size_t oc = GHRT_MAX_OUT;
    TRY("output vstream params", hailo_make_output_vstream_params(m->ng, false, HAILO_FORMAT_TYPE_FLOAT32, o, &oc));
    // Raw (non-NMS) outputs: ask for plain NHWC on the host; some default to FCR (a device
    // order). Which outputs are NMS comes from the HEF's vstream infos, because the params
    // still say AUTO here, and forcing NHWC on an NMS output is rejected.
    hailo_vstream_info_t infos[GHRT_MAX_INFOS];
    size_t ninfo = GHRT_MAX_INFOS;
    TRY("read the HEF's vstream infos", hailo_hef_get_all_vstream_infos(m->hef, NULL, infos, &ninfo));
    for (size_t i = 0; i < oc; i++) {
        o[i].params.queue_size = queue;
        for (size_t k = 0; k < ninfo; k++) {
            if (strcmp(infos[k].name, o[i].name) != 0)
                continue;
            if (!is_nms_order(infos[k].format.order))
                o[i].params.user_buffer_format.order = HAILO_FORMAT_ORDER_NHWC;
            break;
        }
    }

    TRY("create input vstream", hailo_create_input_vstreams(m->ng, ip, 1, &m->in));
    TRY("create output vstreams", hailo_create_output_vstreams(m->ng, o, oc, m->out));
    m->n_out = oc;
    return 0;
}

int ghrt_open(const char *path, uint16_t batch, uint32_t queue, ghrt_model *m, const char **op) {
    sigset_t old;
    block_signals(&old);
    int rc = open_model(NULL, path, batch, queue, m, op);
    restore_signals(&old);
    return rc;
}

int ghrt_open_on(hailo_vdevice v, const char *path, uint16_t batch, uint32_t queue, ghrt_model *m, const char **op) {
    if (v == NULL) {
        *op = "open on a closed device";
        return (int)HAILO_INVALID_ARGUMENT;
    }
    sigset_t old;
    block_signals(&old);
    int rc = open_model(v, path, batch, queue, m, op);
    restore_signals(&old);
    return rc;
}

int ghrt_device_open(hailo_vdevice *v, const char **op) {
    sigset_t old;
    block_signals(&old); // the scheduler's threads start here: they inherit the mask
    hailo_status st = create_vdevice(v);
    restore_signals(&old);
    if (st != HAILO_SUCCESS) *op = "create vdevice";
    return (int)st;
}

int ghrt_device_close(hailo_vdevice v) {
    sigset_t old;
    block_signals(&old);
    hailo_status st = hailo_release_vdevice(v);
    restore_signals(&old);
    return (int)st;
}

static int input_info(ghrt_model *m, ghrt_stream_info *out) {
    hailo_vstream_info_t vi;
    size_t fs;
    hailo_status st;
    if ((st = hailo_get_input_vstream_info(m->in, &vi)) != HAILO_SUCCESS) return st;
    if ((st = hailo_get_input_vstream_frame_size(m->in, &fs)) != HAILO_SUCCESS) return st;
    fill_info(&vi, fs, HAILO_FORMAT_TYPE_UINT8, vi.format.order, out);
    return 0;
}

static int output_info(ghrt_model *m, size_t i, ghrt_stream_info *out) {
    hailo_vstream_info_t vi;
    hailo_format_t uf;
    size_t fs;
    hailo_status st;
    if (i >= m->n_out) return (int)HAILO_INVALID_ARGUMENT;
    if ((st = hailo_get_output_vstream_info(m->out[i], &vi)) != HAILO_SUCCESS) return st;
    if ((st = hailo_get_output_vstream_user_format(m->out[i], &uf)) != HAILO_SUCCESS) return st;
    if ((st = hailo_get_output_vstream_frame_size(m->out[i], &fs)) != HAILO_SUCCESS) return st;
    fill_info(&vi, fs, uf.type, uf.order, out);
    return 0;
}

int ghrt_input_info(ghrt_model *m, ghrt_stream_info *out) {
    sigset_t old;
    block_signals(&old);
    int rc = input_info(m, out);
    restore_signals(&old);
    return rc;
}

int ghrt_output_info(ghrt_model *m, size_t i, ghrt_stream_info *out) {
    sigset_t old;
    block_signals(&old);
    int rc = output_info(m, i, out);
    restore_signals(&old);
    return rc;
}

int ghrt_set_nms_score_threshold(ghrt_model *m, size_t i, float th) {
    if (i >= m->n_out) return (int)HAILO_INVALID_ARGUMENT;
    sigset_t old;
    block_signals(&old);
    int rc = hailo_vstream_set_nms_score_threshold(m->out[i], th);
    restore_signals(&old);
    return rc;
}

int ghrt_write(ghrt_model *m, const void *buf, size_t n) {
    sigset_t old;
    block_signals(&old);
    int rc = hailo_vstream_write_raw_buffer(m->in, buf, n);
    restore_signals(&old);
    return rc;
}

int ghrt_read(ghrt_model *m, size_t i, void *buf, size_t n) {
    if (i >= m->n_out) return (int)HAILO_INVALID_ARGUMENT;
    sigset_t old;
    block_signals(&old);
    int rc = hailo_vstream_read_raw_buffer(m->out[i], buf, n);
    restore_signals(&old);
    return rc;
}

int ghrt_close(ghrt_model *m) {
    sigset_t old;
    block_signals(&old);
    int rc = close_model(m);
    restore_signals(&old);
    return rc;
}

int ghrt_library_version(uint32_t *major, uint32_t *minor, uint32_t *revision) {
    hailo_version_t v;
    sigset_t old;
    block_signals(&old);
    hailo_status st = hailo_get_library_version(&v);
    restore_signals(&old);
    if (st != HAILO_SUCCESS) return st;
    *major = v.major;
    *minor = v.minor;
    *revision = v.revision;
    return 0;
}

const char *ghrt_status_message(int status) {
    return hailo_get_status_message((hailo_status)status);
}
