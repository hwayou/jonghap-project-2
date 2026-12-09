// AArch64 kernels for the two deployed RGB resize ratios and the 71621 mask.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>

enum { LANES = 16, CHANNELS = 3, WEIGHT_ONE = 2048 };

typedef struct {
    int start;
    uint8_t index[LANES];
    uint16_t right_weight[LANES];
} HorizontalBlock;

typedef struct {
    int source_width, source_height, width, height;
    HorizontalBlock *blocks;
} ResizePlan;

static HorizontalBlock camera_blocks[1440 * CHANNELS / LANES];
static HorizontalBlock hud_blocks[1280 * CHANNELS / LANES];
static const ResizePlan camera = {1920, 1080, 1440, 810, camera_blocks};
static const ResizePlan hud = {1440, 810, 1280, 720, hud_blocks};
static pthread_once_t plans_once = PTHREAD_ONCE_INIT;

static void prepare_plan(const ResizePlan *plan, int swap_rb) {
    for (int offset = 0; offset < plan->width * CHANNELS; offset += LANES) {
        HorizontalBlock *block = &plan->blocks[offset / LANES];
        for (int lane = 0; lane < LANES; ++lane) {
            int byte = offset + lane;
            int x = byte / CHANNELS;
            float source_x = (float)((x + 0.5) * plan->source_width / plan->width - 0.5);
            int left = (int)source_x;
            if (lane == 0) {
                // Each group reads two 16-byte vectors within the source scanline.
                int last_start = plan->source_width * CHANNELS - 2 * LANES;
                block->start = left * CHANNELS < last_start ? left * CHANNELS : last_start;
            }
            int channel = byte % CHANNELS;
            if (swap_rb) channel = 2 - channel;
            block->index[lane] = left * CHANNELS + channel - block->start;
            block->right_weight[lane] = (uint16_t)lrintf((source_x - left) * WEIGHT_ONE);
        }
    }
}

static void prepare_plans(void) {
    prepare_plan(&camera, 0);
    prepare_plan(&hud, 1);
}

// Preserve the intermediate shifts and rounding of OpenCV's uint8 INTER_LINEAR.
static inline uint16x8_t horizontal(uint8x8_t left, uint8x8_t right, uint16x8_t weight) {
    uint16x8_t l = vmovl_u8(left), r = vmovl_u8(right);
    uint16x8_t complement = vsubq_u16(vdupq_n_u16(WEIGHT_ONE), weight);
    uint32x4_t lo = vmull_u16(vget_low_u16(l), vget_low_u16(complement));
    uint32x4_t hi = vmull_high_u16(l, complement);
    lo = vmlal_u16(lo, vget_low_u16(r), vget_low_u16(weight));
    hi = vmlal_high_u16(hi, r, weight);
    return vcombine_u16(vshrn_n_u32(lo, 4), vshrn_n_u32(hi, 4));
}

static inline uint16x8_t vertical_term(uint16x8_t row, uint16_t weight) {
    return vcombine_u16(vshrn_n_u32(vmull_n_u16(vget_low_u16(row), weight), 16),
                        vshrn_n_u32(vmull_high_n_u16(row, weight), 16));
}

static inline uint8x8_t vertical(uint16x8_t top, uint16x8_t bottom, uint16_t weight) {
    return vrshrn_n_u16(vaddq_u16(vertical_term(top, WEIGHT_ONE - weight),
                                  vertical_term(bottom, weight)), 2);
}

static void resize_image(const ResizePlan *plan, const uint8_t *src, uint8_t *dst) {
    const int stride = plan->source_width * CHANNELS;
    for (int y = 0; y < plan->height; ++y) {
        float source_y = (float)((y + 0.5) * plan->source_height / plan->height - 0.5);
        int top = (int)source_y;
        uint16_t weight = (uint16_t)lrintf((source_y - top) * WEIGHT_ONE);
        const uint8_t *row = src + top * stride;
        for (int offset = 0; offset < plan->width * CHANNELS; offset += LANES) {
            const HorizontalBlock *block = &plan->blocks[offset / LANES];
            const uint8_t *upper = row + block->start, *lower = upper + stride;
            uint8x16x2_t a = {{vld1q_u8(upper), vld1q_u8(upper + LANES)}};
            uint8x16x2_t b = {{vld1q_u8(lower), vld1q_u8(lower + LANES)}};
            uint8x16_t left = vld1q_u8(block->index);
            uint8x16_t right = vaddq_u8(left, vdupq_n_u8(CHANNELS));
            uint8x16_t al = vqtbl2q_u8(a, left), ar = vqtbl2q_u8(a, right);
            uint8x16_t bl = vqtbl2q_u8(b, left), br = vqtbl2q_u8(b, right);
            uint16x8_t w0 = vld1q_u16(block->right_weight);
            uint16x8_t w1 = vld1q_u16(block->right_weight + 8);
            uint8x8_t lo = vertical(horizontal(vget_low_u8(al), vget_low_u8(ar), w0),
                                    horizontal(vget_low_u8(bl), vget_low_u8(br), w0), weight);
            uint8x8_t hi = vertical(horizontal(vget_high_u8(al), vget_high_u8(ar), w1),
                                    horizontal(vget_high_u8(bl), vget_high_u8(br), w1), weight);
            vst1q_u8(dst + offset, vcombine_u8(lo, hi));
        }
        dst += plan->width * CHANNELS;
    }
}

static PyObject *resize_rgb(PyObject *self, PyObject *args) {
    Py_buffer src, dst;
    int swap_rb;
    if (!PyArg_ParseTuple(args, "y*w*p", &src, &dst, &swap_rb)) return NULL;
    const ResizePlan *plan = swap_rb ? &hud : &camera;
    int valid = src.len == plan->source_width * plan->source_height * CHANNELS &&
                dst.len == plan->width * plan->height * CHANNELS;
    if (valid) {
        Py_BEGIN_ALLOW_THREADS
        resize_image(plan, src.buf, dst.buf);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&dst);
    PyBuffer_Release(&src);
    if (!valid) return PyErr_Format(PyExc_ValueError, "unexpected RGB buffer size");
    Py_RETURN_NONE;
}

enum { MASK_PLANE = 416 * 960, MASK_CONTENT = 408 * 960 };

static int classify(const float *scores, uint8_t *dst) {
    uint32x4_t max_bits = vdupq_n_u32(0);
    for (int i = 0; i < MASK_PLANE; i += LANES) {
        uint16x4_t ids[4];
        for (int j = 0; j < 4; ++j) {
            const float *pixel = scores + i + j * 4;
            float32x4_t bg = vld1q_f32(pixel), stop = vld1q_f32(pixel + MASK_PLANE);
            float32x4_t cross = vld1q_f32(pixel + 2 * MASK_PLANE);
            uint32x4_t bits = vmaxq_u32(vreinterpretq_u32_f32(vabsq_f32(bg)),
                                        vreinterpretq_u32_f32(vabsq_f32(stop)));
            max_bits = vmaxq_u32(max_bits, vmaxq_u32(bits, vreinterpretq_u32_f32(vabsq_f32(cross))));
            // Strict comparisons keep the first class on a tie.
            uint32x4_t stop_ids = vshrq_n_u32(vcgtq_f32(stop, bg), 31);
            ids[j] = vmovn_u32(vbslq_u32(vcgtq_f32(cross, vmaxq_f32(bg, stop)),
                                         vdupq_n_u32(2), stop_ids));
        }
        if (i < MASK_CONTENT) {
            vst1q_u8(dst + i, vcombine_u8(vmovn_u16(vcombine_u16(ids[0], ids[1])),
                                         vmovn_u16(vcombine_u16(ids[2], ids[3]))));
        }
    }
    // Check NaN and infinity in all three planes, including the padded rows.
    return vmaxvq_u32(max_bits) < UINT32_C(0x7f800000);
}

static PyObject *class_mask(PyObject *self, PyObject *args) {
    Py_buffer src, dst;
    if (!PyArg_ParseTuple(args, "y*w*", &src, &dst)) return NULL;
    int valid = src.len == 3 * MASK_PLANE * sizeof(float) &&
                (uintptr_t)src.buf % _Alignof(float) == 0 && dst.len == MASK_CONTENT;
    if (valid) {
        Py_BEGIN_ALLOW_THREADS
        valid = classify(src.buf, dst.buf);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&dst);
    PyBuffer_Release(&src);
    if (!valid) return PyErr_Format(PyExc_ValueError, "Expected finite [1,3,416,960] logits");
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"resize_rgb", resize_rgb, METH_VARARGS, "Resize the fixed camera or HUD image."},
    {"class_mask", class_mask, METH_VARARGS, "Select finite 71621 logits into a class mask."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_neon", NULL, -1, methods};

PyMODINIT_FUNC PyInit__neon(void) {
    pthread_once(&plans_once, prepare_plans);
    return PyModule_Create(&module);
}
