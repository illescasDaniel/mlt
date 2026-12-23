/*
 * cuda_encode.c -- frames that reach NVENC without passing through RAM (MLT_MOVIT_CUDA_ENCODE=0 turns it off)
 * Copyright (C) 2026 Meltytech, LLC
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 */

#include "cuda_encode.h"
#include <framework/mlt_log.h>

#ifndef HAVE_FFNVCODEC

void mlt_avformat_cuda_setup(mlt_properties properties, const AVCodec *codec, AVCodecContext *c)
{
    if (mlt_cuda_encode_enabled())
        mlt_log_info(NULL, "[avformat cuda] built without nv-codec-headers\n");
}

AVFrame *mlt_avformat_cuda_frame(mlt_frame frame)
{
    return NULL;
}

AVFrame *mlt_avformat_cuda_upload(mlt_cuda_target target, const AVFrame *picture)
{
    return NULL;
}

void mlt_avformat_cuda_close(mlt_cuda_target target) {}

#else

#include <ffnvcodec/dynlink_loader.h> // before hwcontext_cuda.h: it stands in for cuda.h
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/pixdesc.h>

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Surfaces for frames waiting in the consumers' queues, 1.5 x 16 bit per pixel each (25 MB of VRAM
// at 3840x2160). Once a frame is sent, only NVENC holds it, in place of its own input buffer.
#define CUDA_SURFACES (8)
// How long movit waits for a free surface before it falls back to the RAM path.
#define CUDA_WAIT_MS (500)

typedef struct cuda_target cuda_target;

typedef struct
{
    struct mlt_cuda_surface_s base; // first: the public pointer
    cuda_target *target;
    AVFrame *frame;
    int busy;
} cuda_slot;

struct cuda_target
{
    struct mlt_cuda_target_s base; // first: the public pointer
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    int refs;
    int closed;
    int stalled; // a wait timed out and nothing was released since
    AVBufferRef *device_ref;
    AVBufferRef *frames_ref;
    CudaFunctions *cu;
    cuda_slot slots[CUDA_SURFACES];
    AVFrame *upload;
};

static void target_free(cuda_target *self)
{
    CUcontext dummy;
    if (self->cu && self->base.context
        && self->cu->cuCtxPushCurrent((CUcontext) self->base.context) == CUDA_SUCCESS) {
        for (int i = 0; i < CUDA_SURFACES; i++)
            if (self->slots[i].base.event)
                self->cu->cuEventDestroy((CUevent) self->slots[i].base.event);
        self->cu->cuCtxPopCurrent(&dummy);
    }
    for (int i = 0; i < CUDA_SURFACES; i++)
        av_frame_free(&self->slots[i].frame);
    av_frame_free(&self->upload);
    av_buffer_unref(&self->frames_ref);
    av_buffer_unref(&self->device_ref);
    cuda_free_functions(&self->cu);
    pthread_mutex_destroy(&self->mutex);
    pthread_cond_destroy(&self->cond);
    free(self);
}

static void target_ref(mlt_cuda_target base)
{
    cuda_target *self = (cuda_target *) base;
    pthread_mutex_lock(&self->mutex);
    self->refs++;
    pthread_mutex_unlock(&self->mutex);
}

static void target_unref(mlt_cuda_target base)
{
    cuda_target *self = (cuda_target *) base;
    pthread_mutex_lock(&self->mutex);
    int refs = --self->refs;
    pthread_mutex_unlock(&self->mutex);
    if (!refs)
        target_free(self);
}

static void surface_release(void *surface)
{
    cuda_slot *slot = surface;
    cuda_target *self = slot->target;

    av_frame_unref(slot->frame); // the pool reuses it once NVENC has let go of it too
    pthread_mutex_lock(&self->mutex);
    slot->busy = 0;
    self->stalled = 0;
    pthread_cond_signal(&self->cond);
    pthread_mutex_unlock(&self->mutex);
    target_unref(&self->base);
}

static mlt_cuda_surface target_acquire(mlt_cuda_target base)
{
    cuda_target *self = (cuda_target *) base;
    cuda_slot *slot = NULL;
    struct timespec deadline;

    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_nsec += CUDA_WAIT_MS * 1000000L;
    deadline.tv_sec += deadline.tv_nsec / 1000000000L;
    deadline.tv_nsec %= 1000000000L;

    pthread_mutex_lock(&self->mutex);
    while (!self->closed) {
        for (int i = 0; !slot && i < CUDA_SURFACES; i++)
            if (!self->slots[i].busy)
                slot = &self->slots[i];
        if (slot || self->stalled)
            break;
        if (pthread_cond_timedwait(&self->cond, &self->mutex, &deadline) == ETIMEDOUT) {
            mlt_log_verbose(NULL, "[avformat cuda] no free surface; using RAM\n");
            self->stalled = 1;
        }
    }
    if (slot) {
        slot->busy = 1;
        self->refs++;
    }
    pthread_mutex_unlock(&self->mutex);

    if (!slot)
        return NULL;
    if (av_hwframe_get_buffer(self->frames_ref, slot->frame, 0) < 0) {
        mlt_log_warning(NULL, "[avformat cuda] failed to allocate a surface\n");
        surface_release(slot);
        return NULL;
    }
    for (int i = 0; i < 2; i++) {
        slot->base.data[i] = (CUdeviceptr) slot->frame->data[i];
        slot->base.pitch[i] = slot->frame->linesize[i];
    }
    return &slot->base;
}

static void *surface_finish(mlt_cuda_surface surface)
{
    cuda_slot *slot = (cuda_slot *) surface;
    cuda_target *self = slot->target;
    CUcontext dummy;
    int ok = self->cu->cuCtxPushCurrent((CUcontext) self->base.context) == CUDA_SUCCESS;
    if (ok) {
        ok = self->cu->cuEventSynchronize((CUevent) surface->event) == CUDA_SUCCESS;
        self->cu->cuCtxPopCurrent(&dummy);
    }
    if (!ok)
        mlt_log_error(NULL, "[avformat cuda] failed to wait for a surface\n");
    return slot->frame;
}

// P010 is yuv420p10 shifted up by 6 bits with the chroma interleaved.
static int surface_download(mlt_cuda_surface surface, uint8_t *image)
{
    AVFrame *source = surface_finish(surface);
    AVFrame *picture = av_frame_alloc();
    int error = !picture;

    if (!error) {
        picture->format = AV_PIX_FMT_P010;
        error = av_hwframe_transfer_data(picture, source, 0) < 0;
    }
    if (!error) {
        int width = source->width;
        int height = source->height;
        uint8_t *planes[4];
        int strides[4];
        mlt_image_format_planes(mlt_image_yuv420p10, width, height, image, planes, strides);
        for (int y = 0; y < height; y++) {
            const uint16_t *in = (uint16_t *) (picture->data[0] + y * picture->linesize[0]);
            uint16_t *out = (uint16_t *) (planes[0] + y * strides[0]);
            for (int x = 0; x < width; x++)
                out[x] = in[x] >> 6;
        }
        for (int y = 0; y < height / 2; y++) {
            const uint16_t *in = (uint16_t *) (picture->data[1] + y * picture->linesize[1]);
            uint16_t *u = (uint16_t *) (planes[1] + y * strides[1]);
            uint16_t *v = (uint16_t *) (planes[2] + y * strides[2]);
            for (int x = 0; x < width / 2; x++) {
                u[x] = in[2 * x] >> 6;
                v[x] = in[2 * x + 1] >> 6;
            }
        }
    }
    av_frame_free(&picture);
    return error;
}

// Some drivers or GPUs may encode from RAM but not from these frames: find out before committing.
static int probe_encoder(const AVCodec *codec, AVBufferRef *frames_ref, int width, int height)
{
    AVCodecContext *probe = avcodec_alloc_context3(codec);
    if (!probe)
        return 0;
    probe->width = width;
    probe->height = height;
    probe->time_base = (AVRational){1, 30};
    probe->pix_fmt = AV_PIX_FMT_CUDA;
    probe->hw_frames_ctx = av_buffer_ref(frames_ref);
    int ok = probe->hw_frames_ctx && avcodec_open2(probe, codec, NULL) >= 0;
    avcodec_free_context(&probe);
    return ok;
}

static cuda_target *target_new(const AVCodec *codec, int width, int height, const char *device)
{
    cuda_target *self = calloc(1, sizeof(*self));
    if (!self)
        return NULL;
    pthread_mutex_init(&self->mutex, NULL);
    pthread_cond_init(&self->cond, NULL);
    self->refs = 1;
    self->base.width = width;
    self->base.height = height;
    self->base.acquire = target_acquire;
    self->base.ref = target_ref;
    self->base.unref = target_unref;

    if (av_hwdevice_ctx_create(&self->device_ref, AV_HWDEVICE_TYPE_CUDA, device, NULL, 0) < 0
        || cuda_load_functions(&self->cu, NULL))
        goto fail;

    AVCUDADeviceContext *hwctx = ((AVHWDeviceContext *) self->device_ref->data)->hwctx;
    CUdevice cuda_device;
    if (self->cu->cuDeviceGet(&cuda_device, atoi(device)) != CUDA_SUCCESS)
        goto fail;
    self->base.context = hwctx->cuda_ctx;
    self->base.device = cuda_device;

    self->frames_ref = av_hwframe_ctx_alloc(self->device_ref);
    if (!self->frames_ref)
        goto fail;
    AVHWFramesContext *frames = (AVHWFramesContext *) self->frames_ref->data;
    frames->format = AV_PIX_FMT_CUDA;
    frames->sw_format = AV_PIX_FMT_P010;
    frames->width = width;
    frames->height = height;
    if (av_hwframe_ctx_init(self->frames_ref) < 0)
        goto fail;

    CUcontext dummy;
    if (self->cu->cuCtxPushCurrent(hwctx->cuda_ctx) != CUDA_SUCCESS)
        goto fail;
    int ok = 1;
    for (int i = 0; ok && i < CUDA_SURFACES; i++) {
        CUevent event = NULL;
        ok = self->cu->cuEventCreate(&event, CU_EVENT_BLOCKING_SYNC) == CUDA_SUCCESS;
        self->slots[i].base.event = event;
    }
    self->cu->cuCtxPopCurrent(&dummy);
    if (!ok)
        goto fail;

    for (int i = 0; i < CUDA_SURFACES; i++) {
        cuda_slot *slot = &self->slots[i];
        slot->target = self;
        slot->base.finish = surface_finish;
        slot->base.download = surface_download;
        slot->base.release = surface_release;
        slot->frame = av_frame_alloc();
        if (!slot->frame)
            goto fail;
    }
    self->upload = av_frame_alloc();
    if (!self->upload || !probe_encoder(codec, self->frames_ref, width, height))
        goto fail;
    return self;

fail:
    target_free(self);
    return NULL;
}

static void destroy_target(void *target)
{
    target_unref(target);
}

void mlt_avformat_cuda_setup(mlt_properties properties, const AVCodec *codec, AVCodecContext *c)
{
    if (!mlt_cuda_encode_enabled())
        return;
    if (mlt_properties_get_data(properties, MLT_CUDA_TARGET, NULL)) {
        // Restarted: drop the previous target.
        mlt_properties_set_int(properties, "video_off", 0);
        mlt_properties_set_data(properties, MLT_CUDA_TARGET, NULL, 0, NULL, NULL);
    }

    // Only nested in another consumer, which is where qglsl can hand the target to movit, and only
    // for what movit can produce: P010 from a frame requested as yuv420p10.
    const char *image_format = mlt_properties_get(properties, "mlt_image_format");
    if (!mlt_properties_get_int(properties, "put_mode") || !codec || !strstr(codec->name, "_nvenc")
        || (codec->id != AV_CODEC_ID_AV1 && codec->id != AV_CODEC_ID_HEVC)
        || c->pix_fmt != AV_PIX_FMT_P010 || !image_format || strcmp(image_format, "yuv420p10")
        || (c->width & 1) || (c->height & 1)) {
        mlt_log_info(NULL,
                     "[avformat cuda] not used: needs av1_nvenc or hevc_nvenc, pix_fmt=p010le and "
                     "mlt_image_format=yuv420p10 under qglsl\n");
        return;
    }

    const char *gpu = mlt_properties_get(properties, "gpu");
    cuda_target *target = target_new(codec, c->width, c->height, gpu && atoi(gpu) > 0 ? gpu : "0");
    if (target) {
        c->hw_frames_ctx = av_buffer_ref(target->frames_ref);
        if (!c->hw_frames_ctx) {
            target_unref(&target->base);
            target = NULL;
        }
    }
    if (!target) {
        mlt_log_warning(NULL, "[avformat cuda] initialisation failed; encoding from RAM\n");
        return;
    }
    c->pix_fmt = AV_PIX_FMT_CUDA;
    target->base.full_range = mlt_image_full_range(mlt_properties_get(properties, "color_range"));
    mlt_properties_set_data(properties, MLT_CUDA_TARGET, target, 0, destroy_target, NULL);
    // The read ahead thread must not ask for the image (that would read it back): encode_video does,
    // for the frames that need it.
    mlt_properties_set_int(properties, "video_off", 1);
    if (!mlt_properties_get(properties, "prefill"))
        mlt_properties_set_int(properties, "prefill", 1);
}

AVFrame *mlt_avformat_cuda_frame(mlt_frame frame)
{
    mlt_properties properties = MLT_FRAME_PROPERTIES(frame);
    const char *type = mlt_properties_get(properties, "mlt_image_private");
    if (mlt_properties_get_int(properties, "format") != mlt_image_private || !type
        || strcmp(type, MLT_CUDA_IMAGE))
        return NULL;
    mlt_cuda_surface surface = mlt_properties_get_data(properties, "image", NULL);
    return surface ? surface->finish(surface) : NULL;
}

AVFrame *mlt_avformat_cuda_upload(mlt_cuda_target base, const AVFrame *picture)
{
    cuda_target *self = (cuda_target *) base;
    av_frame_unref(self->upload);
    if (av_hwframe_get_buffer(self->frames_ref, self->upload, 0) < 0
        || av_hwframe_transfer_data(self->upload, picture, 0) < 0)
        return NULL;
    return self->upload;
}

void mlt_avformat_cuda_close(mlt_cuda_target base)
{
    cuda_target *self = (cuda_target *) base;
    if (!self)
        return;
    pthread_mutex_lock(&self->mutex);
    self->closed = 1;
    pthread_cond_broadcast(&self->cond);
    pthread_mutex_unlock(&self->mutex);
}

#endif // HAVE_FFNVCODEC
