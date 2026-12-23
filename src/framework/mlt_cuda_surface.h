/**
 * \file mlt_cuda_surface.h
 * \brief frames that stay on the GPU between movit and NVENC (MLT_MOVIT_CUDA_ENCODE=0 turns it off)
 *
 * The avformat consumer creates a target (a CUDA context and a small pool of P010 surfaces) and
 * publishes it as its MLT_CUDA_TARGET data property. consumer_qglsl hands it to movit, which
 * renders the final frame straight into a surface. Such a frame has format mlt_image_private, its
 * "mlt_image_private" property is MLT_CUDA_IMAGE, and its "image" data is the mlt_cuda_surface.
 * movit.convert reads it back if anyone asks for pixels. The modules share only these structs, so
 * none of them needs another's libraries.
 *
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

#ifndef MLT_CUDA_SURFACE_H
#define MLT_CUDA_SURFACE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MLT_CUDA_IMAGE "cuda.p010"             // the frame's "mlt_image_private"
#define MLT_CUDA_TARGET "_movit_cuda_target"   // data property: mlt_cuda_target
#define MLT_CUDA_SURFACE "_movit_cuda_surface" // data property of the frame that owns a surface

typedef struct mlt_cuda_surface_s *mlt_cuda_surface;
typedef struct mlt_cuda_target_s *mlt_cuda_target;

struct mlt_cuda_surface_s
{
    unsigned long long data[2]; // CUdeviceptr: the Y plane and the interleaved CbCr plane
    int pitch[2];
    void *event;                       // CUevent: the writer records it after filling the planes
    void *(*finish)(mlt_cuda_surface); // wait for the writer; returns the AVFrame
    int (*download)(mlt_cuda_surface, uint8_t *image); // to mlt_image_yuv420p10; 0 on success
    void (*release)(void *surface);
};

struct mlt_cuda_target_s
{
    int width, height, full_range;
    void *context;                                // CUcontext
    int device;                                   // CUdevice
    mlt_cuda_surface (*acquire)(mlt_cuda_target); // may wait; NULL: use the RAM path
    void (*ref)(mlt_cuda_target);
    void (*unref)(mlt_cuda_target);
};

static inline int mlt_cuda_encode_enabled(void)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *value = getenv("MLT_MOVIT_CUDA_ENCODE");
        enabled = !value || strcmp(value, "0");
    }
    return enabled;
}

#endif // MLT_CUDA_SURFACE_H
