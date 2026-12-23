/*
 * cuda_encode.h -- frames that reach NVENC without passing through RAM (MLT_MOVIT_CUDA_ENCODE=0 turns it off)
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

#ifndef CUDA_ENCODE_H
#define CUDA_ENCODE_H

#include <framework/mlt.h>
#include <framework/mlt_cuda_surface.h>
#include <libavcodec/avcodec.h>

// Before the encoder is opened: if it can take movit's CUDA frames, give it a CUDA hw_frames_ctx
// and publish the target (MLT_CUDA_TARGET). Otherwise leave everything as it is.
void mlt_avformat_cuda_setup(mlt_properties properties, const AVCodec *codec, AVCodecContext *c);

// The CUDA AVFrame of a frame whose image is on the GPU, once movit's copy is done; else NULL.
AVFrame *mlt_avformat_cuda_frame(mlt_frame frame);

// A frame that came through RAM, uploaded for the CUDA encoder. Valid until the next call.
AVFrame *mlt_avformat_cuda_upload(mlt_cuda_target target, const AVFrame *picture);

// No more surfaces: the encoder is going away.
void mlt_avformat_cuda_close(mlt_cuda_target target);

#endif // CUDA_ENCODE_H
