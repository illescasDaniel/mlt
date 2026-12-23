/*
 * movit_cuda.h
 * Copyright (C) 2026 Meltytech, LLC
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
 */

#ifndef MOVIT_CUDA_H
#define MOVIT_CUDA_H

#include <framework/mlt.h>

class GlslManager;
namespace movit {
class EffectChain;
}

// GL thread. Render the chain into a CUDA surface of the encoder's target, if there is one.
// Returns false, leaving the frame alone, when the caller must read the frame back as usual.
bool movit_cuda_render(GlslManager *glsl,
                       movit::EffectChain *chain,
                       mlt_frame frame,
                       int width,
                       int height,
                       uint8_t **image);

// GL thread, context current.
void movit_cuda_close();

// Any thread: replace a frame's CUDA surface image by yuv420p10 in RAM. Returns 0 on success.
bool movit_cuda_is_surface(mlt_frame frame);
int movit_cuda_read_back(mlt_frame frame, uint8_t **image, mlt_image_format *format);

#endif // MOVIT_CUDA_H
