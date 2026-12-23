/*
 * movit_cuda_shaders.h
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

#ifndef MOVIT_CUDA_SHADERS_H
#define MOVIT_CUDA_SHADERS_H

// The final YCbCr 4:4:4 texture (RGBA16 holding 10-bit codes, as render_frame_ycbcr reads it back)
// to P010. The output is bit for bit what the RAM path hands to the encoder, which is
// swscale yuv444p10 -> yuv420p10 (avcolor_space, bilinear + accurate_rnd) -> p010le:
// luma is the code << 6, chroma is [1 3 3 1] in both directions, edges repeated, with swscale's
// 15-bit intermediate (and its clipping of out of range codes).

static const char *const movit_cuda_vertex_shader = R"(#version 150
void main()
{
    gl_Position = vec4(float((gl_VertexID & 1) * 4 - 1), float((gl_VertexID & 2) * 2 - 1), 0.0, 1.0);
}
)";

static const char *const movit_cuda_luma_shader = R"(#version 150
uniform sampler2D src;
out uint luma;
void main()
{
    uint code = uint(texelFetch(src, ivec2(gl_FragCoord.xy), 0).r * 65535.0 + 0.5);
    luma = min(code, 1023u) << 6;
}
)";

static const char *const movit_cuda_chroma_shader = R"(#version 150
uniform sampler2D src;
out uvec2 chroma;
void main()
{
    ivec2 last = textureSize(src, 0) - 1;
    ivec2 corner = ivec2(gl_FragCoord.xy) * 2 - 1;
    uvec2 sum = uvec2(0u);
    for (int j = 0; j < 4; ++j) {
        uvec2 row = uvec2(0u);
        for (int i = 0; i < 4; ++i) {
            vec2 value = texelFetch(src, clamp(corner + ivec2(i, j), ivec2(0), last), 0).gb;
            row += uvec2(value * 65535.0 + 0.5) * ((i == 1 || i == 2) ? 3u : 1u);
        }
        sum += min(row * 4u, uvec2(32767u)) * ((j == 1 || j == 2) ? 3u : 1u);
    }
    chroma = min((sum + 128u) >> 8, uvec2(1023u)) << 6;
}
)";

#endif // MOVIT_CUDA_SHADERS_H
