/*
 * filter_movit_rounded_shadow.cpp -- crop a layer to a rounded rectangle and draw its shadow, on the GPU
 * Copyright (C) 2026 Daniel Illescas Romero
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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <framework/mlt.h>
#include <string>
#include <vector>

#include "filter_glsl_manager.h"
#include <effect.h>
#include <effect_util.h>
#include <util.h>

using namespace movit;

namespace {

// Signed distance from (px, py) to the edge of a rounded rectangle (negative inside).
float rounded_rect_distance(
    float px, float py, float cx, float cy, float half_w, float half_h, float radius)
{
    const float qx = std::fabs(px - cx) - half_w + radius;
    const float qy = std::fabs(py - cy) - half_h + radius;
    const float ox = std::max(qx, 0.f), oy = std::max(qy, 0.f);
    const float outside = ox > 0.f && oy > 0.f ? std::sqrt(ox * ox + oy * oy) : ox + oy;
    return outside + std::min(std::max(qx, qy), 0.f) - radius;
}

// One step of Qt's exponential blur (qt_blurinner_alphaOnly<12, 10>, qimageeffects.cpp).
inline void blur_step(uint8_t &pixel, int &z, int alpha)
{
    z += alpha * ((int(pixel) << 10) - (z >> 12));
    pixel = uint8_t(z >> 22);
}

// Qt's expblur() on a plane: every row forwards and backwards, then every column.
void exponential_blur(std::vector<uint8_t> &plane, int w, int h, double radius)
{
    const int alpha = radius <= 1e-5 ? (1 << 12) - 1
                                     : int(std::lround(
                                         (1 << 12) * (1.0 - std::pow(2.0 / 255.0, 1.0 / radius))));
    for (int y = 0; y < h; ++y) {
        uint8_t *row = &plane[size_t(y) * w];
        int z = 0;
        for (int x = 0; x < w; ++x)
            blur_step(row[x], z, alpha);
        for (int x = w - 2; x >= 0; --x)
            blur_step(row[x], z, alpha);
    }
    std::vector<int> z(w, 0);
    for (int y = 0; y < h; ++y) {
        uint8_t *row = &plane[size_t(y) * w];
        for (int x = 0; x < w; ++x)
            blur_step(row[x], z[x], alpha);
    }
    for (int y = h - 2; y >= 0; --y) {
        uint8_t *row = &plane[size_t(y) * w];
        for (int x = 0; x < w; ++x)
            blur_step(row[x], z[x], alpha);
    }
}

// Crops its input to a rounded rectangle and puts the rectangle's blurred shadow under it. The crop is computed per
// pixel. The shadow is a single-channel texture, drawn on the CPU with the blur of the qt dropshadow filter (so both
// look the same) and uploaded only when the geometry changes.
class RoundedShadowEffect : public Effect
{
public:
    RoundedShadowEffect()
    {
        register_vec4("rect", m_rect);
        register_float("radius", &m_radius);
        register_vec4("shadow_color", m_shadow_color);
        register_float("blur", &m_blur);
        register_float("offset_x", &m_offset_x);
        register_float("offset_y", &m_offset_y);
        register_uniform_vec2("size", m_uniform_size);
        register_uniform_vec2("center", m_uniform_center);
        register_uniform_vec2("half_size", m_uniform_half_size);
        register_uniform_float("corner", &m_uniform_corner);
        register_uniform_vec2("shadow_origin", m_uniform_shadow_origin);
        register_uniform_vec2("shadow_scale", m_uniform_shadow_scale);
        register_uniform_sampler2d("shadow_tex", &m_uniform_shadow_tex);
        glGenTextures(1, &m_texture);
    }

    ~RoundedShadowEffect() { glDeleteTextures(1, &m_texture); }

    std::string effect_type_id() const override { return "MltRoundedShadowEffect"; }
    AlphaHandling alpha_handling() const override { return INPUT_AND_OUTPUT_PREMULTIPLIED_ALPHA; }
    bool strong_one_to_one_sampling() const override { return true; }

    void inform_input_size(unsigned, unsigned width, unsigned height) override
    {
        m_width = width;
        m_height = height;
    }

    std::string output_fragment_shader() override
    {
        return R"(
vec4 FUNCNAME(vec2 tc) {
	// Pixel position from the top left; movit's origin is the bottom left.
	vec2 p = vec2(tc.x, 1.0 - tc.y) * PREFIX(size);

	vec2 q = abs(p - PREFIX(center)) - PREFIX(half_size) + vec2(PREFIX(corner));
	float d = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - PREFIX(corner);
	vec4 layer = INPUT(tc) * clamp(0.5 - d, 0.0, 1.0);
	// The Qt filters worked on 8-bit RGBA, so out-of-range colours were clipped; keep the same colours.
	layer.rgb = clamp(layer.rgb, vec3(0.0), vec3(layer.a));

	vec2 s = (p - PREFIX(shadow_origin)) * PREFIX(shadow_scale);
	vec2 inside = step(vec2(0.0), s) * step(s, vec2(1.0));
	float shadow = tex2D(PREFIX(shadow_tex), s).x * inside.x * inside.y * PREFIX(shadow_color).a;

	return layer + vec4(PREFIX(shadow_color).rgb, 1.0) * (shadow * (1.0 - layer.a));
}
)";
    }

    void set_gl_state(GLuint program, const std::string &prefix, unsigned *sampler_num) override
    {
        Effect::set_gl_state(program, prefix, sampler_num);

        glActiveTexture(GL_TEXTURE0 + *sampler_num);
        check_error();
        glBindTexture(GL_TEXTURE_2D, m_texture);
        check_error();
        const std::vector<float> key = {float(m_width),
                                        float(m_height),
                                        m_rect[0],
                                        m_rect[1],
                                        m_rect[2],
                                        m_rect[3],
                                        corner(),
                                        m_blur,
                                        m_offset_x,
                                        m_offset_y,
                                        m_shadow_color[3] > 0.f ? 1.f : 0.f};
        if (key != m_key) {
            update_shadow();
            m_key = key;
        }
        m_uniform_shadow_tex = *sampler_num;
        ++*sampler_num;

        m_uniform_size[0] = m_width;
        m_uniform_size[1] = m_height;
        m_uniform_half_size[0] = 0.5f * m_rect[2];
        m_uniform_half_size[1] = 0.5f * m_rect[3];
        m_uniform_center[0] = m_rect[0] + m_uniform_half_size[0];
        m_uniform_center[1] = m_rect[1] + m_uniform_half_size[1];
        m_uniform_corner = corner();
    }

private:
    float corner() const
    {
        return std::max(0.f, std::min(m_radius, 0.5f * std::min(m_rect[2], m_rect[3])));
    }

    // Draw the shadow of the rectangle into m_texture (bound by the caller).
    void update_shadow()
    {
        std::vector<uint8_t> plane(1, 0);
        int w = 1, h = 1, scale = 1;
        float x0 = 0.f, y0 = 0.f;

        if (m_shadow_color[3] > 0.f && m_rect[2] > 0.f && m_rect[3] > 0.f) {
            // The part of the frame the shadow can reach, as in the qt dropshadow filter.
            const int margin = 64 + int(std::ceil(4.f * m_blur))
                               + int(std::ceil(std::fabs(m_offset_x)))
                               + int(std::ceil(std::fabs(m_offset_y)));
            const int left = std::max(0, (int(std::floor(m_rect[0])) - margin) & ~15);
            const int top = std::max(0, (int(std::floor(m_rect[1])) - margin) & ~15);
            const int right = std::min(int(m_width),
                                       (int(std::ceil(m_rect[0] + m_rect[2])) + margin + 15) & ~15);
            const int bottom = std::min(int(m_height),
                                        (int(std::ceil(m_rect[1] + m_rect[3])) + margin + 15) & ~15);
            // Qt blurs at half size from radius 4 up.
            scale = m_blur >= 4.f ? 2 : 1;
            if (right - left >= scale && bottom - top >= scale) {
                w = (right - left) / scale;
                h = (bottom - top) / scale;
                x0 = left;
                y0 = top;
                draw_rect(plane, w, h, scale, x0, y0);
                exponential_blur(plane, w, h, m_blur / scale);
            }
        }

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        check_error();
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, w, h, 0, GL_RED, GL_UNSIGNED_BYTE, plane.data());
        check_error();
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

        m_uniform_shadow_origin[0] = x0;
        m_uniform_shadow_origin[1] = y0;
        m_uniform_shadow_scale[0] = 1.f / (w * scale);
        m_uniform_shadow_scale[1] = 1.f / (h * scale);
    }

    // The offset rectangle's coverage, averaged over scale x scale pixels.
    void draw_rect(std::vector<uint8_t> &plane, int w, int h, int scale, float x0, float y0) const
    {
        plane.assign(size_t(w) * h, 0);
        const float half_w = 0.5f * m_rect[2], half_h = 0.5f * m_rect[3];
        const float cx = m_rect[0] + half_w + m_offset_x, cy = m_rect[1] + half_h + m_offset_y;
        const float r = corner();
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float sum = 0.f;
                for (int j = 0; j < scale; ++j)
                    for (int i = 0; i < scale; ++i) {
                        const float d = rounded_rect_distance(x0 + x * scale + i + 0.5f,
                                                              y0 + y * scale + j + 0.5f,
                                                              cx,
                                                              cy,
                                                              half_w,
                                                              half_h,
                                                              r);
                        sum += std::max(0.f, std::min(1.f, 0.5f - d));
                    }
                plane[size_t(y) * w + x] = uint8_t(std::lround(255.f * sum / (scale * scale)));
            }
        }
    }

    unsigned m_width = 1, m_height = 1;
    float m_rect[4] = {0.f, 0.f, 0.f, 0.f};
    float m_radius = 0.f;
    float m_shadow_color[4] = {0.f, 0.f, 0.f, 0.f};
    float m_blur = 0.f, m_offset_x = 0.f, m_offset_y = 0.f;

    float m_uniform_size[2], m_uniform_center[2], m_uniform_half_size[2], m_uniform_corner;
    float m_uniform_shadow_origin[2], m_uniform_shadow_scale[2];
    GLint m_uniform_shadow_tex;
    GLuint m_texture = 0;
    std::vector<float> m_key;
};

// The curve that movit.convert reads RGB images with, so that the shadow has the colour that a picture would have.
double to_linear(int value, bool hlg)
{
    const double v = value / 255.0;
    if (hlg) // ITU-R BT.2100, the inverse of the HLG OETF
        return v <= 0.5 ? v * v / 3.0
                        : (std::exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12.0;
    return v < 0.081 ? v / 4.5 : std::pow((v + 0.099) / 1.099, 1.0 / 0.45);
}

} // namespace

static int get_image(mlt_frame frame,
                     uint8_t **image,
                     mlt_image_format *format,
                     int *width,
                     int *height,
                     int writable)
{
    mlt_filter filter = (mlt_filter) mlt_frame_pop_service(frame);
    mlt_properties properties = MLT_FILTER_PROPERTIES(filter);
    mlt_profile profile = mlt_service_profile(MLT_FILTER_SERVICE(filter));

    int error = GlslManager::get_movit_image(frame, image, format, width, height, writable);
    if (error)
        return error;
    if (*width < 1 || *height < 1) {
        mlt_log_error(MLT_FILTER_SERVICE(filter),
                      "Invalid size for get_image: %dx%d",
                      *width,
                      *height);
        return error;
    }

    GlslManager::get_instance()->lock_service(frame);
    mlt_position position = mlt_filter_get_position(filter, frame);
    mlt_position length = mlt_filter_get_length2(filter, frame);
    double scale_x = mlt_profile_scale_width(profile, *width);
    double scale_y = mlt_profile_scale_height(profile, *height);

    // Same parameters as qtcrop: the radius is a fraction of half the rectangle's shorter side.
    mlt_rect rect = mlt_properties_anim_get_rect(properties, "rect", position, length);
    const char *s = mlt_properties_get(properties, "rect");
    const bool percent = s && strchr(s, '%');
    rect.x *= percent ? *width : scale_x;
    rect.w *= percent ? *width : scale_x;
    rect.y *= percent ? *height : scale_y;
    rect.h *= percent ? *height : scale_y;
    const double radius = mlt_properties_anim_get_double(properties, "radius", position, length)
                          * 0.5 * std::min(rect.w, rect.h);

    // Same parameters as dropshadow.
    const bool hlg = GlslManager::is_hlg_output(MLT_FRAME_PROPERTIES(frame));
    const mlt_color color
        = mlt_properties_anim_get_color(properties, "shadow_color", position, length);
    const double blur
        = mlt_properties_anim_get_double(properties, "shadow_radius", position, length);
    const double x = mlt_properties_anim_get_double(properties, "shadow_x", position, length);
    const double y = mlt_properties_anim_get_double(properties, "shadow_y", position, length);

    mlt_properties_set_double(properties, "_movit.parms.vec4.rect[0]", rect.x);
    mlt_properties_set_double(properties, "_movit.parms.vec4.rect[1]", rect.y);
    mlt_properties_set_double(properties, "_movit.parms.vec4.rect[2]", rect.w);
    mlt_properties_set_double(properties, "_movit.parms.vec4.rect[3]", rect.h);
    mlt_properties_set_double(properties, "_movit.parms.float.radius", radius);
    mlt_properties_set_double(properties,
                              "_movit.parms.vec4.shadow_color[0]",
                              to_linear(color.r, hlg));
    mlt_properties_set_double(properties,
                              "_movit.parms.vec4.shadow_color[1]",
                              to_linear(color.g, hlg));
    mlt_properties_set_double(properties,
                              "_movit.parms.vec4.shadow_color[2]",
                              to_linear(color.b, hlg));
    mlt_properties_set_double(properties, "_movit.parms.vec4.shadow_color[3]", color.a / 255.0);
    mlt_properties_set_double(properties, "_movit.parms.float.blur", std::max(0.0, blur * scale_x));
    mlt_properties_set_double(properties, "_movit.parms.float.offset_x", x * scale_x);
    mlt_properties_set_double(properties, "_movit.parms.float.offset_y", y * scale_y);
    GlslManager::get_instance()->unlock_service(frame);

    GlslManager::set_effect_input(MLT_FILTER_SERVICE(filter), frame, (mlt_service) *image);
    GlslManager::set_effect(MLT_FILTER_SERVICE(filter), frame, new RoundedShadowEffect);
    *image = (uint8_t *) MLT_FILTER_SERVICE(filter);
    return error;
}

static mlt_frame process(mlt_filter filter, mlt_frame frame)
{
    mlt_frame_push_service(frame, filter);
    mlt_frame_push_get_image(frame, get_image);
    return frame;
}

extern "C" mlt_filter filter_movit_rounded_shadow_init(mlt_profile profile,
                                                       mlt_service_type type,
                                                       const char *id,
                                                       char *arg)
{
    mlt_filter filter = NULL;
    GlslManager *glsl = GlslManager::get_instance();

    if (glsl && (filter = mlt_filter_new())) {
        mlt_properties properties = MLT_FILTER_PROPERTIES(filter);
        glsl->add_ref(properties);
        mlt_properties_set_string(properties, "rect", arg ? arg : "0%/0%:100%x100%");
        mlt_properties_set_double(properties, "radius", 0.0);
        mlt_properties_set_string(properties, "shadow_color", "#00000000");
        mlt_properties_set_double(properties, "shadow_radius", 0.0);
        mlt_properties_set_double(properties, "shadow_x", 0.0);
        mlt_properties_set_double(properties, "shadow_y", 0.0);
        filter->process = process;
    }
    return filter;
}
