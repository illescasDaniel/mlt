/*
 * mlt_movit_input.cpp
 * Copyright (C) 2013-2026 Meltytech, LLC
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

#include "mlt_movit_input.h"

extern "C" {
#include <framework/mlt_log.h>
#include <framework/mlt_still_private.h>
}

#include <chrono>
#include <list>
#include <mutex>

using namespace movit;

// MLT_STILL_UPLOAD_ONCE: textures of still images, kept from one frame to the next and
// shared by all inputs of all chains. FlatInput is only lent them (set_texture_num), so
// it never releases them: they are created and deleted here, on the OpenGL thread.
namespace {

struct StillTexture
{
    int64_t tag;
    unsigned width, height;
    mlt_image_format format;
    bool mipmaps;
    GLuint num;
    size_t bytes;
    int pins; // inputs that hold it now
    std::chrono::steady_clock::time_point used;
};

std::mutex still_mutex;
std::list<StillTexture> still_textures; // most recently used first
size_t still_bytes = 0;

// MLT_STILL_UPLOAD_ONCE_MB limits the video memory used (default 256).
size_t still_limit()
{
    static const size_t limit = [] {
        const char *value = getenv("MLT_STILL_UPLOAD_ONCE_MB");
        long mb = value ? atol(value) : 0;
        return size_t(mb > 0 ? mb : 256) << 20;
    }();
    return limit;
}

// Video memory is scarce: drop what has not been shown for a while. still_mutex is held.
void trim_idle_stills(std::chrono::steady_clock::time_point now)
{
    for (auto it = still_textures.begin(); it != still_textures.end();) {
        if (it->pins == 0 && now - it->used > std::chrono::seconds(2)) {
            glDeleteTextures(1, &it->num);
            still_bytes -= it->bytes;
            it = still_textures.erase(it);
        } else {
            ++it;
        }
    }
}

// The same upload as FlatInput::set_gl_state(). Returns 0 on failure.
GLuint upload_still(const StillTexture &still, const unsigned char *data)
{
    GLenum format = still.format == mlt_image_rgb ? GL_RGB : GL_RGBA;
    GLint internal_format = still.format == mlt_image_rgb ? GL_RGB8 : GL_RGBA8;
    while (glGetError() != GL_NO_ERROR) {
    }
    GLuint num = 0;
    glGenTextures(1, &num);
    if (!num)
        return 0;
    glBindTexture(GL_TEXTURE_2D, num);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, still.width);
    glTexImage2D(GL_TEXTURE_2D,
                 0,
                 internal_format,
                 still.width,
                 still.height,
                 0,
                 format,
                 GL_UNSIGNED_BYTE,
                 data);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    if (still.mipmaps)
        glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D,
                    GL_TEXTURE_MIN_FILTER,
                    still.mipmaps ? GL_LINEAR_MIPMAP_NEAREST : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    if (glGetError() != GL_NO_ERROR) {
        glDeleteTextures(1, &num);
        return 0;
    }
    return num;
}

// Find or create the texture and pin it. Returns 0 if it can not be kept.
GLuint pin_still(StillTexture still, const unsigned char *data)
{
    std::lock_guard<std::mutex> guard(still_mutex);
    for (auto it = still_textures.begin(); it != still_textures.end(); ++it) {
        if (it->tag == still.tag && it->width == still.width && it->height == still.height
            && it->format == still.format && it->mipmaps == still.mipmaps) {
            ++it->pins;
            it->used = std::chrono::steady_clock::now();
            still_textures.splice(still_textures.begin(), still_textures, it);
            return it->num;
        }
    }
    still.bytes = size_t(still.width) * still.height * 4;
    if (still.mipmaps)
        still.bytes += still.bytes / 3;
    if (still.bytes > still_limit())
        return 0;
    // Make room, least recently used first.
    for (auto it = still_textures.end();
         still_bytes + still.bytes > still_limit() && it != still_textures.begin();) {
        --it;
        if (it->pins > 0)
            continue;
        glDeleteTextures(1, &it->num);
        still_bytes -= it->bytes;
        it = still_textures.erase(it);
    }
    if (still_bytes + still.bytes > still_limit())
        return 0;
    still.num = upload_still(still, data);
    if (!still.num)
        return 0;
    still.pins = 1;
    still.used = std::chrono::steady_clock::now();
    still_textures.push_front(still);
    still_bytes += still.bytes;
    return still.num;
}

void unpin_still(GLuint num)
{
    std::lock_guard<std::mutex> guard(still_mutex);
    for (auto &still : still_textures) {
        if (still.num == num && still.pins > 0) {
            --still.pins;
            break;
        }
    }
}

// Records what the EffectChain decides about the input, which FlatInput does not expose.
class StillFlatInput : public FlatInput
{
public:
    using FlatInput::FlatInput;

    bool set_int(const std::string &key, int value) override
    {
        if (key == "needs_mipmaps") {
            finalized = true;
            mipmaps = value;
        } else if (key == "output_linear_gamma") {
            linear_gamma = value;
        }
        return FlatInput::set_int(key, value);
    }

    bool finalized = false;
    bool mipmaps = false;
    bool linear_gamma = false;
};

} // namespace

void MltInput::release_still_textures()
{
    std::lock_guard<std::mutex> guard(still_mutex);
    for (auto &still : still_textures)
        glDeleteTextures(1, &still.num);
    still_textures.clear();
    still_bytes = 0;
}

MltInput::MltInput(mlt_image_format format)
    : m_still_texture(0)
    , m_format(format)
    , m_gl_type(GL_UNSIGNED_BYTE)
    , m_width(0)
    , m_height(0)
    , input(0)
    , isRGB(true)
{}

MltInput::~MltInput()
{
    // No OpenGL here: this may run without a context. The texture stays cached.
    if (m_still_texture)
        unpin_still(m_still_texture);
}

bool MltInput::attach_still(const unsigned char *data, int64_t still_tag)
{
    if (!mlt_still_upload_once() || !isRGB || !data)
        return false;
    StillFlatInput *flat = static_cast<StillFlatInput *>(input);
    // Before finalize() it is not known yet whether mipmaps are needed.
    if (!flat->finalized || flat->linear_gamma)
        return false;
    StillTexture still = {still_tag, m_width, m_height, m_format, flat->mipmaps, 0, 0, 0, {}};
    m_still_texture = pin_still(still, data);
    if (!m_still_texture)
        return false;
    flat->set_texture_num(m_still_texture);
    return true;
}

void MltInput::detach_still()
{
    if (m_still_texture) {
        static_cast<FlatInput *>(input)->set_texture_num(0);
        unpin_still(m_still_texture);
        m_still_texture = 0;
    }
}

void MltInput::useFlatInput(MovitPixelFormat pix_fmt,
                            unsigned width,
                            unsigned height,
                            Colorspace color_space,
                            GammaCurve gamma_curve)
{
    // In case someone didn't think properly and passed -1 to an unsigned
    if (int(width) < 1 || int(height) < 1) {
        mlt_log_error(NULL, "Invalid size %dx%d\n", width, height);
        return;
    }

    if (!input) {
        m_width = width;
        m_height = height;
        ImageFormat image_format;
        image_format.color_space = color_space;
        image_format.gamma_curve = gamma_curve;
        m_colors = std::to_string(color_space) + "," + std::to_string(gamma_curve);
        m_gl_type = m_format == mlt_image_rgba64 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE;
        if (mlt_still_upload_once())
            input = new StillFlatInput(image_format, pix_fmt, m_gl_type, width, height);
        else
            input = new FlatInput(image_format, pix_fmt, m_gl_type, width, height);
    }
}

void MltInput::useYCbCrInput(const ImageFormat &image_format,
                             const YCbCrFormat &ycbcr_format,
                             unsigned width,
                             unsigned height)
{
    // In case someone didn't think properly and passed -1 to an unsigned
    if (int(width) < 1 || int(height) < 1) {
        mlt_log_error(NULL, "Invalid size %dx%d\n", width, height);
        return;
    }

    if (!input) {
        m_width = width;
        m_height = height;
        m_colors = std::to_string(image_format.color_space) + ","
                   + std::to_string(image_format.gamma_curve) + ","
                   + std::to_string(ycbcr_format.luma_coefficients)
                   + (ycbcr_format.full_range ? ",full" : "");
        input = new YCbCrInput(image_format,
                               ycbcr_format,
                               width,
                               height,
                               YCBCR_INPUT_PLANAR,
                               ycbcr_format.num_levels == 1024 ? GL_UNSIGNED_SHORT
                                                               : GL_UNSIGNED_BYTE);
        isRGB = false;
        m_ycbcr_format = ycbcr_format;
    }
}

void MltInput::set_pixel_data(const unsigned char *data, int64_t still_tag)
{
    if (!input) {
        mlt_log_error(NULL, "No input for set_pixel_data");
        return;
    }

    // In case someone didn't think properly and passed -1 to an unsigned
    if (int(m_width) < 1 || int(m_height) < 1) {
        mlt_log_error(NULL, "Invalid size %dx%d\n", m_width, m_height);
        return;
    }

    detach_still();
    if (still_tag && attach_still(data, still_tag))
        return;

    if (isRGB) {
        FlatInput *flat = (FlatInput *) input;
        if (m_gl_type == GL_UNSIGNED_SHORT)
            flat->set_pixel_data(reinterpret_cast<const unsigned short *>(data));
        else
            flat->set_pixel_data(data);
    } else if (m_ycbcr_format.num_levels == 1024) {
        YCbCrInput *ycbcr = (YCbCrInput *) input;
        auto p = reinterpret_cast<const uint16_t *>(data);
        ycbcr->set_pixel_data(0, p);
        ycbcr->set_pixel_data(1, &p[m_width * m_height]);
        ycbcr->set_pixel_data(2,
                              &p[m_width * m_height
                                 + (m_width / m_ycbcr_format.chroma_subsampling_x * m_height
                                    / m_ycbcr_format.chroma_subsampling_y)]);
    } else {
        YCbCrInput *ycbcr = (YCbCrInput *) input;
        ycbcr->set_pixel_data(0, data);
        ycbcr->set_pixel_data(1, &data[m_width * m_height]);
        ycbcr->set_pixel_data(2,
                              &data[m_width * m_height
                                    + (m_width / m_ycbcr_format.chroma_subsampling_x * m_height
                                       / m_ycbcr_format.chroma_subsampling_y)]);
    }
}

void MltInput::invalidate_pixel_data()
{
    if (!input) {
        mlt_log_error(NULL, "Invalidate called without input\n");
        return;
    }

    detach_still();
    // Called for every input after every render, on the OpenGL thread.
    if (mlt_still_upload_once()) {
        std::lock_guard<std::mutex> guard(still_mutex);
        trim_idle_stills(std::chrono::steady_clock::now());
    }

    if (isRGB) {
        FlatInput *flat = (FlatInput *) input;
        flat->invalidate_pixel_data();
    } else {
        YCbCrInput *ycbcr = (YCbCrInput *) input;
        ycbcr->invalidate_pixel_data();
    }
}
