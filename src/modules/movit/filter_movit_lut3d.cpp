/*
 * filter_movit_lut3d.cpp -- apply a 3D colour table (.cube) on the GPU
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
#include <cctype>
#include <cmath>
#include <framework/mlt.h>
#include <fstream>
#include <locale>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "filter_glsl_manager.h"
#include <Eigen/LU>
#include <colorspace_conversion_effect.h>
#include <effect.h>
#include <util.h>

using namespace movit;

namespace {

// A table of size^3 colours; red changes fastest, as in the file.
struct Lut
{
    int size = 0;
    float domain_min[3] = {0.f, 0.f, 0.f};
    float domain_max[3] = {1.f, 1.f, 1.f};
    std::vector<float> data;
};

// 129 points take 25 MB of graphics memory; the common sizes are 17, 33 and 65.
const int MAX_SIZE = 129;

// Reads a .cube file. Returns nothing and says why in `why` if it is not a 3D table.
std::shared_ptr<Lut> read_cube(const char *path, std::string &why)
{
    std::ifstream file(path);
    if (!file) {
        why = "the file can't be read";
        return nullptr;
    }
    auto lut = std::make_shared<Lut>();
    size_t wanted = 0;
    std::string line;
    for (int number = 1; std::getline(file, line); ++number) {
        // A table never has long lines: stop before a binary file fills the memory.
        if (line.size() > 1024) {
            why = "line " + std::to_string(number) + " is too long";
            return nullptr;
        }
        if (number == 1 && line.compare(0, 3, "\xEF\xBB\xBF") == 0)
            line.erase(0, 3); // some editors save it like that
        std::istringstream words(line);
        words.imbue(std::locale::classic());
        std::string key;
        if (!(words >> key) || key[0] == '#' || key == "TITLE")
            continue;
        const bool domain = key == "DOMAIN_MIN" || key == "DOMAIN_MAX";
        if (key == "LUT_3D_SIZE") {
            if (wanted || !(words >> lut->size) || lut->size < 2 || lut->size > MAX_SIZE) {
                why = "LUT_3D_SIZE has to be there once, from 2 to " + std::to_string(MAX_SIZE);
                return nullptr;
            }
            wanted = size_t(lut->size) * lut->size * lut->size * 3;
            lut->data.reserve(wanted);
            continue;
        }
        if (key == "LUT_3D_INPUT_RANGE") { // DaVinci Resolve's word for the domain
            float low, high;
            if (!(words >> low >> high) || !std::isfinite(low) || !std::isfinite(high)) {
                why = "line " + std::to_string(number) + ": expected two numbers";
                return nullptr;
            }
            std::fill_n(lut->domain_min, 3, low);
            std::fill_n(lut->domain_max, 3, high);
            continue;
        }
        if (key.compare(0, 7, "LUT_1D_") == 0) {
            why = "line " + std::to_string(number) + ": only 3D tables are supported, and this has "
                  + key.substr(0, 40);
            return nullptr;
        }
        if (!domain && std::isalpha((unsigned char) key[0]))
            continue; // a word of some program; a colour that isn't a number is missed at the end
        if (!domain) {
            words.clear();
            words.seekg(0);
        }
        float v[3];
        if (!(words >> v[0] >> v[1] >> v[2]) || !std::isfinite(v[0]) || !std::isfinite(v[1])
            || !std::isfinite(v[2])) {
            why = "line " + std::to_string(number) + ": expected three numbers";
            return nullptr;
        }
        if (domain) {
            std::copy(v, v + 3, key == "DOMAIN_MIN" ? lut->domain_min : lut->domain_max);
        } else if (!wanted || lut->data.size() == wanted) {
            why = wanted ? "more colours than LUT_3D_SIZE says" : "colours before LUT_3D_SIZE";
            return nullptr;
        } else {
            lut->data.insert(lut->data.end(), v, v + 3);
        }
    }
    if (!wanted || lut->data.size() != wanted) {
        why = wanted ? "fewer colours than LUT_3D_SIZE says" : "no LUT_3D_SIZE";
        return nullptr;
    }
    for (int i = 0; i < 3; ++i) {
        if (!(lut->domain_max[i] > lut->domain_min[i])) {
            why = "DOMAIN_MAX is not above DOMAIN_MIN";
            return nullptr;
        }
    }
    return lut;
}

// R'G'B' to Y'CbCr, all of them from 0 to 1 and -0.5 to 0.5.
Eigen::Matrix3d to_ycbcr(double kr, double kb)
{
    const double kg = 1.0 - kr - kb;
    Eigen::Matrix3d m;
    m << kr, kg, kb,                                             //
        -kr / (2.0 * (1.0 - kb)), -kg / (2.0 * (1.0 - kb)), 0.5, //
        0.5, -kg / (2.0 * (1.0 - kr)), -kb / (2.0 * (1.0 - kr));
    return m;
}

// Looks up the video signal, the encoded R'G'B' of the video that is made, in the table, with tetrahedral interpolation.
//
// movit works in linear light with sRGB primaries, so the shader goes to the signal and back, with two things to know:
//
// - HLG: movit's gamma effects have the HLG curve, but they register uniform_c for its upper half (clog) too. So all of it is
//   the polynomial of the lower half, which is a fit of Rec. 709. Going in and out undo each other, so that only shows where
//   something works in between, like here. The same polynomials are used here, or black would not stay black.
//   At 0 and below, movit's effects give 0, and so do these.
// - Y'CbCr: movit.convert reads and writes BT.2020 with the matrix of Rec. 709. That cancels out for everything that only
//   passes through, but the R'G'B' in between is not the one other programs see, and the table expects that one. The
//   primaries that it writes are those of the frame, also when the video has others.
//
// Should either be corrected in movit or movit.convert, it has to change here too: validate/lut3d.py in melty shows it.
class Lut3dEffect : public Effect
{
public:
    Lut3dEffect(std::shared_ptr<Lut> lut,
                Colorspace primaries,
                const Eigen::Matrix3d &to_signal,
                bool hlg)
        : m_lut(lut)
        , m_hlg(hlg)
    {
        register_float("strength", &m_strength);
        register_uniform_sampler2d("lut", &m_uniform_lut);
        register_uniform_float("amount", &m_uniform_amount);
        register_uniform_vec3("domain_min", m_uniform_domain_min);
        register_uniform_vec3("domain_scale", m_uniform_domain_scale);
        register_uniform_mat3("to_primaries", &m_to_primaries);
        register_uniform_mat3("from_primaries", &m_from_primaries);
        register_uniform_mat3("to_signal", &m_to_signal);
        register_uniform_mat3("from_signal", &m_from_signal);
        m_to_signal = to_signal;
        m_to_primaries = Eigen::Matrix3d::Identity();
        if (primaries != COLORSPACE_sRGB)
            m_to_primaries = ColorspaceConversionEffect::get_xyz_matrix(primaries).inverse()
                             * ColorspaceConversionEffect::get_xyz_matrix(COLORSPACE_sRGB);
        m_from_primaries = m_to_primaries.inverse();
        m_from_signal = m_to_signal.inverse();
        for (int i = 0; i < 3; ++i) {
            m_uniform_domain_min[i] = m_lut->domain_min[i];
            m_uniform_domain_scale[i] = (m_lut->size - 1)
                                        / (m_lut->domain_max[i] - m_lut->domain_min[i]);
        }
    }

    ~Lut3dEffect()
    {
        if (m_texture)
            glDeleteTextures(1, &m_texture);
    }

    std::string effect_type_id() const override { return "MltLut3dEffect"; }
    AlphaHandling alpha_handling() const override { return INPUT_PREMULTIPLIED_ALPHA_KEEP_BLANK; }
    bool strong_one_to_one_sampling() const override { return true; }

    std::string output_fragment_shader() override
    {
        // The blue planes lie side by side in one texture, `tiles` in a row.
        std::string shader = "#define LUT_SIZE " + std::to_string(m_lut->size)
                             + "\n#define LUT_TILES " + std::to_string(tiles()) + "\n";
        shader += m_hlg ? R"(
vec3 PREFIX(encode)(vec3 x) {
	vec3 s = sqrt(clamp(x, 0.0, 1.0));
	s = -0.08541688528 + (1.292793370 + (-0.4070417645 + (0.2923891828 - 0.09273699351 * s) * s) * s) * s;
	return mix(vec3(0.0), s, vec3(greaterThan(x, vec3(0.0))));
}

vec3 PREFIX(decode)(vec3 x) {
	vec3 l = 0.005137028744 + (0.09802596889 + (0.7255768864 + (0.2135067966 - 0.04225094667 * x) * x) * x) * x;
	return mix(vec3(0.0), l, vec3(greaterThan(x, vec3(0.0))));
}
)"
                        : R"(
vec3 PREFIX(encode)(vec3 x) {
	return mix(4.5 * x, 1.099 * pow(max(x, vec3(1e-6)), vec3(0.45)) - 0.099, vec3(greaterThan(x, vec3(0.018))));
}

vec3 PREFIX(decode)(vec3 x) {
	return mix(x / 4.5, pow(max((x + 0.099) / 1.099, vec3(1e-6)), vec3(1.0 / 0.45)), vec3(greaterThan(x, vec3(0.081))));
}
)";
        shader += R"(
vec3 PREFIX(color)(ivec3 p) {
	return texelFetch(PREFIX(lut), ivec2(p.r + LUT_SIZE * (p.b - LUT_TILES * (p.b / LUT_TILES)), p.g + LUT_SIZE * (p.b / LUT_TILES)), 0).rgb;
}

vec3 PREFIX(lookup)(vec3 v) {
	v = clamp((v - PREFIX(domain_min)) * PREFIX(domain_scale), vec3(0.0), vec3(float(LUT_SIZE - 1)));
	vec3 low = min(floor(v), vec3(float(LUT_SIZE - 2)));
	vec3 f = v - low;
	ivec3 p = ivec3(low);

	// From the corner at the origin to the opposite one, along the largest fraction first.
	ivec3 a = f.r >= f.g && f.r >= f.b ? ivec3(1, 0, 0) : (f.g >= f.b ? ivec3(0, 1, 0) : ivec3(0, 0, 1));
	ivec3 c = f.b < f.r && f.b < f.g ? ivec3(0, 0, 1) : (f.g < f.r ? ivec3(0, 1, 0) : ivec3(1, 0, 0));
	if (a == c) c = ivec3(0, 0, 1);
	float x = max(f.r, max(f.g, f.b));
	float z = min(f.r, min(f.g, f.b));
	float y = f.r + f.g + f.b - x - z;
	return PREFIX(color)(p) * (1.0 - x) + PREFIX(color)(p + a) * (x - y)
	     + PREFIX(color)(p + ivec3(1) - c) * (y - z) + PREFIX(color)(p + ivec3(1)) * z;
}

vec4 FUNCNAME(vec2 tc) {
	vec4 pixel = INPUT(tc);
	if (pixel.a <= 0.0 || PREFIX(amount) <= 0.0) return pixel;
	vec3 signal = PREFIX(to_signal) * PREFIX(encode)(PREFIX(to_primaries) * (pixel.rgb / pixel.a));
	signal = mix(signal, PREFIX(lookup)(signal), PREFIX(amount));
	return vec4(PREFIX(from_primaries) * PREFIX(decode)(PREFIX(from_signal) * signal) * pixel.a, pixel.a);
}

#undef LUT_SIZE
#undef LUT_TILES
)";
        return shader;
    }

    void set_gl_state(GLuint program, const std::string &prefix, unsigned *sampler_num) override
    {
        Effect::set_gl_state(program, prefix, sampler_num);

        glActiveTexture(GL_TEXTURE0 + *sampler_num);
        check_error();
        if (m_texture) {
            glBindTexture(GL_TEXTURE_2D, m_texture);
            check_error();
        } else {
            upload();
        }
        m_uniform_lut = *sampler_num;
        ++*sampler_num;
        m_uniform_amount = std::max(0.f, std::min(1.f, m_strength));
    }

private:
    int tiles() const { return int(std::ceil(std::sqrt(double(m_lut->size)))); }

    void upload()
    {
        const int n = m_lut->size, t = tiles(), rows = (n + t - 1) / t, width = n * t;
        std::vector<float> texture(size_t(width) * n * rows * 3, 0.f);
        for (int b = 0; b < n; ++b)
            for (int g = 0; g < n; ++g)
                std::copy_n(&m_lut->data[(size_t(b) * n + g) * n * 3],
                            n * 3,
                            &texture[(size_t(b / t * n + g) * width + b % t * n) * 3]);
        glGenTextures(1, &m_texture);
        glBindTexture(GL_TEXTURE_2D, m_texture);
        check_error();
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        check_error();
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        glTexImage2D(GL_TEXTURE_2D,
                     0,
                     GL_RGB32F,
                     width,
                     n * rows,
                     0,
                     GL_RGB,
                     GL_FLOAT,
                     texture.data());
        check_error();
    }

    std::shared_ptr<Lut> m_lut;
    bool m_hlg;
    float m_strength = 1.f;
    Eigen::Matrix3d m_to_primaries, m_from_primaries, m_to_signal, m_from_signal;
    float m_uniform_domain_min[3], m_uniform_domain_scale[3], m_uniform_amount = 1.f;
    GLint m_uniform_lut = 0;
    GLuint m_texture = 0;
};

struct private_data
{
    std::string path;
    std::shared_ptr<Lut> lut;
};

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

    *format = mlt_image_movit;
    int error = mlt_frame_get_image(frame, image, format, width, height, writable);
    if (*width < 1 || *height < 1) {
        mlt_log_error(MLT_FILTER_SERVICE(filter),
                      "Invalid size for get_image: %dx%d",
                      *width,
                      *height);
        return error;
    }
    if (error)
        return error;

    GlslManager::get_instance()->lock_service(frame);
    private_data *self = (private_data *) filter->child;
    const char *resource = mlt_properties_get(properties, "resource");
    const std::string path = resource ? resource : "";
    if (path != self->path) {
        std::string why = "no file is given";
        self->path = path;
        self->lut = path.empty() ? nullptr : read_cube(path.c_str(), why);
        if (!self->lut)
            mlt_log_error(MLT_FILTER_SERVICE(filter), "%s: %s\n", path.c_str(), why.c_str());
    }
    std::shared_ptr<Lut> lut = self->lut;
    mlt_position position = mlt_filter_get_position(filter, frame);
    mlt_position length = mlt_filter_get_length2(filter, frame);
    mlt_properties_set_double(properties,
                              "_movit.parms.float.strength",
                              mlt_properties_anim_get_double(properties,
                                                             "strength",
                                                             position,
                                                             length));

    // The signal is the one of the video that is made: what movit.convert writes for this frame (see there), read with
    // the matrix of the video.
    mlt_properties frame_properties = MLT_FRAME_PROPERTIES(frame);
    mlt_profile profile = mlt_service_profile(MLT_FILTER_SERVICE(filter));
    const int video = profile ? profile->colorspace : mlt_colorspace_bt709;
    const bool hlg = mlt_image_color_trc_id(
                         mlt_properties_get(frame_properties, "consumer.color_trc"))
                     == mlt_color_trc_arib_std_b67;
    Colorspace primaries = COLORSPACE_REC_709;
    switch (mlt_image_color_pri_id(mlt_properties_get(frame_properties, "color_primaries"))) {
    case mlt_color_pri_bt470bg:
        primaries = COLORSPACE_REC_601_625;
        break;
    case mlt_color_pri_smpte170m:
        primaries = COLORSPACE_REC_601_525;
        break;
    case mlt_color_pri_bt2020:
        primaries = COLORSPACE_REC_2020;
        break;
    default:
        break;
    }
    Eigen::Matrix3d to_signal = Eigen::Matrix3d::Identity();
    if (video == mlt_colorspace_bt2020_ncl)
        to_signal = to_ycbcr(0.2627, 0.0593).inverse() * to_ycbcr(0.2126, 0.0722);
    // Another table is another chain, and so are other colours.
    const std::string fingerprint = path + "|" + std::to_string(primaries) + "|"
                                    + std::to_string(video) + (hlg ? "|hlg" : "");
    mlt_properties_set_string(properties, "_movit fingerprint", fingerprint.c_str());
    GlslManager::get_instance()->unlock_service(frame);
    if (!lut)
        return 0; // the picture as it was: an error here would give a white one

    GlslManager::set_effect_input(MLT_FILTER_SERVICE(filter), frame, (mlt_service) *image);
    GlslManager::set_effect(MLT_FILTER_SERVICE(filter),
                            frame,
                            new Lut3dEffect(lut, primaries, to_signal, hlg));
    *image = (uint8_t *) MLT_FILTER_SERVICE(filter);
    return error;
}

static mlt_frame process(mlt_filter filter, mlt_frame frame)
{
    mlt_frame_push_service(frame, filter);
    mlt_frame_push_get_image(frame, get_image);
    return frame;
}

static void close_filter(mlt_filter filter)
{
    delete (private_data *) filter->child;
    filter->child = NULL;
    filter->close = NULL;
    filter->parent.close = NULL;
    mlt_service_close(&filter->parent);
}

extern "C" mlt_filter filter_movit_lut3d_init(mlt_profile profile,
                                              mlt_service_type type,
                                              const char *id,
                                              char *arg)
{
    mlt_filter filter = NULL;
    GlslManager *glsl = GlslManager::get_instance();

    if (glsl && (filter = mlt_filter_new())) {
        mlt_properties properties = MLT_FILTER_PROPERTIES(filter);
        glsl->add_ref(properties);
        if (arg)
            mlt_properties_set_string(properties, "resource", arg);
        mlt_properties_set_double(properties, "strength", 1.0);
        filter->child = new private_data;
        filter->process = process;
        filter->close = close_filter;
    }
    return filter;
}
