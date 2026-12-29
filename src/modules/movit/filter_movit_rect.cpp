/*
 * filter_movit_rect.cpp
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

#include "filter_glsl_manager.h"
#include <float.h>
#include <framework/mlt.h>
#include <multiply_effect.h>
#include <string.h>

using namespace movit;

// Is a coordinate or a size a percentage of the video? One of the opacity alone, the last number, does not count.
static bool has_percent(const char *rect)
{
    while (rect && (rect = strchr(rect, '%'))) {
        rect += 1 + strspn(rect + 1, " ");
        if (*rect && *rect != ';')
            return true;
    }
    return false;
}

// The opacity of the rectangle at this position, 0 to 1. A rectangle without a fifth number is opaque, also when other
// keyframes have one. That is why the numbers are not taken from the interpolated rectangle: they get an animation of their
// own, made again when the rectangle changes. The same goes for the unit: the text of all keyframes takes long to make.
static double get_opacity(mlt_filter filter, mlt_frame frame, double value, bool &is_percent)
{
    mlt_properties properties = MLT_FILTER_PROPERTIES(filter);
    mlt_position length = mlt_filter_get_length2(filter, frame);
    mlt_animation animation = mlt_properties_get_animation(properties, "rect");
    const int count = mlt_animation_key_count(animation);
    if (count > 0) {
        if (!mlt_properties_exists(properties, "_opacity")
            || mlt_properties_get_position(properties, "_opacity_length") != length) {
            mlt_properties key = mlt_frame_unique_properties(frame, MLT_FILTER_SERVICE(filter));
            struct mlt_animation_item_s item;
            item.property = mlt_property_init();
            bool is_percent = false;
            mlt_properties_clear(properties, "_opacity");
            for (int i = 0; i < count && !mlt_animation_key_get(animation, &item, i); i++) {
                const char *rect = mlt_property_get_string(item.property);
                is_percent = is_percent || has_percent(rect);
                mlt_properties_set_string(key, "rect", rect);
                const double opacity = mlt_properties_get_rect(key, "rect").o;
                mlt_properties_anim_set_double(properties,
                                               "_opacity",
                                               opacity == DBL_MIN ? 1.0 : opacity,
                                               item.frame,
                                               length,
                                               item.keyframe_type);
            }
            mlt_property_close(item.property);
            mlt_animation_set_loop(mlt_properties_get_animation(properties, "_opacity"),
                                   mlt_animation_get_loop(animation));
            mlt_properties_set_position(properties, "_opacity_length", length);
            mlt_properties_set_int(properties, "_is_percent", is_percent);
        }
        value = mlt_properties_anim_get_double(properties,
                                               "_opacity",
                                               mlt_filter_get_position(filter, frame),
                                               length);
        is_percent = mlt_properties_get_int(properties, "_is_percent");
    } else {
        is_percent = has_percent(mlt_properties_get(properties, "rect"));
        if (value == DBL_MIN)
            value = 1.0;
    }
    return CLAMP(value, 0.0, 1.0);
}

static void property_changed(mlt_service owner, mlt_filter filter, mlt_event_data event_data)
{
    const char *name = mlt_event_data_to_string(event_data);
    if (name && !strcmp(name, "rect"))
        mlt_properties_clear(MLT_FILTER_PROPERTIES(filter), "_opacity");
}

static int get_image(mlt_frame frame,
                     uint8_t **image,
                     mlt_image_format *format,
                     int *width,
                     int *height,
                     int writable)
{
    mlt_filter filter = (mlt_filter) mlt_frame_pop_service(frame);
    mlt_properties properties = MLT_FILTER_PROPERTIES(filter);
    const double opacity
        = mlt_properties_get_double(mlt_frame_unique_properties(frame, MLT_FILTER_SERVICE(filter)),
                                    "opacity");

    GlslManager::get_instance()->lock_service(frame);
    mlt_properties_set_double(properties, "_movit.parms.vec4.factor[0]", opacity);
    mlt_properties_set_double(properties, "_movit.parms.vec4.factor[1]", opacity);
    mlt_properties_set_double(properties, "_movit.parms.vec4.factor[2]", opacity);
    mlt_properties_set_double(properties, "_movit.parms.vec4.factor[3]", opacity);
    GlslManager::get_instance()->unlock_service(frame);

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

    GlslManager::set_effect_input(MLT_FILTER_SERVICE(filter), frame, (mlt_service) *image);
    GlslManager::set_effect(MLT_FILTER_SERVICE(filter), frame, new MultiplyEffect);
    *image = (uint8_t *) MLT_FILTER_SERVICE(filter);
    return error;
}

static mlt_frame process(mlt_filter filter, mlt_frame frame)
{
    // Drive the resize and resample filters on the b_frame for these composite parameters
    mlt_properties properties = MLT_FILTER_PROPERTIES(filter);
    mlt_properties frame_props = MLT_FRAME_PROPERTIES(frame);
    mlt_position position = mlt_filter_get_position(filter, frame);
    mlt_position length = mlt_filter_get_length2(filter, frame);
    auto rect = mlt_properties_anim_get_rect(properties, "rect", position, length);
    bool is_percent;
    const double opacity = get_opacity(filter, frame, rect.o, is_percent);
    if (is_percent) {
        // The frame gets numbers without the unit.
        mlt_profile profile = mlt_service_profile(MLT_FILTER_SERVICE(filter));
        rect.x *= profile->width;
        rect.w *= profile->width;
        rect.y *= profile->height;
        rect.h *= profile->height;
    }
    mlt_properties_set_rect(frame_props, "resize.rect", rect);
    mlt_properties_set(frame_props, "resize.fill", mlt_properties_get(properties, "fill"));
    mlt_properties_set(frame_props, "resize.distort", mlt_properties_get(properties, "distort"));
    mlt_properties_set(frame_props, "resize.halign", mlt_properties_get(properties, "halign"));
    mlt_properties_set(frame_props, "resize.valign", mlt_properties_get(properties, "valign"));

    if (opacity < 1.0) {
        mlt_properties_set_double(mlt_frame_unique_properties(frame, MLT_FILTER_SERVICE(filter)),
                                  "opacity",
                                  opacity);
        mlt_frame_push_service(frame, filter);
        mlt_frame_push_get_image(frame, get_image);
    }
    return frame;
}

extern "C" mlt_filter filter_movit_rect_init(mlt_profile profile,
                                             mlt_service_type type,
                                             const char *id,
                                             char *arg)
{
    mlt_filter filter = NULL;
    GlslManager *glsl = GlslManager::get_instance();

    if (glsl && (filter = mlt_filter_new())) {
        mlt_properties properties = MLT_FILTER_PROPERTIES(filter);
        glsl->add_ref(properties);
        mlt_properties_set(MLT_FILTER_PROPERTIES(filter), "rect", arg);
        mlt_properties_set_int(MLT_FILTER_PROPERTIES(filter), "fill", 1);
        mlt_properties_set_int(MLT_FILTER_PROPERTIES(filter), "distort", 0);
        filter->process = process;
        mlt_events_listen(properties, filter, "property-changed", (mlt_listener) property_changed);
    }
    return filter;
}
