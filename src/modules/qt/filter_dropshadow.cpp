/*
 * filter_dropshadow.cpp -- Drop Shadow Effect
 * Copyright (c) 2024-2025 Meltytech, LLC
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

#include "common.h"
#include <MltFilter.h>
#include <QGraphicsDropShadowEffect>
#include <QGraphicsPixmapItem>
#include <QGraphicsScene>
#include <QImage>
#include <QPainter>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

// Bounding box of the pixels that are not all zero (every channel, alpha included). Everything outside it is
// transparent black, which the shadow effect leaves transparent black.
template<typename T>
static QRect nonzero_rect(const QImage &img)
{
    const int w = img.width(), h = img.height();
    int top = -1, bottom = -1, left = w, right = -1;
    for (int y = 0; y < h; ++y) {
        auto row = reinterpret_cast<const T *>(img.constScanLine(y));
        int x0 = 0;
        while (x0 < w && !row[x0])
            ++x0;
        if (x0 == w)
            continue;
        int x1 = w - 1;
        while (!row[x1])
            --x1;
        if (top < 0)
            top = y;
        bottom = y;
        left = std::min(left, x0);
        right = std::max(right, x1);
    }
    if (top < 0)
        return QRect();
    return QRect(QPoint(left, top), QPoint(right, bottom));
}

static void draw_shadow(QImage &qimg, const mlt_color &color, double radius, double x, double y)
{
    auto shadow = new QGraphicsDropShadowEffect;
    shadow->setColor(QColor(color.r, color.g, color.b, color.a));
    shadow->setBlurRadius(radius);
    shadow->setXOffset(x);
    shadow->setYOffset(y);

    QGraphicsScene scene;
    QGraphicsPixmapItem item;
    scene.setItemIndexMethod(QGraphicsScene::NoIndex);
    item.setPixmap(QPixmap::fromImage(qimg));
    item.setGraphicsEffect(shadow);
    scene.addItem(&item);

    QPainter painter(&qimg);
    scene.render(&painter);
    painter.end();
}

static int get_image(mlt_frame frame,
                     uint8_t **image,
                     mlt_image_format *image_format,
                     int *width,
                     int *height,
                     int writable)
{
    auto error = 0;
    auto filter = Mlt::Filter(mlt_filter(mlt_frame_pop_service(frame)));

    *image_format = choose_image_format(*image_format);
    error = mlt_frame_get_image(frame, image, image_format, width, height, writable);

    if (!error) {
        QImage qimg;
        convert_mlt_to_qimage(*image, &qimg, *width, *height, *image_format);

        auto f = Mlt::Frame(frame);
        mlt_position pos = filter.get_position(f);
        mlt_position len = filter.get_length2(f);
        auto color = filter.anim_get_color("color", pos, len);
        color = ::mlt_color_convert_trc(color, f.get("color_trc"));
        double radius = filter.anim_get_double("radius", pos, len);
        double x = filter.anim_get_double("x", pos, len);
        double y = filter.anim_get_double("y", pos, len);

        // The effect blurs and composites the whole frame, but a layer placed on a transparent frame (a
        // picture-in-picture) only has content in a small part of it. Run the same effect on that part plus a margin
        // wide enough for the blur (Qt's exponential blur decays to exactly 0 well within it) and the offset, and
        // leave the rest, which stays transparent black. The crop keeps an even, 16-pixel-aligned origin so Qt's
        // half-scaled blur samples the same 2x2 blocks: the result is bit-identical to blurring the whole frame.
        static const bool full = getenv("MLT_DROPSHADOW_FULL_FRAME") != nullptr;
        QRect box = full ? qimg.rect()
                         : (*image_format == mlt_image_rgba64 ? nonzero_rect<quint64>(qimg)
                                                              : nonzero_rect<quint32>(qimg));
        if (box.isEmpty())
            return error;
        const int margin = 64 + int(std::ceil(4.0 * std::abs(radius))) + int(std::ceil(std::abs(x)))
                           + int(std::ceil(std::abs(y)));
        const int x0 = std::max(0, (box.left() - margin) & ~15);
        const int y0 = std::max(0, (box.top() - margin) & ~15);
        const int x1 = std::min(qimg.width(), (box.right() + 1 + margin + 15) & ~15);
        const int y1 = std::min(qimg.height(), (box.bottom() + 1 + margin + 15) & ~15);
        const QRect crop(x0, y0, x1 - x0, y1 - y0);
        if (crop == qimg.rect() || 10 * crop.width() * crop.height() > 9 * qimg.width() * qimg.height()) {
            draw_shadow(qimg, color, radius, x, y);
        } else {
            QImage sub = qimg.copy(crop);
            draw_shadow(sub, color, radius, x, y);
            const int bpp = qimg.depth() / 8;
            for (int row = 0; row < crop.height(); ++row)
                memcpy(qimg.scanLine(y0 + row) + x0 * bpp, sub.constScanLine(row), size_t(crop.width()) * bpp);
        }
        convert_qimage_to_mlt(&qimg, *image, *width, *height);
    }

    return error;
}

static mlt_frame process(mlt_filter filter, mlt_frame frame)
{
    mlt_frame_push_service(frame, filter);
    mlt_frame_push_get_image(frame, get_image);

    return frame;
}

extern "C" {

mlt_filter filter_dropshadow_init(mlt_profile profile,
                                  mlt_service_type type,
                                  const char *id,
                                  char *arg)
{
    mlt_filter filter = mlt_filter_new();

    if (!filter)
        return nullptr;

    if (!createQApplicationIfNeeded(MLT_FILTER_SERVICE(filter))) {
        mlt_filter_close(filter);
        return nullptr;
    }

    filter->process = process;

    auto properties = Mlt::Properties(filter);
    properties.set("color", "#b4636363");
    properties.set("radius", 1.0);
    properties.set("x", 8.0);
    properties.set("y", 8.0);

    return filter;
}

} // extern "C"
