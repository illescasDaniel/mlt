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
#include <QGraphicsEffect>
#include <QGraphicsPixmapItem>
#include <QGraphicsScene>
#include <QImage>
#include <QPainter>
#include <QRegion>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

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

Q_GUI_EXPORT extern void qt_blurImage(
    QPainter *p, QImage &blurImage, qreal radius, bool quality, bool alphaOnly, int transposed = 0);

// The shadow (QPixmapDropShadowFilter's blurred, colourised image) depends only on the alpha channel of the layer
// and on the filter's parameters. A layer whose shape does not change from frame to frame (a video placed in a
// rounded rectangle) gets the same shadow every frame, so keep the last one and reuse it while the alpha and the
// parameters are the same. The result is bit-identical to QGraphicsDropShadowEffect.
struct ShadowCache
{
    std::mutex mutex;
    QSize size;
    qreal dpr = 0;
    QImage::Format format = QImage::Format_Invalid;
    QColor color;
    qreal radius = 0;
    QPointF offset;
    std::vector<uint8_t> alpha;
    QImage shadow;
    QRect inner; // opaque interior of the layer (see opaque_interior)
    bool valid = false;
    long hits = 0, misses = 0;
};

// The alpha channel of img packed (8 or 16 bits per pixel); false for a format this does not read.
static bool alpha_of(const QImage &img, std::vector<uint8_t> &out)
{
    int off, step, bytes;
    switch (img.format()) {
    case QImage::Format_ARGB32:
    case QImage::Format_ARGB32_Premultiplied:
        off = Q_BYTE_ORDER == Q_LITTLE_ENDIAN ? 3 : 0, step = 4, bytes = 1;
        break;
    case QImage::Format_RGBA8888:
    case QImage::Format_RGBA8888_Premultiplied:
        off = 3, step = 4, bytes = 1;
        break;
    case QImage::Format_RGBA64:
    case QImage::Format_RGBA64_Premultiplied:
        off = 6, step = 8, bytes = 2;
        break;
    default:
        return false;
    }
    const int w = img.width(), h = img.height();
    out.resize(size_t(w) * h * bytes);
    uint8_t *d = out.data();
    for (int y = 0; y < h; ++y) {
        const uint8_t *s = img.constScanLine(y) + off;
        if (bytes == 1) {
            for (int x = 0; x < w; ++x)
                *d++ = s[x * step];
        } else {
            for (int x = 0; x < w; ++x) {
                *d++ = s[x * step];
                *d++ = s[x * step + 1];
            }
        }
    }
    return true;
}

// A rectangle in which every pixel of the alpha plane (bytes per pixel 1 or 2) is fully opaque: the
// opaque run through the centre column, narrowed to the opaque run of each of its rows around the centre.
static QRect opaque_interior(const std::vector<uint8_t> &alpha, int w, int h)
{
    if (w <= 0 || h <= 0 || alpha.empty())
        return QRect();
    const int bytes = int(alpha.size() / (size_t(w) * h));
    auto opaque = [&](int x, int y) {
        const uint8_t *a = alpha.data() + (size_t(y) * w + x) * bytes;
        return bytes == 1 ? a[0] == 0xff : (a[0] == 0xff && a[1] == 0xff);
    };
    const int cx = w / 2, cy = h / 2;
    if (!opaque(cx, cy))
        return QRect();
    int y0 = cy, y1 = cy;
    while (y0 > 0 && opaque(cx, y0 - 1))
        --y0;
    while (y1 < h - 1 && opaque(cx, y1 + 1))
        ++y1;
    int x0 = 0, x1 = w - 1;
    for (int y = y0; y <= y1; ++y) {
        int l = cx, r = cx;
        while (l > x0 && opaque(l - 1, y))
            --l;
        while (r < x1 && opaque(r + 1, y))
            ++r;
        x0 = std::max(x0, l);
        x1 = std::min(x1, r);
    }
    return QRect(QPoint(x0, y0), QPoint(x1, y1));
}

// QGraphicsDropShadowEffect with QPixmapDropShadowFilter::draw inlined and its shadow image cached.
class CachedDropShadowEffect : public QGraphicsEffect
{
public:
    CachedDropShadowEffect(ShadowCache *cache, const QColor &color, qreal radius, const QPointF &offset)
        : m_cache(cache)
        , m_color(color)
        , m_radius(radius)
        , m_offset(offset)
    {}

    QRectF boundingRectFor(const QRectF &rect) const override
    {
        return rect.united(
            rect.translated(m_offset).adjusted(-m_radius, -m_radius, m_radius, m_radius));
    }

protected:
    void draw(QPainter *painter) override
    {
        if (m_radius <= 0 && m_offset.isNull()) {
            drawSource(painter);
            return;
        }
        QPoint offset;
        const QPixmap pixmap = sourcePixmap(Qt::DeviceCoordinates, &offset, PadToEffectiveBoundingRect);
        if (pixmap.isNull())
            return;

        QTransform restoreTransform = painter->worldTransform();
        painter->setWorldTransform(QTransform());
        const QPointF pos(offset);
        // The layer is drawn over the shadow with SourceOver: where the layer is opaque the result is the layer
        // whatever was below, so the shadow need not be drawn there (MLT_DROPSHADOW_CLIP=1). Same pixels.
        static const bool clip = getenv("MLT_DROPSHADOW_CLIP") != nullptr;
        QRect inner;
        const QImage shadow = shadow_for(pixmap, clip ? &inner : nullptr);
        if (clip && inner.width() > 2 && inner.height() > 2) {
            painter->save();
            QRegion region(QRect(offset, shadow.size()));
            painter->setClipRegion(region.subtracted(QRegion(inner.translated(offset))), Qt::IntersectClip);
            painter->drawImage(pos, shadow);
            painter->restore();
        } else {
            painter->drawImage(pos, shadow);
        }
        painter->drawPixmap(pos, pixmap, QRectF());
        painter->setWorldTransform(restoreTransform);
    }

private:
    QImage make_shadow(const QPixmap &px) const
    {
        QImage tmp(px.size(), QImage::Format_ARGB32_Premultiplied);
        tmp.setDevicePixelRatio(px.devicePixelRatio());
        tmp.fill(0);
        QPainter tmpPainter(&tmp);
        tmpPainter.setCompositionMode(QPainter::CompositionMode_Source);
        tmpPainter.drawPixmap(m_offset, px);
        tmpPainter.end();

        // blur the alpha channel
        QImage blurred(tmp.size(), QImage::Format_ARGB32_Premultiplied);
        blurred.setDevicePixelRatio(px.devicePixelRatio());
        blurred.fill(0);
        QPainter blurPainter(&blurred);
        qt_blurImage(&blurPainter, tmp, m_radius, false, true);
        blurPainter.end();

        tmp = std::move(blurred);

        // colourise it
        tmpPainter.begin(&tmp);
        tmpPainter.setCompositionMode(QPainter::CompositionMode_SourceIn);
        tmpPainter.fillRect(tmp.rect(), m_color);
        tmpPainter.end();
        return tmp;
    }

    QImage shadow_for(const QPixmap &px, QRect *inner) const
    {
        static const bool off = getenv("MLT_DROPSHADOW_NO_CACHE") != nullptr;
        const QImage img = px.toImage();
        std::vector<uint8_t> alpha;
        if (off || !m_cache || !alpha_of(img, alpha)) {
            if (inner && (!alpha.empty() || alpha_of(img, alpha)))
                *inner = opaque_interior(alpha, img.width(), img.height());
            return make_shadow(px);
        }

        std::lock_guard<std::mutex> lock(m_cache->mutex);
        ShadowCache &c = *m_cache;
        if (c.valid && c.size == px.size() && c.dpr == px.devicePixelRatio() && c.format == img.format()
            && c.color == m_color && c.radius == m_radius && c.offset == m_offset && c.alpha == alpha) {
            ++c.hits;
            if (inner) {
                if (c.inner.isNull())
                    c.inner = opaque_interior(c.alpha, img.width(), img.height());
                *inner = c.inner;
            }
            return c.shadow;
        }
        ++c.misses;
        c.shadow = make_shadow(px);
        c.size = px.size();
        c.dpr = px.devicePixelRatio();
        c.format = img.format();
        c.color = m_color;
        c.radius = m_radius;
        c.offset = m_offset;
        c.alpha.swap(alpha);
        c.inner = inner ? opaque_interior(c.alpha, img.width(), img.height()) : QRect();
        if (inner)
            *inner = c.inner;
        c.valid = true;
        return c.shadow;
    }

    ShadowCache *m_cache;
    QColor m_color;
    qreal m_radius;
    QPointF m_offset;
};

static void draw_shadow(
    QImage &qimg, ShadowCache *cache, const mlt_color &color, double radius, double x, double y)
{
    auto shadow = new CachedDropShadowEffect(cache,
                                             QColor(color.r, color.g, color.b, color.a),
                                             radius,
                                             QPointF(x, y));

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
        auto cache = static_cast<ShadowCache *>(filter.get_data("_shadow_cache"));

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
            draw_shadow(qimg, cache, color, radius, x, y);
        } else {
            QImage sub = qimg.copy(crop);
            draw_shadow(sub, cache, color, radius, x, y);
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
    properties.set("_shadow_cache", new ShadowCache, 0, [](void *p) {
        auto c = static_cast<ShadowCache *>(p);
        mlt_log_debug(nullptr, "[filter dropshadow] shadow cache: %ld hits, %ld misses\n", c->hits, c->misses);
        delete c;
    });

    return filter;
}

} // extern "C"
