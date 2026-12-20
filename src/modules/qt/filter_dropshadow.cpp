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
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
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

static bool env_on(const char *name)
{
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0") != 0;
}

// MLT_DROPSHADOW_FAST=1: replay the output of a frame with the same layer alpha (see FastData): 1.
// MLT_DROPSHADOW_FAST_VERIFY=1: also compute every frame the normal way, use that, and log any difference: 2.
static int fast_mode()
{
    static const int mode = env_on("MLT_DROPSHADOW_FAST_VERIFY") ? 2 : env_on("MLT_DROPSHADOW_FAST") ? 1 : 0;
    return mode;
}

// What the effect used to draw one frame, for the fast path (MLT_DROPSHADOW_FAST) to replay it.
struct EffectInfo
{
    bool used = false;     // drew a shadow (not the drawSource shortcut)
    bool identity = false; // the painter's transform was the identity (the layer is not scaled)
    QImage shadow;         // the shadow image drawn at offset
    QPoint offset;         // where the layer pixmap and the shadow were drawn
    QSize pxSize;          // size of the layer pixmap
    qreal pxDpr = 0;
    QImage::Format pxFormat = QImage::Format_Invalid;
    QImage::Format itemFormat = QImage::Format_Invalid;
};

// MLT_DROPSHADOW_FAST: replay of the filter's output for a layer whose alpha, place and parameters do not change.
// The region (the crop, or the whole frame) is split into
//   - outside the nonzero box: the input is all zero there (nonzero_rect), so the output depends only on the shadow
//     (and on which pixels share a SIMD group, which depends only on the alpha): copied from the first frame's output;
//   - inner, an opaque rectangle of the layer: the layer is drawn last with SourceOver, so the output is the input
//     pixel itself (Qt's 64-bit fetch, blend and store are exact at alpha 255 in their SIMD and scalar forms): left
//     alone;
//   - strips covering the rest of the box (antialiased edges, corners): drawn by Qt as the filter does (same shadow,
//     same layer conversion, same calls), with strip edges on the same 16-pixel groups and 2048-pixel chunks as Qt's
//     full-row spans, so its SIMD code sees the same pixels in every group.
// A frame is replayed only if its box, its alpha inside the box and every parameter match the first frame's; the data
// is installed only after replaying the first frame reproduces its own output byte for byte.
struct FastKey
{
    QSize frame;
    QRect region; // in the frame
    QRect box;    // nonzero box, in region coordinates
    quint32 color = 0;
    double radius = 0, x = 0, y = 0;
    bool operator==(const FastKey &o) const
    {
        return frame == o.frame && region == o.region && box == o.box && color == o.color
               && radius == o.radius && x == o.x && y == o.y;
    }
};

struct FastData
{
    FastKey key;
    std::vector<uint8_t> alpha;   // alpha inside the box
    QRect inner;                  // region coordinates; null if none
    std::vector<QRect> strips;    // region coordinates
    std::vector<quint32> outside; // output outside the box, rows top to bottom
    QImage shadow;
    QPoint offset; // of the shadow and the layer pixmap, region coordinates
    QImage::Format pxFormat = QImage::Format_Invalid;
};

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
    // MLT_DROPSHADOW_FAST
    std::shared_ptr<const FastData> fast;
    long fast_used = 0; // replays of the current fast data
    int skip = 0, backoff = 0;
    long fast_hits = 0, fast_misses = 0, fills = 0, rejects = 0;
    long verified = 0, identical = 0, mismatched = 0;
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
    CachedDropShadowEffect(
        ShadowCache *cache, const QColor &color, qreal radius, const QPointF &offset, EffectInfo *info)
        : m_cache(cache)
        , m_info(info)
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
        if (m_info) {
            m_info->used = true;
            m_info->identity = restoreTransform.isIdentity();
            m_info->offset = offset;
            m_info->pxSize = pixmap.size();
            m_info->pxDpr = pixmap.devicePixelRatio();
            m_info->pxFormat = pixmap.toImage().format();
        }
        painter->setWorldTransform(QTransform());
        const QPointF pos(offset);
        // The layer is drawn over the shadow with SourceOver: where the layer is opaque the result is the layer
        // whatever was below, so the shadow need not be drawn there (MLT_DROPSHADOW_CLIP=1). Same pixels.
        // Not with MLT_DROPSHADOW_FAST, whose replay assumes the shadow's spans cover whole rows (same output).
        static const bool clip = getenv("MLT_DROPSHADOW_CLIP") != nullptr && !fast_mode();
        QRect inner;
        const QImage shadow = shadow_for(pixmap, clip ? &inner : nullptr);
        if (m_info)
            m_info->shadow = shadow;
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
    EffectInfo *m_info;
    QColor m_color;
    qreal m_radius;
    QPointF m_offset;
};

static void draw_shadow(QImage &qimg,
                        ShadowCache *cache,
                        const mlt_color &color,
                        double radius,
                        double x,
                        double y,
                        EffectInfo *info = nullptr)
{
    auto shadow = new CachedDropShadowEffect(cache,
                                             QColor(color.r, color.g, color.b, color.a),
                                             radius,
                                             QPointF(x, y),
                                             info);

    QGraphicsScene scene;
    QGraphicsPixmapItem item;
    scene.setItemIndexMethod(QGraphicsScene::NoIndex);
    item.setPixmap(QPixmap::fromImage(qimg));
    if (info)
        info->itemFormat = item.pixmap().toImage().format();
    item.setGraphicsEffect(shadow);
    scene.addItem(&item);

    QPainter painter(&qimg);
    scene.render(&painter);
    painter.end();
}

// The alpha bytes of rect r of an RGBA8888 image, packed; or whether they equal packed ones.
static void rect_alpha(const QImage &img, const QRect &r, std::vector<uint8_t> &out)
{
    out.resize(size_t(r.width()) * r.height());
    uint8_t *d = out.data();
    for (int y = r.top(); y <= r.bottom(); ++y) {
        const uint8_t *s = img.constScanLine(y) + r.left() * 4 + 3;
        for (int x = 0; x < r.width(); ++x)
            *d++ = s[x * 4];
    }
}

static bool rect_alpha_equal(const QImage &img, const QRect &r, const std::vector<uint8_t> &a)
{
    if (a.size() != size_t(r.width()) * r.height())
        return false;
    const uint8_t *d = a.data();
    for (int y = r.top(); y <= r.bottom(); ++y, d += r.width()) {
        const uint8_t *s = img.constScanLine(y) + r.left() * 4 + 3;
        uint8_t diff = 0;
        for (int x = 0; x < r.width(); ++x)
            diff |= s[x * 4] ^ d[x];
        if (diff)
            return false;
    }
    return true;
}

// A run [s, e) covering [a, b) in a row of width w that Qt groups as it groups the row's full span [0, w): its fetch,
// convert and store loops take 4 or 8 pixels at a time from the start of each 2048-pixel chunk (BufferSize) of a
// span, so start on a multiple of 16 and end on one (or at w), and start on a chunk boundary when the run would
// cross one.
static void aligned_run(int a, int b, int w, int &s, int &e)
{
    s = a & ~15;
    e = b >= w ? w : std::min(w, (b + 15) & ~15);
    if ((s >> 11) != ((e - 1) >> 11))
        s &= ~2047;
}

// Write the filter's output for region (at org in img), which matches fd's key and alpha.
static void fast_apply(const FastData &fd, QImage &img, QPoint org)
{
    const qsizetype bpl = img.bytesPerLine();
    uchar *base = img.bits() + org.y() * bpl + org.x() * 4;
    // The strips first: Qt reads their input, and the outside copy below may overlap them (with the same values).
    for (const QRect &r : fd.strips) {
        QImage view(base + r.y() * bpl + r.x() * 4, r.width(), r.height(), bpl, QImage::Format_RGBA8888);
        // As QPixmap::fromImage converts the layer (out of place), then draw as CachedDropShadowEffect::draw does.
        const QImage layer = view.convertToFormat(fd.pxFormat);
        const QPixmap pm = QPixmap::fromImage(layer, Qt::NoFormatConversion);
        QPainter p(&view);
        p.setClipRect(view.rect(), Qt::IntersectClip);
        p.drawImage(QPointF(fd.offset - r.topLeft()), fd.shadow);
        p.drawPixmap(QPointF(0, 0), pm, QRectF());
        p.end();
    }
    const QRect &b = fd.key.box;
    const int w = fd.key.region.width(), h = fd.key.region.height();
    const int left = b.left(), right = w - 1 - b.right();
    const quint32 *src = fd.outside.data();
    for (int y = 0; y < h; ++y) {
        auto row = reinterpret_cast<quint32 *>(base + y * bpl);
        if (y < b.top() || y > b.bottom()) {
            memcpy(row, src, size_t(w) * 4);
            src += w;
        } else {
            memcpy(row, src, size_t(left) * 4);
            src += left;
            memcpy(row + b.right() + 1, src, size_t(right) * 4);
            src += right;
        }
    }
}

// Fast data from one frame: in is the region's input, out its output (a view or image of the region's size).
static std::shared_ptr<FastData> fast_build(const FastKey &key,
                                            std::vector<uint8_t> &alpha,
                                            const EffectInfo &info,
                                            const QImage &out)
{
    const int w = key.region.width(), h = key.region.height();
    const QRect &b = key.box;
    if (!info.used || !info.identity || info.pxDpr != 1 || info.pxFormat != QImage::Format_ARGB32_Premultiplied
        || info.itemFormat != info.pxFormat || info.shadow.isNull() || info.shadow.size() != info.pxSize
        || info.shadow.devicePixelRatio() != 1 || info.offset.x() > 0
        || !QRect(info.offset, info.pxSize).contains(QRect(0, 0, w, h)) || b.isEmpty())
        return nullptr;

    auto fd = std::make_shared<FastData>();
    fd->key = key;
    fd->alpha.swap(alpha);
    fd->shadow = info.shadow;
    fd->offset = info.offset;
    fd->pxFormat = info.pxFormat;
    QRect in = opaque_interior(fd->alpha, b.width(), b.height());
    if (in.width() > 2 && in.height() > 2)
        fd->inner = in.translated(b.topLeft());
    else
        in = QRect();

    auto add = [&](int a, int bb, int y0, int y1) {
        if (a >= bb || y0 > y1)
            return;
        int s, e;
        aligned_run(a, bb, w, s, e);
        fd->strips.push_back(QRect(QPoint(s, y0), QPoint(e - 1, y1)));
    };
    const QRect &i = fd->inner;
    if (i.isNull()) {
        add(b.left(), b.right() + 1, b.top(), b.bottom());
    } else {
        add(b.left(), b.right() + 1, b.top(), i.top() - 1);
        add(b.left(), b.right() + 1, i.bottom() + 1, b.bottom());
        int ls = 0, le = 0, rs = w, re = w;
        if (b.left() < i.left())
            aligned_run(b.left(), i.left(), w, ls, le);
        if (i.right() < b.right())
            aligned_run(i.right() + 1, b.right() + 1, w, rs, re);
        if (b.left() < i.left() && i.right() < b.right() && le >= rs) {
            add(b.left(), b.right() + 1, i.top(), i.bottom());
        } else {
            if (b.left() < i.left())
                add(b.left(), i.left(), i.top(), i.bottom());
            if (i.right() < b.right())
                add(i.right() + 1, b.right() + 1, i.top(), i.bottom());
        }
    }
    for (const QRect &r : fd->strips)
        if (r.width() * r.height() < 2) // QRasterPaintEngine draws a 1x1 image as a solid fill
            return nullptr;

    fd->outside.reserve(size_t(w) * h - size_t(b.width()) * b.height());
    for (int y = 0; y < h; ++y) {
        auto row = reinterpret_cast<const quint32 *>(out.constScanLine(y));
        if (y < b.top() || y > b.bottom()) {
            fd->outside.insert(fd->outside.end(), row, row + w);
        } else {
            fd->outside.insert(fd->outside.end(), row, row + b.left());
            fd->outside.insert(fd->outside.end(), row + b.right() + 1, row + w);
        }
    }
    return fd;
}

static const char *fast_part(const FastData &fd, int x, int y)
{
    if (!fd.key.box.contains(x, y))
        return "outside";
    if (fd.inner.contains(x, y))
        return "inner";
    return "strip";
}

// Compare a (fast) with b (reference), both the region's size; log the first differences.
static long fast_compare(
    const QImage &a, const QImage &b, const FastData *fd, mlt_position pos, const char *what)
{
    const bool log = what != nullptr;
    static std::atomic<int> logged{0};
    long n = 0;
    for (int y = 0; y < a.height(); ++y) {
        auto ra = reinterpret_cast<const quint32 *>(a.constScanLine(y));
        auto rb = reinterpret_cast<const quint32 *>(b.constScanLine(y));
        if (!memcmp(ra, rb, size_t(a.width()) * 4))
            continue;
        for (int x = 0; x < a.width(); ++x) {
            if (ra[x] == rb[x])
                continue;
            ++n;
            if (log && logged.fetch_add(1) < 40)
                mlt_log_error(nullptr,
                              "[filter dropshadow] dropshadow-fast verify: %s frame %d %s pixel (%d,%d) "
                              "in region (%d,%d %dx%d): fast %08x reference %08x\n",
                              what,
                              int(pos),
                              fd ? fast_part(*fd, x, y) : "?",
                              x,
                              y,
                              fd ? fd->key.region.x() : 0,
                              fd ? fd->key.region.y() : 0,
                              a.width(),
                              a.height(),
                              ra[x],
                              rb[x]);
        }
    }
    return n;
}

static void fast_summary(const ShadowCache &c, int level)
{
    mlt_log(nullptr,
            level,
            "[filter dropshadow] dropshadow-fast%s: %ld replayed, %ld not, %ld fills, %ld rejected; verify: %ld "
            "frames, %ld identical, %ld mismatched\n",
            level == MLT_LOG_ERROR ? " verify" : "",
            c.fast_hits,
            c.fast_misses,
            c.fills,
            c.rejects,
            c.verified,
            c.identical,
            c.mismatched);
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
        const bool whole = crop == qimg.rect()
                           || 10 * crop.width() * crop.height() > 9 * qimg.width() * qimg.height();
        const QRect region = whole ? qimg.rect() : crop;
        auto reference = [&](EffectInfo *info) {
            if (whole) {
                draw_shadow(qimg, cache, color, radius, x, y, info);
            } else {
                QImage sub = qimg.copy(crop);
                draw_shadow(sub, cache, color, radius, x, y, info);
                const int bpp = qimg.depth() / 8;
                for (int row = 0; row < crop.height(); ++row)
                    memcpy(qimg.scanLine(y0 + row) + x0 * bpp,
                           sub.constScanLine(row),
                           size_t(crop.width()) * bpp);
            }
        };

        // MLT_DROPSHADOW_FAST / _VERIFY (see fast_mode and FastData). MLT_DROPSHADOW_CLIP is ignored with them.
        const int fast = fast_mode();
        static std::once_flag clip_note;
        if (fast && getenv("MLT_DROPSHADOW_CLIP"))
            std::call_once(clip_note, [] {
                mlt_log_info(nullptr,
                             "[filter dropshadow] dropshadow-fast: MLT_DROPSHADOW_CLIP is ignored with "
                             "MLT_DROPSHADOW_FAST\n");
            });
        if (!fast || *image_format != mlt_image_rgba || !cache) {
            reference(nullptr);
        } else {
            FastKey key;
            key.frame = qimg.size();
            key.region = region;
            key.box = box.translated(-region.topLeft());
            key.color = (quint32(color.r) << 24) | (quint32(color.g) << 16) | (quint32(color.b) << 8) | color.a;
            key.radius = radius;
            key.x = x;
            key.y = y;
            std::shared_ptr<const FastData> fd;
            {
                std::lock_guard<std::mutex> lock(cache->mutex);
                fd = cache->fast;
            }
            const bool match = fd && fd->key == key && rect_alpha_equal(qimg, box, fd->alpha);
            if (match && fast == 1) {
                fast_apply(*fd, qimg, region.topLeft());
                std::lock_guard<std::mutex> lock(cache->mutex);
                ++cache->fast_hits;
                if (cache->fast == fd)
                    ++cache->fast_used;
            } else {
                bool fill = false;
                if (!match) {
                    std::lock_guard<std::mutex> lock(cache->mutex);
                    ++cache->fast_misses;
                    if (cache->skip > 0)
                        --cache->skip;
                    else
                        fill = true;
                }
                QImage input; // the region's input
                if (match || fill)
                    input = qimg.copy(region);
                EffectInfo info;
                reference(fill ? &info : nullptr);
                const QImage out(qimg.constScanLine(region.y()) + region.x() * 4,
                                 region.width(),
                                 region.height(),
                                 qimg.bytesPerLine(),
                                 QImage::Format_RGBA8888);
                const mlt_position fpos = mlt_frame_get_position(frame);
                if (match) {
                    // Verify: the frame keeps the reference output.
                    fast_apply(*fd, input, QPoint());
                    const long n = fast_compare(input, out, fd.get(), fpos, "MISMATCH");
                    std::lock_guard<std::mutex> lock(cache->mutex);
                    ++cache->verified;
                    ++cache->fast_hits;
                    if (n) {
                        ++cache->mismatched;
                        mlt_log_error(nullptr,
                                      "[filter dropshadow] dropshadow-fast verify: frame %d: %ld pixels differ\n",
                                      int(fpos),
                                      n);
                    } else {
                        ++cache->identical;
                    }
                    if (cache->verified % 100 == 1)
                        fast_summary(*cache, MLT_LOG_ERROR);
                } else if (fill) {
                    std::vector<uint8_t> alpha;
                    rect_alpha(input, key.box, alpha);
                    auto nfd = fast_build(key, alpha, info, out);
                    long n = -1;
                    if (nfd) {
                        fast_apply(*nfd, input, QPoint());
                        n = fast_compare(input, out, nfd.get(), fpos, fast == 2 ? "self-check" : nullptr);
                    }
                    std::lock_guard<std::mutex> lock(cache->mutex);
                    ++cache->fills;
                    const bool wasted = cache->fast && cache->fast_used == 0;
                    if (n == 0) {
                        cache->fast = std::move(nfd);
                        cache->fast_used = 0;
                    } else {
                        ++cache->rejects;
                        if (n > 0)
                            mlt_log_warning(nullptr,
                                            "[filter dropshadow] dropshadow-fast: frame %d: replay differs from the "
                                            "reference in %ld pixels, not used\n",
                                            int(fpos),
                                            n);
                    }
                    if (n != 0 || wasted) {
                        cache->backoff = cache->backoff ? std::min(cache->backoff * 2, 64) : 1;
                        cache->skip = cache->backoff;
                    } else {
                        cache->backoff = 0;
                    }
                }
            }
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
        if (c->fast_hits || c->fast_misses)
            fast_summary(*c, c->verified ? MLT_LOG_ERROR : MLT_LOG_DEBUG);
        delete c;
    });

    return filter;
}

} // extern "C"
