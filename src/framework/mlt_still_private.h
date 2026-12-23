/**
 * \file mlt_still_private.h
 * \brief movit keeps the texture of an unchanged picture (MLT_STILL_UPLOAD_ONCE=0 turns it off)
 *
 * Shared by the framework and the qt and movit modules; not part of the API.
 *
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

#ifndef MLT_STILL_PRIVATE_H
#define MLT_STILL_PRIVATE_H

#include <stdlib.h>
#include <string.h>

/* Frame properties. The producer sets the first two: an identity for the content of the
 * "image" buffer it put on the frame, and the destructor it gave that buffer. A buffer
 * that replaces it has another destructor, which voids the identity. */
#define MLT_STILL_TAG "_mlt_still_tag"
#define MLT_STILL_RELEASE "_mlt_still_release"
/* Set once something may write into the image in place; never cleared. */
#define MLT_STILL_DIRTY "_mlt_still_dirty"

static inline int mlt_still_upload_once(void)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *value = getenv("MLT_STILL_UPLOAD_ONCE");
        enabled = !value || strcmp(value, "0");
    }
    return enabled;
}

/* Whether the get_image of this filter or transition never writes into an image that it
 * was given. Many CPU services write in place without asking for a writable image, so
 * only the movit services and the normalisers that allocate a new image are trusted. */
static inline int mlt_still_keeps_pixels(const char *id)
{
    return id
           && (!strncmp(id, "movit.", 6) || !strcmp(id, "color_transform")
               || !strcmp(id, "deinterlace") || !strcmp(id, "avdeinterlace")
               || !strcmp(id, "fieldorder"));
}

#endif
