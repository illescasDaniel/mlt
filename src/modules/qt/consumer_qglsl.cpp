/*
 * consumer_qglsl.cpp
 * Copyright (C) 2012-2023 Meltytech, LLC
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
#include <framework/mlt.h>
#include <framework/mlt_cuda_surface.h>
#include <QApplication>
#include <QtGlobal>

#include <QOffscreenSurface>
#include <QOpenGLContext>
#include <QThread>

#include <cstdlib>
#include <cstring>

typedef void *(*thread_function_t)(void *);

class RenderThread : public QThread
{
public:
    RenderThread(thread_function_t function, void *data)
        : QThread(0)
        , m_function(function)
        , m_data(data)
        , m_context(new QOpenGLContext)
        , m_surface(new QOffscreenSurface)
    {
        QSurfaceFormat format;
        format.setProfile(QSurfaceFormat::CoreProfile);
        format.setMajorVersion(3);
        format.setMinorVersion(2);
        format.setDepthBufferSize(0);
        format.setStencilBufferSize(0);
        m_context->setFormat(format);
        m_context->create();
        m_context->moveToThread(this);
        m_surface->setFormat(format);
        m_surface->create();
    }
    ~RenderThread() { m_surface->destroy(); }

protected:
    void run()
    {
        Q_ASSERT(m_context->isValid());
        m_context->makeCurrent(m_surface.get());
        m_function(m_data);
        m_context->doneCurrent();
    }

private:
    thread_function_t m_function;
    void *m_data;
    std::unique_ptr<QOpenGLContext> m_context;
    std::unique_ptr<QOffscreenSurface> m_surface;
};

static void onThreadCreate(mlt_properties owner, mlt_consumer self, mlt_event_data event_data)
{
    Q_UNUSED(owner)
    mlt_event_data_thread *t = (mlt_event_data_thread *) mlt_event_data_to_object(event_data);
    auto thread = new RenderThread((thread_function_t) t->function, t->data);
    *t->thread = thread;
    thread->start();
}

static void onThreadJoin(mlt_properties owner, mlt_consumer self, mlt_event_data event_data)
{
    Q_UNUSED(owner)
    Q_UNUSED(self)
    auto threadData = (mlt_event_data_thread *) mlt_event_data_to_object(event_data);
    if (threadData && threadData->thread) {
        auto thread = (RenderThread *) *threadData->thread;
        if (thread) {
            thread->quit();
            thread->wait();
            qApp->processEvents();
            delete thread;
        }
    }
}

static void onThreadStarted(mlt_properties owner, mlt_consumer consumer)
{
    mlt_service service = MLT_CONSUMER_SERVICE(consumer);
    mlt_properties properties = MLT_CONSUMER_PROPERTIES(consumer);
    mlt_filter filter = (mlt_filter) mlt_properties_get_data(properties, "glslManager", NULL);
    mlt_properties filter_properties = MLT_FILTER_PROPERTIES(filter);

    mlt_log_debug(service, "%s\n", __FUNCTION__);
    {
        mlt_events_fire(filter_properties, "init glsl", mlt_event_data_none());
        if (!mlt_properties_get_int(filter_properties, "glsl_supported")) {
            mlt_log_fatal(service,
                          "OpenGL Shading Language rendering is not supported on this machine.\n");
            mlt_events_fire(properties, "consumer-fatal-error", mlt_event_data_none());
        }
    }
}

// Ask the frame about to be rendered to stop the Movit read-back
// at yuv444p10 and leave the 444 -> 420 conversion to the encoding consumer's own thread, off
// the GL render thread (see mlt_frame_get_image). Only when there is exactly one nested consumer
// and it wants yuv420p10, so the conversion it runs on the clone is exactly the one skipped here.
static bool deferredReadbackEnabled()
{
    return true;
}

// MLT_MOVIT_CUDA_ENCODE: tell movit where the encoder wants this frame on the GPU, if the only
// nested consumer asks for that. A paused frame only tells the consumer to stop: not worth a surface.
static void handCudaTargetToMovit(mlt_properties properties, mlt_frame frame)
{
    if (!mlt_cuda_encode_enabled())
        return;
    mlt_consumer nested = (mlt_consumer) mlt_properties_get_data(properties, "0.consumer", NULL);
    mlt_filter filter = (mlt_filter) mlt_properties_get_data(properties, "glslManager", NULL);
    void *target = NULL;
    if (nested && !mlt_properties_get_data(properties, "1.consumer", NULL)
        && mlt_properties_get_double(MLT_FRAME_PROPERTIES(frame), "_speed") != 0.0)
        target = mlt_properties_get_data(MLT_CONSUMER_PROPERTIES(nested), MLT_CUDA_TARGET, NULL);
    mlt_properties_set_data(MLT_FILTER_PROPERTIES(filter), MLT_CUDA_TARGET, target, 0, NULL, NULL);
}

static void onFrameRender(mlt_properties owner, mlt_consumer consumer, mlt_event_data event_data)
{
    Q_UNUSED(owner)
    mlt_frame frame = mlt_event_data_to_frame(event_data);
    if (!frame)
        return;
    mlt_properties properties = MLT_CONSUMER_PROPERTIES(consumer);
    handCudaTargetToMovit(properties, frame);
    mlt_consumer nested = (mlt_consumer) mlt_properties_get_data(properties, "0.consumer", NULL);
    if (!nested || mlt_properties_get_data(properties, "1.consumer", NULL))
        return;
    const char *format = mlt_properties_get(MLT_CONSUMER_PROPERTIES(nested), "mlt_image_format");
    if (format && !strcmp(format, "yuv420p10"))
        mlt_properties_set_int(MLT_FRAME_PROPERTIES(frame), "_movit_defer_420", 2); // 2 = top level
}

static void onThreadStopped(mlt_properties owner, mlt_consumer consumer)
{
    mlt_properties properties = MLT_CONSUMER_PROPERTIES(consumer);
    mlt_filter filter = (mlt_filter) mlt_properties_get_data(properties, "glslManager", NULL);
    mlt_events_fire(MLT_FILTER_PROPERTIES(filter), "close glsl", mlt_event_data_none());
}

extern "C" {

mlt_consumer consumer_qglsl_init(mlt_profile profile,
                                 mlt_service_type type,
                                 const char *id,
                                 char *arg)
{
    mlt_consumer consumer = mlt_factory_consumer(profile, "multi", arg);
    if (consumer) {
        mlt_filter filter = mlt_factory_filter(profile, "glsl.manager", 0);
        if (filter) {
            mlt_properties properties = MLT_CONSUMER_PROPERTIES(consumer);
            mlt_properties_set_data(properties,
                                    "glslManager",
                                    filter,
                                    0,
                                    (mlt_destructor) mlt_filter_close,
                                    NULL);
            // The CUDA surfaces are few: do not wait for a full queue before the first frame goes out.
            if (mlt_cuda_encode_enabled())
                mlt_properties_set_int(properties, "prefill", 1);
            mlt_events_register(properties, "consumer-cleanup");
            mlt_events_listen(properties,
                              consumer,
                              "consumer-thread-started",
                              (mlt_listener) onThreadStarted);
            mlt_events_listen(properties,
                              consumer,
                              "consumer-thread-stopped",
                              (mlt_listener) onThreadStopped);
            if (deferredReadbackEnabled())
                mlt_events_listen(properties,
                                  consumer,
                                  "consumer-frame-render",
                                  (mlt_listener) onFrameRender);
            if (!createQApplicationIfNeeded(MLT_CONSUMER_SERVICE(consumer))) {
                mlt_filter_close(filter);
                mlt_consumer_close(consumer);
                return NULL;
            }
            mlt_events_listen(properties,
                              consumer,
                              "consumer-thread-create",
                              (mlt_listener) onThreadCreate);
            mlt_events_listen(properties,
                              consumer,
                              "consumer-thread-join",
                              (mlt_listener) onThreadJoin);
            qApp->processEvents();
            return consumer;
        }
        mlt_consumer_close(consumer);
    }
    return NULL;
}
}
