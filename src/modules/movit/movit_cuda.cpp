/*
 * movit_cuda.cpp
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

#include "movit_cuda.h"
#include "filter_glsl_manager.h"
#include <effect_chain.h>
#include <framework/mlt_cuda_surface.h>

bool movit_cuda_is_surface(mlt_frame frame)
{
    const char *type = mlt_properties_get(MLT_FRAME_PROPERTIES(frame), "mlt_image_private");
    return type && !strcmp(type, MLT_CUDA_IMAGE);
}

int movit_cuda_read_back(mlt_frame frame, uint8_t **image, mlt_image_format *format)
{
    mlt_properties properties = MLT_FRAME_PROPERTIES(frame);
    mlt_cuda_surface surface = (mlt_cuda_surface) *image;
    int width = mlt_properties_get_int(properties, "width");
    int height = mlt_properties_get_int(properties, "height");
    int size = mlt_image_format_size(mlt_image_yuv420p10, width, height, NULL);
    uint8_t *buffer = (uint8_t *) mlt_pool_alloc(size);

    if (!surface || !buffer || surface->download(surface, buffer)) {
        mlt_log_error(NULL, "[movit cuda] failed to read a CUDA frame back\n");
        mlt_pool_release(buffer);
        return 1;
    }
    // The surface itself is owned through MLT_CUDA_SURFACE, so other frames sharing it stay valid.
    mlt_frame_set_image(frame, buffer, size, mlt_pool_release);
    mlt_properties_set_int(properties, "format", mlt_image_yuv420p10);
    *image = buffer;
    *format = mlt_image_yuv420p10;
    return 0;
}

#ifndef HAVE_FFNVCODEC

bool movit_cuda_render(GlslManager *, movit::EffectChain *, mlt_frame, int, int, uint8_t **)
{
    return false;
}

void movit_cuda_close() {}

#else

#include "movit_cuda_shaders.h"
#include <ffnvcodec/dynlink_loader.h>

// Used by the one GL thread only.
static struct
{
    mlt_cuda_target target; // referenced while there are GL or CUDA resources for it
    CudaFunctions *cu;
    GLuint programs[2];
    GLuint textures[2]; // P010 luma (R16UI) and chroma (RG16UI, half size)
    GLuint vao;
    CUgraphicsResource resources[2];
    bool failed;
} state;

static GLuint compile_program(const char *fragment)
{
    GLuint program = glCreateProgram();
    const char *sources[2] = {movit_cuda_vertex_shader, fragment};
    const GLenum types[2] = {GL_VERTEX_SHADER, GL_FRAGMENT_SHADER};
    for (int i = 0; i < 2; ++i) {
        GLuint shader = glCreateShader(types[i]);
        GLint ok = GL_FALSE;
        glShaderSource(shader, 1, &sources[i], NULL);
        glCompileShader(shader);
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (ok)
            glAttachShader(program, shader);
        glDeleteShader(shader);
        if (!ok) {
            glDeleteProgram(program);
            return 0;
        }
    }
    GLint ok = GL_FALSE;
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        glDeleteProgram(program);
        return 0;
    }
    return program;
}

// movit aborts on a pending GL error, so none of ours may be left behind.
static bool gl_ok()
{
    bool ok = true;
    while (glGetError() != GL_NO_ERROR)
        ok = false;
    return ok;
}

// The encoder's CUDA device must be the one behind the current GL context.
static bool gl_is_on_device(int device)
{
    unsigned int count = 0;
    CUdevice devices[8];
    if (state.cu->cuGLGetDevices(&count, devices, 8, CU_GL_DEVICE_LIST_ALL) != CUDA_SUCCESS)
        return false;
    for (unsigned int i = 0; i < count && i < 8; ++i)
        if (devices[i] == device)
            return true;
    return false;
}

static bool create_resources(mlt_cuda_target target)
{
    if (!gl_is_on_device(target->device)) {
        mlt_log_warning(NULL, "[movit cuda] OpenGL is not on the encoder's CUDA device\n");
        return false;
    }

    state.programs[0] = compile_program(movit_cuda_luma_shader);
    state.programs[1] = compile_program(movit_cuda_chroma_shader);
    if (!state.programs[0] || !state.programs[1])
        return false;

    glGenVertexArrays(1, &state.vao);
    glGenTextures(2, state.textures);
    for (int i = 0; i < 2; ++i) {
        glBindTexture(GL_TEXTURE_2D, state.textures[i]);
        glTexImage2D(GL_TEXTURE_2D,
                     0,
                     i ? GL_RG16UI : GL_R16UI,
                     target->width >> i,
                     target->height >> i,
                     0,
                     i ? GL_RG_INTEGER : GL_RED_INTEGER,
                     GL_UNSIGNED_SHORT,
                     NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    if (!gl_ok())
        return false;

    for (int i = 0; i < 2; ++i)
        if (state.cu->cuGraphicsGLRegisterImage(&state.resources[i],
                                                state.textures[i],
                                                GL_TEXTURE_2D,
                                                CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY)
            != CUDA_SUCCESS) {
            state.resources[i] = NULL;
            return false;
        }
    return true;
}

static bool setup(mlt_cuda_target target)
{
    if (state.target == target)
        return !state.failed;

    movit_cuda_close();
    target->ref(target);
    state.target = target;
    state.failed = true;

    CUcontext dummy;
    if (!cuda_load_functions(&state.cu, NULL)
        && state.cu->cuCtxPushCurrent((CUcontext) target->context) == CUDA_SUCCESS) {
        state.failed = !create_resources(target);
        state.cu->cuCtxPopCurrent(&dummy);
    }
    gl_ok();
    if (state.failed)
        mlt_log_warning(NULL, "[movit cuda] initialisation failed; reading frames back instead\n");
    else
        mlt_log_info(NULL, "[movit cuda] frames go to the encoder on the GPU\n");
    return !state.failed;
}

// Fill the two P010 textures from the YCbCr 4:4:4 texture.
static bool convert_to_p010(GLuint source, GLuint fbo, int width, int height)
{
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glBindVertexArray(state.vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, source);
    glDisable(GL_BLEND);
    for (int i = 0; i < 2; ++i) {
        glFramebufferTexture2D(GL_FRAMEBUFFER,
                               GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D,
                               state.textures[i],
                               0);
        glViewport(0, 0, width >> i, height >> i);
        glUseProgram(state.programs[i]);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindVertexArray(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    return gl_ok();
}

// Queue the device to device copy; the surface's event tells the consumer when it is done.
// Unmapping orders it before any later GL write to the textures.
static bool copy_to_surface(mlt_cuda_surface surface, int width, int height)
{
    CUcontext dummy;
    if (state.cu->cuCtxPushCurrent((CUcontext) state.target->context) != CUDA_SUCCESS)
        return false;

    bool ok = state.cu->cuGraphicsMapResources(2, state.resources, NULL) == CUDA_SUCCESS;
    if (ok) {
        for (int i = 0; ok && i < 2; ++i) {
            CUDA_MEMCPY2D copy = {};
            copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = (CUdeviceptr) surface->data[i];
            copy.dstPitch = surface->pitch[i];
            copy.WidthInBytes = width * 2;
            copy.Height = height >> i;
            ok = state.cu->cuGraphicsSubResourceGetMappedArray(&copy.srcArray,
                                                               state.resources[i],
                                                               0,
                                                               0)
                     == CUDA_SUCCESS
                 && state.cu->cuMemcpy2DAsync(&copy, NULL) == CUDA_SUCCESS;
        }
        ok = state.cu->cuGraphicsUnmapResources(2, state.resources, NULL) == CUDA_SUCCESS && ok;
    }
    // Also after a failed copy, so that nothing still writes to the surface when it is reused.
    ok = state.cu->cuEventRecord((CUevent) surface->event, NULL) == CUDA_SUCCESS && ok;
    state.cu->cuCtxPopCurrent(&dummy);
    return ok;
}

bool movit_cuda_render(GlslManager *glsl,
                       movit::EffectChain *chain,
                       mlt_frame frame,
                       int width,
                       int height,
                       uint8_t **image)
{
    mlt_cuda_target target = (mlt_cuda_target) glsl->get_data(MLT_CUDA_TARGET);
    mlt_properties properties = MLT_FRAME_PROPERTIES(frame);

    if (!target || width != target->width || height != target->height
        || mlt_properties_get_int(properties, "full_range") != target->full_range || !setup(target))
        return false;

    // May wait for the encoder to free a surface.
    mlt_cuda_surface surface = target->acquire(target);
    if (!surface)
        return false;

    glsl_texture texture = glsl->get_texture(width, height, GL_RGBA16);
    if (!texture) {
        surface->release(surface);
        return false;
    }

    GLuint fbo;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture->texture, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    chain->render_to_fbo(fbo, width, height);

    bool ok = convert_to_p010(texture->texture, fbo, width, height)
              && copy_to_surface(surface, width, height);
    glDeleteFramebuffers(1, &fbo);
    // Unlike the read-back paths, nothing needs the 4:4:4 texture after this.
    GlslManager::release_texture(texture);

    if (!ok) {
        mlt_log_error(NULL, "[movit cuda] failed; reading frames back instead\n");
        state.failed = true;
        surface->release(surface);
        return false;
    }

    mlt_properties_set_data(properties,
                            MLT_CUDA_SURFACE,
                            surface,
                            0,
                            (mlt_destructor) surface->release,
                            NULL);
    mlt_frame_set_image(frame, (uint8_t *) surface, 0, NULL);
    mlt_properties_set(properties, "mlt_image_private", MLT_CUDA_IMAGE);
    *image = (uint8_t *) surface;
    return true;
}

void movit_cuda_close()
{
    if (!state.target)
        return;
    CUcontext dummy;
    if (state.cu && state.cu->cuCtxPushCurrent((CUcontext) state.target->context) == CUDA_SUCCESS) {
        for (int i = 0; i < 2; ++i)
            if (state.resources[i])
                state.cu->cuGraphicsUnregisterResource(state.resources[i]);
        state.cu->cuCtxPopCurrent(&dummy);
    }
    for (int i = 0; i < 2; ++i)
        if (state.programs[i])
            glDeleteProgram(state.programs[i]);
    if (state.textures[0])
        glDeleteTextures(2, state.textures);
    if (state.vao)
        glDeleteVertexArrays(1, &state.vao);
    cuda_free_functions(&state.cu);
    state.target->unref(state.target);
    state = {};
}

#endif // HAVE_FFNVCODEC
