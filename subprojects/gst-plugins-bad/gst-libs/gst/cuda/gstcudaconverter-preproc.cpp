/* GStreamer
 * Copyright (C) 2022 Seungha Yang <seungha@centricular.com>
 * Copyright (C) 2026 Nirbheek Chauhan <nirbheek.chauhan@gmail.com>
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 51 Franklin St, Fifth Floor,
 * Boston, MA 02110-1301, USA.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "gstcudaconverter-preproc.h"
#include "gstcudaconverter-private.h"
#include <gst/cuda/gstcuda-private.h>
#include <algorithm>
#include <math.h>
#include <string.h>
#include <string>
#include <vector>
#include "kernel/gstcudaconverter-unpack.cu"
#include "kernel/gstcudaconverter-lanczos.cu"

#define GST_CAT_DEFAULT gst_cuda_converter_debug

struct GstCudaLanczosAxis
{
  guint32 offsets;
  guint32 weights;
  guint32 taps;
};

struct GstCudaLanczosParameters
{
  guint32 direction;
  GstCudaLanczosAxis horizontal[GST_VIDEO_MAX_COMPONENTS];
  GstCudaLanczosAxis vertical[GST_VIDEO_MAX_COMPONENTS];
};

static_assert (GST_VIDEO_MAX_COMPONENTS == 4,
    "GstCudaLanczosParameters layout assumes 4 planes");

struct GstCudaLanczosParamKey
{
  GstVideoFormat format = GST_VIDEO_FORMAT_UNKNOWN;
  GstVideoOrientationMethod direction = GST_VIDEO_ORIENTATION_IDENTITY;
  GstVideoResamplerMethod chroma_method = GST_VIDEO_RESAMPLER_METHOD_LINEAR;
  guint n_planes = 0;
  guint src_w[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint src_h[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_w[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_h[GST_VIDEO_MAX_COMPONENTS] = { 0, };

  bool operator== (const GstCudaLanczosParamKey & other) const
  {
    if (format != other.format || direction != other.direction ||
        chroma_method != other.chroma_method || n_planes != other.n_planes)
      return false;
    for (guint i = 0; i < n_planes; i++) {
      if (src_w[i] != other.src_w[i] || src_h[i] != other.src_h[i] ||
          dst_w[i] != other.dst_w[i] || dst_h[i] != other.dst_h[i])
        return false;
    }
    return true;
  }
};

struct GstCudaConverterPreprocPrivate
{
  GstVideoInfo in_info;
  GstVideoInfo out_info;
  GstVideoInfo texture_info;

  GstCudaMemory *fallback_mem = nullptr;
  GstCudaStream *alloc_stream = nullptr;
  GstCudaStream *last_stream = nullptr;
  /* A NULL stream can also have pending work */
  gboolean fallback_pending = FALSE;
  gboolean lanczos_pending = FALSE;

  CUmodule unpack_module = nullptr;
  CUfunction unpack_func = nullptr;

  CUmodule lanczos_module = nullptr;
  CUfunction lanczos_func = nullptr;
  CUfunction fill_border_func = nullptr;
  CUdeviceptr lanczos_params_dev = 0;
  gsize lanczos_params_cap = 0;
  guint32 lanczos_params_size = 0;
  std::vector<guint8> lanczos_params_host;
  GstCudaLanczosParamKey lanczos_key;
  gboolean lanczos_key_valid = FALSE;
  GstCudaMemory *lanczos_tmp_mem = nullptr;
};

struct _GstCudaConverterPreproc
{
  GstObject parent;

  GstCudaContext *context;
  GstCudaConverterPreprocPrivate *priv;
};

static void gst_cuda_converter_preproc_finalize (GObject * object);

#define gst_cuda_converter_preproc_parent_class parent_class
G_DEFINE_TYPE (GstCudaConverterPreproc, gst_cuda_converter_preproc,
    GST_TYPE_OBJECT);

static void
gst_cuda_converter_preproc_class_init (GstCudaConverterPreprocClass *
    klass)
{
  auto object_class = G_OBJECT_CLASS (klass);

  object_class->finalize = gst_cuda_converter_preproc_finalize;
}

static void
gst_cuda_converter_preproc_init (GstCudaConverterPreproc * self)
{
  self->priv = new GstCudaConverterPreprocPrivate ();
}

/* Called with the converter context current */
static gboolean
gst_cuda_converter_preproc_drain_pending (GstCudaConverterPreprocPrivate * priv)
{
  if (!priv->fallback_pending && !priv->lanczos_pending)
    return TRUE;

  auto stream = gst_cuda_stream_get_handle (priv->last_stream);
  if (!gst_cuda_result (CuStreamSynchronize (stream)))
    return FALSE;

  if (priv->fallback_pending) {
    /* The allocator already synchronized the allocation. All subsequent
     * accesses to this memory were submitted on the execution stream */
    GST_MEMORY_FLAG_UNSET (priv->fallback_mem,
        GST_CUDA_MEMORY_TRANSFER_NEED_SYNC);
    priv->fallback_pending = FALSE;
  }

  priv->lanczos_pending = FALSE;
  return TRUE;
}

static gboolean
gst_cuda_converter_preproc_set_stream (GstCudaConverterPreprocPrivate * priv,
    GstCudaStream * stream)
{
  if (priv->last_stream == stream)
    return TRUE;

  if (!gst_cuda_converter_preproc_drain_pending (priv))
    return FALSE;

  gst_clear_cuda_stream (&priv->last_stream);
  if (stream)
    priv->last_stream = gst_cuda_stream_ref (stream);

  return TRUE;
}

static void
gst_cuda_converter_preproc_finalize (GObject * object)
{
  auto self = GST_CUDA_CONVERTER_PREPROC (object);
  auto priv = self->priv;

  if (self->context && gst_cuda_context_push (self->context)) {
    gst_cuda_converter_preproc_drain_pending (priv);

    if (priv->lanczos_params_dev) {
      CuMemFree (priv->lanczos_params_dev);
      priv->lanczos_params_dev = 0;
      priv->lanczos_params_cap = 0;
      priv->lanczos_params_size = 0;
      priv->lanczos_key_valid = FALSE;
    }

    if (priv->lanczos_module) {
      CuModuleUnload (priv->lanczos_module);
      priv->lanczos_module = nullptr;
    }

    if (priv->unpack_module) {
      CuModuleUnload (priv->unpack_module);
      priv->unpack_module = nullptr;
    }

    gst_cuda_context_pop (nullptr);
  }

  if (priv->lanczos_tmp_mem) {
    gst_memory_unref ((GstMemory *) priv->lanczos_tmp_mem);
    priv->lanczos_tmp_mem = nullptr;
  }

  if (priv->fallback_mem) {
    gst_memory_unref ((GstMemory *) priv->fallback_mem);
    priv->fallback_mem = nullptr;
  }

  gst_clear_cuda_stream (&priv->last_stream);
  gst_clear_cuda_stream (&priv->alloc_stream);
  gst_clear_object (&self->context);
  delete priv;

  G_OBJECT_CLASS (parent_class)->finalize (object);
}

GstCudaConverterPreproc *
gst_cuda_converter_preproc_new (GstCudaContext * context,
    const GstVideoInfo * in_info, const GstVideoInfo * out_info,
    GstCudaStream * alloc_stream)
{
  g_return_val_if_fail (GST_IS_CUDA_CONTEXT (context), nullptr);
  g_return_val_if_fail (in_info != nullptr, nullptr);
  g_return_val_if_fail (out_info != nullptr, nullptr);

  auto self = (GstCudaConverterPreproc *)
      g_object_new (GST_TYPE_CUDA_CONVERTER_PREPROC, nullptr);
  gst_object_ref_sink (self);

  auto priv = self->priv;
  self->context = (GstCudaContext *) gst_object_ref (context);
  priv->in_info = *in_info;
  priv->out_info = *out_info;
  priv->texture_info = *in_info;
  if (alloc_stream)
    priv->alloc_stream = gst_cuda_stream_ref (alloc_stream);

  std::string unpack_name;
  /* 3-channel RGB and 10-bit packed RGB must be unpacked for texture sampling */
  switch (GST_VIDEO_INFO_FORMAT (in_info)) {
    case GST_VIDEO_FORMAT_RGB:
      gst_video_info_set_format (&priv->texture_info,
          GST_VIDEO_FORMAT_RGBx, GST_VIDEO_INFO_WIDTH (in_info),
          GST_VIDEO_INFO_HEIGHT (in_info));
      unpack_name = "GstCudaConverterUnpack_RGB_RGBx";
      break;
    case GST_VIDEO_FORMAT_BGR:
      gst_video_info_set_format (&priv->texture_info,
          GST_VIDEO_FORMAT_BGRx, GST_VIDEO_INFO_WIDTH (in_info),
          GST_VIDEO_INFO_HEIGHT (in_info));
      unpack_name = "GstCudaConverterUnpack_RGB_RGBx";
      break;
    case GST_VIDEO_FORMAT_RGB10A2_LE:
      gst_video_info_set_format (&priv->texture_info,
          GST_VIDEO_FORMAT_ARGB64, GST_VIDEO_INFO_WIDTH (in_info),
          GST_VIDEO_INFO_HEIGHT (in_info));
      unpack_name = "GstCudaConverterUnpack_RGB10A2_ARGB64";
      break;
    case GST_VIDEO_FORMAT_BGR10A2_LE:
      gst_video_info_set_format (&priv->texture_info,
          GST_VIDEO_FORMAT_ARGB64, GST_VIDEO_INFO_WIDTH (in_info),
          GST_VIDEO_INFO_HEIGHT (in_info));
      unpack_name = "GstCudaConverterUnpack_BGR10A2_ARGB64";
      break;
    default:
      break;
  }

  if (!unpack_name.empty ()) {
    guint cuda_device;
    g_object_get (self->context, "cuda-device-id", &cuda_device, nullptr);

    if (!gst_cuda_context_push (self->context)) {
      GST_ERROR_OBJECT (self, "Couldn't push context");
      gst_object_unref (self);
      return nullptr;
    }

    const char *func_name = unpack_name.c_str ();
    gboolean ret = gst_cuda_converter_load_kernels (GST_OBJECT_CAST (self),
        cuda_device, "GstCudaConverterUnpack", &func_name, 1,
        GstCudaConverterUnpack_str, nullptr, 0, &priv->unpack_module,
        &priv->unpack_func);

    gst_cuda_context_pop (nullptr);

    if (!ret) {
      gst_object_unref (self);
      return nullptr;
    }
  }

  return self;
}

void
gst_cuda_converter_preproc_get_texture_info (GstCudaConverterPreproc *
    self, GstVideoInfo * texture_info)
{
  g_return_if_fail (GST_IS_CUDA_CONVERTER_PREPROC (self));
  g_return_if_fail (texture_info != nullptr);

  *texture_info = self->priv->texture_info;
}

static gboolean
gst_cuda_converter_preproc_ensure_fallback (GstCudaConverterPreproc *
    self, GstCudaMemory * cmem, GstCudaStream * stream)
{
  auto priv = self->priv;

  if (!gst_cuda_converter_preproc_set_stream (priv, stream))
    return FALSE;

  if (!priv->fallback_mem) {
    GstVideoInfo info;
    gst_video_info_set_format (&info,
        GST_VIDEO_INFO_FORMAT (&priv->texture_info), cmem->info.width,
        cmem->info.height);
    if (priv->alloc_stream) {
      priv->fallback_mem =
          (GstCudaMemory *) gst_cuda_allocator_alloc_stream_ordered (nullptr,
          self->context, priv->alloc_stream, &info);
    } else {
      priv->fallback_mem =
          (GstCudaMemory *) gst_cuda_allocator_alloc (nullptr,
          self->context, nullptr, &info);
    }

    if (!priv->fallback_mem) {
      GST_ERROR_OBJECT (self, "Couldn't create fallback memory");
      return FALSE;
    }
  }

  return TRUE;
}

static gboolean
gst_cuda_converter_preproc_unpack_rgb (GstCudaConverterPreproc * self,
    GstVideoFrame * src_frame, CUstream stream)
{
  auto priv = self->priv;
  CUdeviceptr src, dst;
  gint width, height, src_stride, dst_stride;
  CUresult ret;
  gpointer args[] = { &src, &dst,
    &width, &height, &src_stride, &dst_stride
  };

  GstMapInfo map;
  if (!gst_memory_map ((GstMemory *) priv->fallback_mem, &map,
          GST_MAP_WRITE_CUDA)) {
    GST_ERROR_OBJECT (self, "Couldn't map unpack buffer");
    return FALSE;
  }

  dst = (CUdeviceptr) map.data;

  src = (CUdeviceptr) GST_VIDEO_FRAME_PLANE_DATA (src_frame, 0);
  width = GST_VIDEO_FRAME_WIDTH (src_frame);
  height = GST_VIDEO_FRAME_HEIGHT (src_frame);
  src_stride = GST_VIDEO_FRAME_PLANE_STRIDE (src_frame, 0);
  dst_stride = priv->fallback_mem->info.stride[0];

  ret = CuLaunchKernel (priv->unpack_func, DIV_UP (width, CUDA_BLOCK_X),
      DIV_UP (height, CUDA_BLOCK_Y), 1, CUDA_BLOCK_X, CUDA_BLOCK_Y, 1, 0,
      stream, args, nullptr);

  gst_memory_unmap ((GstMemory *) priv->fallback_mem, &map);

  if (!gst_cuda_result (ret)) {
    GST_ERROR_OBJECT (self, "Couldn't unpack source RGB");
    return FALSE;
  }

  return TRUE;
}

static gboolean
gst_cuda_converter_preproc_copy_to_fallback (GstCudaConverterPreproc *
    self, GstVideoFrame * in_frame, CUstream stream, CUfilter_mode filter_mode,
    CUtexObject * texture)
{
  auto priv = self->priv;
  gboolean ret = FALSE;

  GstMapInfo map;
  if (!gst_memory_map ((GstMemory *) priv->fallback_mem,
          &map, GST_MAP_WRITE_CUDA)) {
    GST_ERROR_OBJECT (self, "Couldn't map fallback memory");
    return FALSE;
  }

  CUDA_MEMCPY2D params = { 0, };
  params.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  params.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  params.dstPitch = priv->fallback_mem->info.stride[0];

  for (guint i = 0; i < GST_VIDEO_FRAME_N_PLANES (in_frame); i++) {
    params.srcPitch = GST_VIDEO_FRAME_PLANE_STRIDE (in_frame, i);
    params.srcDevice = (CUdeviceptr) GST_VIDEO_FRAME_PLANE_DATA (in_frame, i);
    params.dstDevice = (CUdeviceptr)
        (((guint8 *) map.data) + priv->fallback_mem->info.offset[i]);
    params.WidthInBytes = GST_VIDEO_FRAME_COMP_WIDTH (in_frame, i)
        * GST_VIDEO_FRAME_COMP_PSTRIDE (in_frame, i);
    params.Height = GST_VIDEO_FRAME_COMP_HEIGHT (in_frame, i);

    auto cuda_ret = CuMemcpy2DAsync (&params, stream);
    if (!gst_cuda_result (cuda_ret)) {
      GST_ERROR_OBJECT (self, "Couldn't copy to fallback buffer");
      goto out;
    }

    if (!gst_cuda_memory_get_texture (priv->fallback_mem, i, filter_mode,
            &texture[i])) {
      GST_ERROR_OBJECT (self, "Couldn't get texture %d", i);
      goto out;
    }
  }

  ret = TRUE;

out:
  gst_memory_unmap ((GstMemory *) priv->fallback_mem, &map);
  return ret;
}

static gboolean
gst_cuda_converter_swaps_axes (GstVideoOrientationMethod direction)
{
  return direction == GST_VIDEO_ORIENTATION_90R ||
      direction == GST_VIDEO_ORIENTATION_90L ||
      direction == GST_VIDEO_ORIENTATION_UL_LR ||
      direction == GST_VIDEO_ORIENTATION_UR_LL;
}

static gboolean
gst_cuda_converter_get_lanczos_format_info (GstVideoFormat format,
    guint * n_planes, guint channels[GST_VIDEO_MAX_COMPONENTS],
    guint w_sub[GST_VIDEO_MAX_COMPONENTS],
    guint h_sub[GST_VIDEO_MAX_COMPONENTS],
    gboolean is_chroma[GST_VIDEO_MAX_COMPONENTS])
{
  for (guint i = 0; i < GST_VIDEO_MAX_COMPONENTS; i++) {
    channels[i] = 0;
    w_sub[i] = 0;
    h_sub[i] = 0;
    is_chroma[i] = FALSE;
  }

  switch (format) {
    case GST_VIDEO_FORMAT_NV12:
    case GST_VIDEO_FORMAT_NV21:
      *n_planes = 2;
      channels[0] = 1;
      channels[1] = 2;
      w_sub[1] = 1;
      h_sub[1] = 1;
      is_chroma[1] = TRUE;
      return TRUE;
    case GST_VIDEO_FORMAT_I420:
    case GST_VIDEO_FORMAT_YV12:
      *n_planes = 3;
      channels[0] = channels[1] = channels[2] = 1;
      w_sub[1] = w_sub[2] = 1;
      h_sub[1] = h_sub[2] = 1;
      is_chroma[1] = is_chroma[2] = TRUE;
      return TRUE;
    case GST_VIDEO_FORMAT_Y42B:
      *n_planes = 3;
      channels[0] = channels[1] = channels[2] = 1;
      w_sub[1] = w_sub[2] = 1;
      is_chroma[1] = is_chroma[2] = TRUE;
      return TRUE;
    case GST_VIDEO_FORMAT_Y444:
      *n_planes = 3;
      channels[0] = channels[1] = channels[2] = 1;
      is_chroma[1] = is_chroma[2] = TRUE;
      return TRUE;
    case GST_VIDEO_FORMAT_RGBA:
    case GST_VIDEO_FORMAT_BGRA:
    case GST_VIDEO_FORMAT_RGBx:
    case GST_VIDEO_FORMAT_BGRx:
    case GST_VIDEO_FORMAT_ARGB:
    case GST_VIDEO_FORMAT_ABGR:
    case GST_VIDEO_FORMAT_VUYA:
      *n_planes = 1;
      channels[0] = 4;
      return TRUE;
    case GST_VIDEO_FORMAT_RGBP:
    case GST_VIDEO_FORMAT_BGRP:
    case GST_VIDEO_FORMAT_GBR:
      *n_planes = 3;
      channels[0] = channels[1] = channels[2] = 1;
      return TRUE;
    case GST_VIDEO_FORMAT_GBRA:
      *n_planes = 4;
      channels[0] = channels[1] = channels[2] = channels[3] = 1;
      return TRUE;
    case GST_VIDEO_FORMAT_GRAY8:
      *n_planes = 1;
      channels[0] = 1;
      return TRUE;
    default:
      return FALSE;
  }
}

static void
gst_cuda_converter_get_border_plane_bytes (GstVideoFormat format, guint plane,
    const gfloat border_color[4], guint out[4])
{
  guint c0 =
      (guint) CLAMP ((gint) lrint ((double) border_color[0] * 255.0), 0, 255);
  guint c1 =
      (guint) CLAMP ((gint) lrint ((double) border_color[1] * 255.0), 0, 255);
  guint c2 =
      (guint) CLAMP ((gint) lrint ((double) border_color[2] * 255.0), 0, 255);
  guint c3 =
      (guint) CLAMP ((gint) lrint ((double) border_color[3] * 255.0), 0, 255);

  out[0] = out[1] = out[2] = out[3] = 0;

  switch (format) {
    case GST_VIDEO_FORMAT_NV12:
      if (plane == 0) {
        out[0] = c0;
      } else {
        out[0] = c1;
        out[1] = c2;
      }
      break;
    case GST_VIDEO_FORMAT_NV21:
      if (plane == 0) {
        out[0] = c0;
      } else {
        out[0] = c2;
        out[1] = c1;
      }
      break;
    case GST_VIDEO_FORMAT_I420:
    case GST_VIDEO_FORMAT_Y42B:
    case GST_VIDEO_FORMAT_Y444:
    case GST_VIDEO_FORMAT_RGBP:
      out[0] = (plane == 0) ? c0 : (plane == 1 ? c1 : c2);
      break;
    case GST_VIDEO_FORMAT_YV12:
      out[0] = (plane == 0) ? c0 : (plane == 1 ? c2 : c1);
      break;
    case GST_VIDEO_FORMAT_BGRP:
      out[0] = (plane == 0) ? c2 : (plane == 1 ? c1 : c0);
      break;
    case GST_VIDEO_FORMAT_GBR:
    case GST_VIDEO_FORMAT_GBRA:
      out[0] = (plane == 0) ? c1 : (plane == 1 ? c2 : (plane == 2 ? c0 : c3));
      break;
    case GST_VIDEO_FORMAT_RGBA:
      out[0] = c0;
      out[1] = c1;
      out[2] = c2;
      out[3] = c3;
      break;
    case GST_VIDEO_FORMAT_RGBx:
      out[0] = c0;
      out[1] = c1;
      out[2] = c2;
      out[3] = 255;
      break;
    case GST_VIDEO_FORMAT_BGRA:
      out[0] = c2;
      out[1] = c1;
      out[2] = c0;
      out[3] = c3;
      break;
    case GST_VIDEO_FORMAT_BGRx:
      out[0] = c2;
      out[1] = c1;
      out[2] = c0;
      out[3] = 255;
      break;
    case GST_VIDEO_FORMAT_ARGB:
      out[0] = c3;
      out[1] = c0;
      out[2] = c1;
      out[3] = c2;
      break;
    case GST_VIDEO_FORMAT_ABGR:
      out[0] = c3;
      out[1] = c2;
      out[2] = c1;
      out[3] = c0;
      break;
    case GST_VIDEO_FORMAT_VUYA:
      out[0] = c2;
      out[1] = c1;
      out[2] = c0;
      out[3] = c3;
      break;
    case GST_VIDEO_FORMAT_GRAY8:
    default:
      out[0] = c0;
      break;
  }
}

static double
lanczos_sinc (double x)
{
  if (x == 0.0)
    return 1.0;
  x *= G_PI;
  return sin (x) / x;
}

/* Computes 1D separable filter offsets and normalized weights for Lanczos-3
 * (a=3) with anti-aliasing on downscale, or triangular anti-alias (downscale) /
 * bilinear (upscale) for linear chroma resampling. */
static gboolean
lanczos_append_axis (guint in, guint out, gboolean use_lanczos,
    std::vector<guint8> & bytes, GstCudaLanczosAxis * axis)
{
  if (in == 0 || out == 0)
    return FALSE;

  if (in == 1) {
    gsize offset_size = static_cast < gsize > (out) * sizeof (guint32);
    gsize end =
        bytes.size () + offset_size + static_cast < gsize > (out) * sizeof (gfloat);
    if (end > G_MAXUINT32)
      return FALSE;
    axis->offsets = (guint32) bytes.size ();
    axis->weights = (guint32) (bytes.size () + offset_size);
    axis->taps = 1;
    bytes.resize (end);
    guint32 *offsets =
        reinterpret_cast < guint32 * >(bytes.data () + axis->offsets);
    gfloat *weights =
        reinterpret_cast < gfloat * >(bytes.data () + axis->weights);
    for (guint j = 0; j < out; j++) {
      offsets[j] = 0;
      weights[j] = 1.0f;
    }
    return TRUE;
  }

  const double a = 3.0;
  const double s = (double) in / out;
  const gboolean down = out < in;
  const gboolean bilinear = !use_lanczos && !down;
  std::vector < float >lut;
  float fscale, anchor;

  if (use_lanczos) {
    const int per_unit = 32;
    const int n = (int) (2 * a * per_unit + 1);
    lut.resize (n);
    for (int i = 0; i < n; i++) {
      float x = (float) (2 * a * (i - (n - 1) * 0.5f) / (n - 1));
      lut[i] = fabsf (x) >= a ? 0.0f :
          (float) (lanczos_sinc (x) * lanczos_sinc (x / a));
    }
    float radius = down ? (float) (a * s) : (float) a;
    float support = 2.0f * MAX ((float) a, radius);
    fscale = (n - 1) / support;
    anchor = support * 0.5f;
  } else {
    lut = { 0.0f, 1.0f, 0.0f };
    float radius = down ? (float) s : 1.0f;
    float support = MAX (1.0f, 2.0f * radius);
    fscale = (lut.size () - 1) / support;
    anchor = support * 0.5f;
  }
  const int n_coeffs = (int) lut.size ();

  int raw_taps = bilinear ? 2 : (int) ceilf ((n_coeffs - 1) / fscale);
  if (raw_taps < 1)
    raw_taps = 1;
  int taps = CLAMP (raw_taps, 1, (int) in);

  gsize offset_size = static_cast < gsize > (out) * sizeof (guint32);
  gsize tap_count = static_cast < gsize > (out) * taps;
  gsize end = bytes.size () + offset_size + tap_count * sizeof (gfloat);
  if (end > G_MAXUINT32)
    return FALSE;

  axis->offsets = (guint32) bytes.size ();
  axis->weights = (guint32) (bytes.size () + offset_size);
  axis->taps = taps;
  bytes.resize (end);
  guint32 *offsets =
      reinterpret_cast < guint32 * >(bytes.data () + axis->offsets);
  gfloat *weights =
      reinterpret_cast < gfloat * >(bytes.data () + axis->weights);

  int eval_taps = bilinear ? taps : raw_taps;
  std::vector < int >index (eval_taps);
  std::vector < float >coeff (eval_taps);
  std::vector < float >folded (taps);
  for (guint j = 0; j < out; j++) {
    if (bilinear) {
      float centre = (float) j * (float) s + 0.5f * (float) s - 0.5f;
      int s0 = (int) floorf (centre);
      float d = centre - s0;
      index[0] = s0;
      coeff[0] = 1.0f - d;
      if (taps > 1) {
        index[1] = s0 + 1;
        coeff[1] = d;
      } else {
        index[0] = 0;
        coeff[0] = 1.0f;
      }
    } else {
      float start_f = (float) j * (float) s + (0.5f * (float) s - 0.5f - anchor);
      int start = (int) ceilf (start_f);
      float f = (start - start_f) * fscale;
      for (int k = 0; k < eval_taps; k++) {
        float x = f + k * fscale;
        float v = 0.0f;
        if (x > -1.0f && x < n_coeffs) {
          int x0 = (int) floorf (x);
          int x1 = x0 + 1;
          float f0 = x0 < 0 ? 0.0f : lut[x0];
          float f1 = x1 >= n_coeffs ? 0.0f : lut[x1];
          v = f0 + (x - x0) * (f1 - f0);
        }
        index[k] = start + k;
        coeff[k] = v;
      }
    }

    float total = 0.0f;
    for (int k = 0; k < eval_taps; k++)
      total += coeff[k];
    float norm = bilinear ? 1.0f : (total != 0.0f ? 1.0f / total : 1.0f);

    int first = CLAMP (index[0], 0, (int) in - taps);
    offsets[j] = first;
    std::fill (folded.begin (), folded.end (), 0.0f);
    for (int k = 0; k < eval_taps; k++)
      folded[CLAMP (index[k], 0, (int) in - 1) - first] += coeff[k] * norm;
    for (int k = 0; k < taps; k++)
      weights[static_cast < gsize > (j) * taps + k] = folded[k];
  }

  for (guint j = 0; j < out; j++) {
    if (offsets[j] + axis->taps > in || (j > 0 && offsets[j] < offsets[j - 1]))
      return FALSE;
  }

  return TRUE;
}

static gboolean
gst_cuda_converter_preproc_ensure_lanczos_kernels (GstCudaConverterPreproc
    * self)
{
  auto priv = self->priv;

  if (priv->lanczos_func && priv->fill_border_func)
    return TRUE;

  guint cuda_device;
  g_object_get (self->context, "cuda-device-id", &cuda_device, nullptr);

  static const char *const func_names[] = {
    "GstCudaConverterLanczos_u8",
    "GstCudaConverterFillBorder_u8",
  };
  CUfunction funcs[2] = { nullptr, nullptr };

  if (!gst_cuda_converter_load_kernels (GST_OBJECT_CAST (self), cuda_device,
          "GstCudaConverterLanczos", func_names, G_N_ELEMENTS (func_names),
          GstCudaConverterLanczos_str, nullptr, 0, &priv->lanczos_module,
          funcs)) {
    return FALSE;
  }

  priv->lanczos_func = funcs[0];
  priv->fill_border_func = funcs[1];
  return TRUE;
}

static gboolean
gst_cuda_converter_preproc_update_lanczos_params (GstCudaConverterPreproc *
    self, const GstCudaLanczosParamKey & key, const gboolean is_chroma[4])
{
  auto priv = self->priv;

  if (priv->lanczos_key_valid && priv->lanczos_params_dev &&
      priv->lanczos_key == key) {
    return TRUE;
  }

  GstCudaLanczosParameters geometry = { };
  geometry.direction = (guint32) key.direction;

  auto & bytes = priv->lanczos_params_host;
  bytes.clear ();
  bytes.resize (sizeof (geometry));

  for (guint p = 0; p < key.n_planes; p++) {
    if (key.src_w[p] == key.dst_w[p] && key.src_h[p] == key.dst_h[p])
      continue;

    gboolean use_lanczos = !is_chroma[p] ||
        key.chroma_method == GST_VIDEO_RESAMPLER_METHOD_LANCZOS;
    if (!lanczos_append_axis (key.src_w[p], key.dst_w[p], use_lanczos,
            bytes, &geometry.horizontal[p]) ||
        !lanczos_append_axis (key.src_h[p], key.dst_h[p], use_lanczos,
            bytes, &geometry.vertical[p])) {
      GST_WARNING_OBJECT (self, "Failed to compute Lanczos table for plane %u",
          p);
      return FALSE;
    }
  }

  memcpy (bytes.data (), &geometry, sizeof (geometry));

  /* Sync any prior pending Lanczos work reading lanczos_params_dev before
   * overwriting or reallocating. Parameter rebuilds only occur on
   * geometry/direction change. */
  if (priv->lanczos_params_dev && priv->lanczos_pending) {
    if (!gst_cuda_converter_preproc_drain_pending (priv))
      return FALSE;
  }

  priv->lanczos_key_valid = FALSE;

  if (bytes.size () > priv->lanczos_params_cap) {
    if (priv->lanczos_params_dev) {
      CuMemFree (priv->lanczos_params_dev);
      priv->lanczos_params_dev = 0;
      priv->lanczos_params_cap = 0;
    }
    if (!gst_cuda_result (CuMemAlloc (&priv->lanczos_params_dev,
                bytes.size ()))) {
      GST_ERROR_OBJECT (self, "Failed to allocate Lanczos parameter buffer");
      return FALSE;
    }
    priv->lanczos_params_cap = bytes.size ();
  }

  if (!gst_cuda_result (CuMemcpyHtoD (priv->lanczos_params_dev,
              bytes.data (), bytes.size ()))) {
    GST_ERROR_OBJECT (self, "Failed to upload Lanczos parameter buffer");
    return FALSE;
  }

  priv->lanczos_params_size = (guint32) bytes.size ();
  priv->lanczos_key = key;
  priv->lanczos_key_valid = TRUE;
  return TRUE;
}

static gboolean
gst_cuda_converter_preproc_launch_lanczos_planes (GstCudaConverterPreproc *
    self, guint n_planes, const guint channels[4],
    const guint8 * src_ptrs[4], const guint src_pitches[4],
    const guint src_w[4], const guint src_h[4],
    guint8 * dst_ptrs[4], const guint dst_pitches[4],
    const guint dst_w[4], const guint dst_h[4],
    const guint dst_off_x[4], const guint dst_off_y[4], GstCudaStream * stream)
{
  auto priv = self->priv;
  auto stream_handle = gst_cuda_stream_get_handle (stream);
  const guint block_x = 32;
  const guint block_y = 8;
  const guint rows_per_block = 32;

  if (!gst_cuda_converter_preproc_set_stream (priv, stream))
    return FALSE;

  for (guint p = 0; p < n_planes; p++) {
    CUdeviceptr src_dev = (CUdeviceptr) src_ptrs[p];
    CUdeviceptr dst_dev = (CUdeviceptr) dst_ptrs[p];
    unsigned int sp = src_pitches[p];
    unsigned int dp = dst_pitches[p];
    unsigned int sw = src_w[p];
    unsigned int sh = src_h[p];
    unsigned int dw = dst_w[p];
    unsigned int dh = dst_h[p];
    unsigned int ox = dst_off_x[p];
    unsigned int oy = dst_off_y[p];
    unsigned int ch = channels[p];
    unsigned int plane = p;
    CUdeviceptr params = priv->lanczos_params_dev;
    unsigned int params_size = priv->lanczos_params_size;

    gpointer args[] = { &src_dev, &sp, &dst_dev, &dp, &sw, &sh, &dw, &dh,
      &ox, &oy, &ch, &plane, &params, &params_size
    };

    guint grid_x = DIV_UP (dw * ch, block_x);
    guint grid_y = DIV_UP (dh, rows_per_block);

    CUresult ret = CuLaunchKernel (priv->lanczos_func, grid_x, grid_y, 1,
        block_x, block_y, 1, 0, stream_handle, args, nullptr);
    if (!gst_cuda_result (ret)) {
      GST_ERROR_OBJECT (self, "Failed to launch Lanczos kernel on plane %u", p);
      if (p > 0)
        CuStreamSynchronize (stream_handle);
      return FALSE;
    }
    priv->lanczos_pending = TRUE;
  }

  return TRUE;
}

static gboolean
gst_cuda_converter_rect_aligned (gint x, gint y, gint w, gint h,
    gint frame_w, gint frame_h, guint n_planes, const guint w_sub[4],
    const guint h_sub[4])
{
  if (x < 0 || y < 0 || w < 0 || h < 0 ||
      (gint64) x + w > frame_w || (gint64) y + h > frame_h)
    return FALSE;

  for (guint p = 0; p < n_planes; p++) {
    guint wm = (1u << w_sub[p]) - 1u;
    guint hm = (1u << h_sub[p]) - 1u;
    if ((x & wm) != 0 || (y & hm) != 0)
      return FALSE;
    if (w < frame_w && (w & wm) != 0)
      return FALSE;
    if (h < frame_h && (h & hm) != 0)
      return FALSE;
  }

  return TRUE;
}

static gboolean
gst_cuda_converter_preproc_try_lanczos_direct (GstCudaConverterPreproc *
    self, GstVideoFrame * src_frame, GstVideoFrame * dst_frame,
    GstCudaMemory * cmem, GstCudaStream * stream,
    const GstCudaConverterPreprocParams * params, gboolean * handled)
{
  auto priv = self->priv;
  *handled = FALSE;

  GstVideoFormat in_fmt = GST_VIDEO_INFO_FORMAT (&priv->in_info);
  GstVideoFormat out_fmt = GST_VIDEO_INFO_FORMAT (&priv->out_info);

  if (in_fmt != out_fmt || params->do_convert ||
      params->blend || params->alpha != 1.0 || params->premultiplied_alpha)
    return TRUE;

  guint n_planes = 0;
  guint channels[GST_VIDEO_MAX_COMPONENTS];
  guint w_sub[GST_VIDEO_MAX_COMPONENTS];
  guint h_sub[GST_VIDEO_MAX_COMPONENTS];
  gboolean is_chroma[GST_VIDEO_MAX_COMPONENTS];

  if (!gst_cuda_converter_get_lanczos_format_info (in_fmt, &n_planes,
          channels, w_sub, h_sub, is_chroma))
    return TRUE;

  gint src_frame_w = cmem->info.width;
  gint src_frame_h = cmem->info.height;
  gint dst_frame_w = GST_VIDEO_FRAME_WIDTH (dst_frame);
  gint dst_frame_h = GST_VIDEO_FRAME_HEIGHT (dst_frame);

  if (params->src_width <= 0 || params->src_height <= 0)
    return TRUE;

  if (!gst_cuda_converter_rect_aligned (params->src_x, params->src_y,
          params->src_width, params->src_height, src_frame_w, src_frame_h,
          n_planes, w_sub, h_sub))
    return TRUE;

  if (!gst_cuda_converter_rect_aligned (params->dest_x, params->dest_y,
          params->dest_width, params->dest_height, dst_frame_w, dst_frame_h,
          n_planes, w_sub, h_sub))
    return TRUE;

  if (!gst_cuda_converter_preproc_ensure_lanczos_kernels (self))
    return FALSE;

  auto stream_handle = gst_cuda_stream_get_handle (stream);
  gboolean has_border = (params->dest_x != 0 || params->dest_y != 0 ||
      params->dest_width != dst_frame_w || params->dest_height != dst_frame_h);

  gboolean swaps_axes = gst_cuda_converter_swaps_axes (params->video_direction);
  GstCudaLanczosParamKey key;
  const guint8 *src_ptrs[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  guint src_pitches[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint8 *dst_ptrs[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  guint dst_pitches[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_off_x[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_off_y[GST_VIDEO_MAX_COMPONENTS] = { 0, };

  if (params->dest_width > 0 && params->dest_height > 0) {
    key.format = in_fmt;
    key.direction = params->video_direction;
    key.chroma_method = params->chroma_resampler_method;
    key.n_planes = n_planes;

    for (guint p = 0; p < n_planes; p++) {
      guint sx_p = (guint) params->src_x >> w_sub[p];
      guint sy_p = (guint) params->src_y >> h_sub[p];
      guint sw_p = (params->src_x == 0 && params->src_width == src_frame_w) ?
          (guint) GST_VIDEO_INFO_COMP_WIDTH (&cmem->info, p) :
          ((guint) params->src_width >> w_sub[p]);
      guint sh_p = (params->src_y == 0 && params->src_height == src_frame_h) ?
          (guint) GST_VIDEO_INFO_COMP_HEIGHT (&cmem->info, p) :
          ((guint) params->src_height >> h_sub[p]);

      guint out_p_w =
          (params->dest_x == 0 && params->dest_width == dst_frame_w) ?
          (guint) GST_VIDEO_FRAME_COMP_WIDTH (dst_frame, p) :
          ((guint) params->dest_width >> w_sub[p]);
      guint out_p_h =
          (params->dest_y == 0 && params->dest_height == dst_frame_h) ?
          (guint) GST_VIDEO_FRAME_COMP_HEIGHT (dst_frame, p) :
          ((guint) params->dest_height >> h_sub[p]);

      key.src_w[p] = sw_p;
      key.src_h[p] = sh_p;
      key.dst_w[p] = swaps_axes ? out_p_h : out_p_w;
      key.dst_h[p] = swaps_axes ? out_p_w : out_p_h;

      src_pitches[p] = (guint) GST_VIDEO_FRAME_PLANE_STRIDE (src_frame, p);
      src_ptrs[p] = (const guint8 *) GST_VIDEO_FRAME_PLANE_DATA (src_frame, p) +
          (gsize) sy_p * src_pitches[p] + (gsize) sx_p * channels[p];

      dst_pitches[p] = (guint) GST_VIDEO_FRAME_PLANE_STRIDE (dst_frame, p);
      dst_ptrs[p] = (guint8 *) GST_VIDEO_FRAME_PLANE_DATA (dst_frame, p);
      dst_off_x[p] = (guint) params->dest_x >> w_sub[p];
      dst_off_y[p] = (guint) params->dest_y >> h_sub[p];
    }

    if (!gst_cuda_converter_preproc_update_lanczos_params (self, key,
            is_chroma))
      return FALSE;
  }

  if (params->fill_border && has_border) {
    if (!gst_cuda_converter_preproc_set_stream (priv, stream))
      return FALSE;

    for (guint p = 0; p < n_planes; p++) {
      CUdeviceptr dst_dev =
          (CUdeviceptr) GST_VIDEO_FRAME_PLANE_DATA (dst_frame, p);
      unsigned int dp =
          (unsigned int) GST_VIDEO_FRAME_PLANE_STRIDE (dst_frame, p);
      unsigned int pw = GST_VIDEO_FRAME_COMP_WIDTH (dst_frame, p);
      unsigned int ph = GST_VIDEO_FRAME_COMP_HEIGHT (dst_frame, p);
      unsigned int left = (unsigned int) params->dest_x >> w_sub[p];
      unsigned int top = (unsigned int) params->dest_y >> h_sub[p];
      unsigned int right =
          (params->dest_x == 0 && params->dest_width == dst_frame_w) ?
          pw : (unsigned int) (params->dest_x + params->dest_width) >> w_sub[p];
      unsigned int bottom =
          (params->dest_y == 0 && params->dest_height == dst_frame_h) ?
          ph :
          (unsigned int) (params->dest_y + params->dest_height) >> h_sub[p];
      unsigned int ch = channels[p];
      guint bvals[4];
      gst_cuda_converter_get_border_plane_bytes (out_fmt, p,
          params->border_color, bvals);
      unsigned int v0 = bvals[0], v1 = bvals[1], v2 = bvals[2], v3 = bvals[3];

      gpointer bargs[] = { &dst_dev, &dp, &pw, &ph, &left, &top, &right,
        &bottom, &ch, &v0, &v1, &v2, &v3
      };

      CUresult ret = CuLaunchKernel (priv->fill_border_func,
          DIV_UP (pw, CUDA_BLOCK_X), DIV_UP (ph, CUDA_BLOCK_Y), 1,
          CUDA_BLOCK_X, CUDA_BLOCK_Y, 1, 0, stream_handle, bargs, nullptr);
      if (!gst_cuda_result (ret)) {
        GST_ERROR_OBJECT (self,
            "Failed to launch border fill kernel on plane %u", p);
        return FALSE;
      }
      priv->lanczos_pending = TRUE;
    }
  }

  if (params->dest_width == 0 || params->dest_height == 0) {
    *handled = TRUE;
    return TRUE;
  }

  if (!gst_cuda_converter_preproc_launch_lanczos_planes (self, n_planes,
          channels, src_ptrs, src_pitches, key.src_w, key.src_h,
          dst_ptrs, dst_pitches, key.dst_w, key.dst_h,
          dst_off_x, dst_off_y, stream))
    return FALSE;

  *handled = TRUE;
  return TRUE;
}

static gboolean
gst_cuda_converter_preproc_try_lanczos_prescale (GstCudaConverterPreproc *
    self, GstVideoFrame * src_frame, GstCudaMemory * cmem,
    GstCudaStream * stream, const GstCudaConverterPreprocParams * params,
    CUtexObject * texture, gboolean * prescaled)
{
  auto priv = self->priv;
  auto stream_handle = gst_cuda_stream_get_handle (stream);
  *prescaled = FALSE;

  gboolean swaps_axes = gst_cuda_converter_swaps_axes (params->video_direction);
  gint pre_w = swaps_axes ? params->dest_height : params->dest_width;
  gint pre_h = swaps_axes ? params->dest_width : params->dest_height;

  if (pre_w <= 0 || pre_h <= 0 || pre_w > 16384 || pre_h > 16384 ||
      params->src_width <= 0 || params->src_height <= 0)
    return TRUE;

  if (params->src_width == pre_w && params->src_height == pre_h)
    return TRUE;

  GstVideoFormat stage_fmt = priv->unpack_func ?
      GST_VIDEO_INFO_FORMAT (&priv->texture_info) :
      GST_VIDEO_INFO_FORMAT (&priv->in_info);

  guint n_planes = 0;
  guint channels[GST_VIDEO_MAX_COMPONENTS];
  guint w_sub[GST_VIDEO_MAX_COMPONENTS];
  guint h_sub[GST_VIDEO_MAX_COMPONENTS];
  gboolean is_chroma[GST_VIDEO_MAX_COMPONENTS];

  if (!gst_cuda_converter_get_lanczos_format_info (stage_fmt, &n_planes,
          channels, w_sub, h_sub, is_chroma))
    return TRUE;

  gint src_frame_w = cmem->info.width;
  gint src_frame_h = cmem->info.height;

  if (!gst_cuda_converter_rect_aligned (params->src_x, params->src_y,
          params->src_width, params->src_height, src_frame_w, src_frame_h,
          n_planes, w_sub, h_sub))
    return TRUE;

  if (!gst_cuda_converter_preproc_ensure_lanczos_kernels (self))
    return FALSE;

  if (priv->unpack_func) {
    if (!gst_cuda_converter_preproc_ensure_fallback (self, cmem, stream))
      return FALSE;

    if (!gst_cuda_converter_preproc_unpack_rgb (self, src_frame,
            stream_handle))
      return FALSE;

    priv->fallback_pending = TRUE;
  }

  if (priv->lanczos_tmp_mem &&
      (priv->lanczos_tmp_mem->info.width != pre_w ||
          priv->lanczos_tmp_mem->info.height != pre_h ||
          GST_VIDEO_INFO_FORMAT (&priv->lanczos_tmp_mem->info) != stage_fmt)) {
    if (!gst_cuda_converter_preproc_drain_pending (priv))
      return FALSE;
    gst_memory_unref ((GstMemory *) priv->lanczos_tmp_mem);
    priv->lanczos_tmp_mem = nullptr;
  }

  if (!priv->lanczos_tmp_mem) {
    GstVideoInfo tmp_info;
    gst_video_info_set_format (&tmp_info, stage_fmt, pre_w, pre_h);
    priv->lanczos_tmp_mem =
        (GstCudaMemory *) gst_cuda_allocator_alloc (nullptr, self->context,
        nullptr, &tmp_info);
    if (!priv->lanczos_tmp_mem) {
      GST_ERROR_OBJECT (self, "Couldn't allocate Lanczos intermediate buffer");
      return FALSE;
    }
  } else if (!gst_cuda_converter_preproc_set_stream (priv, stream)) {
    return FALSE;
  }

  GstMapInfo src_map = GST_MAP_INFO_INIT;
  GstMapInfo dst_map = GST_MAP_INFO_INIT;

  if (priv->unpack_func) {
    if (!gst_memory_map ((GstMemory *) priv->fallback_mem, &src_map,
            GST_MAP_READ_CUDA)) {
      GST_ERROR_OBJECT (self, "Couldn't map unpacked source buffer");
      return FALSE;
    }
  }

  if (!gst_memory_map ((GstMemory *) priv->lanczos_tmp_mem, &dst_map,
          GST_MAP_WRITE_CUDA)) {
    if (priv->unpack_func)
      gst_memory_unmap ((GstMemory *) priv->fallback_mem, &src_map);
    GST_ERROR_OBJECT (self, "Couldn't map Lanczos intermediate buffer");
    return FALSE;
  }

  GstCudaLanczosParamKey key;
  key.format = stage_fmt;
  key.direction = GST_VIDEO_ORIENTATION_IDENTITY;
  key.chroma_method = params->chroma_resampler_method;
  key.n_planes = n_planes;

  const guint8 *src_ptrs[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  guint src_pitches[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint8 *dst_ptrs[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  guint dst_pitches[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_off_x[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_off_y[GST_VIDEO_MAX_COMPONENTS] = { 0, };

  const GstVideoInfo *src_info_ref =
      priv->unpack_func ? &priv->fallback_mem->info : &cmem->info;

  for (guint p = 0; p < n_planes; p++) {
    guint sx_p = (guint) params->src_x >> w_sub[p];
    guint sy_p = (guint) params->src_y >> h_sub[p];
    guint sw_p = (params->src_x == 0 && params->src_width == src_frame_w) ?
        (guint) GST_VIDEO_INFO_COMP_WIDTH (src_info_ref, p) :
        ((guint) params->src_width >> w_sub[p]);
    guint sh_p = (params->src_y == 0 && params->src_height == src_frame_h) ?
        (guint) GST_VIDEO_INFO_COMP_HEIGHT (src_info_ref, p) :
        ((guint) params->src_height >> h_sub[p]);

    key.src_w[p] = sw_p;
    key.src_h[p] = sh_p;
    key.dst_w[p] =
        (guint) GST_VIDEO_INFO_COMP_WIDTH (&priv->lanczos_tmp_mem->info, p);
    key.dst_h[p] =
        (guint) GST_VIDEO_INFO_COMP_HEIGHT (&priv->lanczos_tmp_mem->info, p);

    if (priv->unpack_func) {
      src_pitches[p] = (guint) priv->fallback_mem->info.stride[p];
      src_ptrs[p] = (const guint8 *) src_map.data +
          priv->fallback_mem->info.offset[p] +
          (gsize) sy_p * src_pitches[p] + (gsize) sx_p * channels[p];
    } else {
      src_pitches[p] = (guint) GST_VIDEO_FRAME_PLANE_STRIDE (src_frame, p);
      src_ptrs[p] = (const guint8 *) GST_VIDEO_FRAME_PLANE_DATA (src_frame, p) +
          (gsize) sy_p * src_pitches[p] + (gsize) sx_p * channels[p];
    }

    dst_pitches[p] = (guint) priv->lanczos_tmp_mem->info.stride[p];
    dst_ptrs[p] =
        (guint8 *) dst_map.data + priv->lanczos_tmp_mem->info.offset[p];
  }

  gboolean ok = gst_cuda_converter_preproc_update_lanczos_params (self, key,
      is_chroma);
  if (ok) {
    ok = gst_cuda_converter_preproc_launch_lanczos_planes (self, n_planes,
        channels, src_ptrs, src_pitches, key.src_w, key.src_h,
        dst_ptrs, dst_pitches, key.dst_w, key.dst_h,
        dst_off_x, dst_off_y, stream);
  }

  gst_memory_unmap ((GstMemory *) priv->lanczos_tmp_mem, &dst_map);
  if (priv->unpack_func)
    gst_memory_unmap ((GstMemory *) priv->fallback_mem, &src_map);

  if (!ok)
    return FALSE;

  for (guint p = 0; p < n_planes; p++) {
    if (!gst_cuda_memory_get_texture (priv->lanczos_tmp_mem, p,
            CU_TR_FILTER_MODE_LINEAR, &texture[p])) {
      GST_ERROR_OBJECT (self, "Couldn't get Lanczos intermediate texture %u",
          p);
      CuStreamSynchronize (stream_handle);
      return FALSE;
    }
  }

  *prescaled = TRUE;
  return TRUE;
}

/* Called with the converter context current */
GstCudaConverterPreprocResult
gst_cuda_converter_preproc_process (GstCudaConverterPreproc * self,
    GstCudaStream * stream, GstVideoFrame * src_frame,
    GstVideoFrame * dst_frame, GstCudaMemory * cmem,
    const GstCudaConverterPreprocParams * params,
    CUtexObject texture[GST_VIDEO_MAX_COMPONENTS], gboolean * prescaled)
{
  auto priv = self->priv;
  auto stream_handle = gst_cuda_stream_get_handle (stream);
  gboolean need_fallback = FALSE;

  *prescaled = FALSE;

  if (priv->fallback_mem &&
      (priv->fallback_mem->info.width != cmem->info.width ||
          priv->fallback_mem->info.height != cmem->info.height)) {
    if (!gst_cuda_converter_preproc_drain_pending (priv))
      return GST_CUDA_CONVERTER_PREPROC_ERROR;

    GST_DEBUG_OBJECT (self, "Releasing previous fallback memory");
    gst_memory_unref ((GstMemory *) priv->fallback_mem);
    priv->fallback_mem = nullptr;
  }

  if (params->resampler_method == GST_VIDEO_RESAMPLER_METHOD_LANCZOS) {
    gboolean handled = FALSE;
    if (!gst_cuda_converter_preproc_try_lanczos_direct (self, src_frame,
            dst_frame, cmem, stream, params, &handled))
      return GST_CUDA_CONVERTER_PREPROC_ERROR;

    if (handled)
      return GST_CUDA_CONVERTER_PREPROC_DONE;

    if (!gst_cuda_converter_preproc_try_lanczos_prescale (self, src_frame,
            cmem, stream, params, texture, prescaled)) {
      gst_cuda_converter_preproc_drain (self, stream, *prescaled);
      return GST_CUDA_CONVERTER_PREPROC_ERROR;
    }

    if (*prescaled)
      return GST_CUDA_CONVERTER_PREPROC_CONTINUE;
  }

  need_fallback = priv->unpack_func != nullptr;
  if (!need_fallback) {
    for (guint i = 0; i < GST_VIDEO_FRAME_N_PLANES (src_frame); i++) {
      if (!gst_cuda_memory_get_texture (cmem, i, params->filter_mode,
              &texture[i])) {
        need_fallback = TRUE;
        break;
      }
    }
  }

  if (need_fallback) {
    if (!gst_cuda_converter_preproc_ensure_fallback (self, cmem, stream))
      return GST_CUDA_CONVERTER_PREPROC_ERROR;

    if (priv->unpack_func) {
      if (!gst_cuda_memory_get_texture (priv->fallback_mem, 0,
              params->filter_mode, &texture[0])) {
        GST_ERROR_OBJECT (self, "Couldn't get unpack texture");
        return GST_CUDA_CONVERTER_PREPROC_ERROR;
      }

      if (!gst_cuda_converter_preproc_unpack_rgb (self, src_frame,
              stream_handle))
        return GST_CUDA_CONVERTER_PREPROC_ERROR;

      priv->fallback_pending = TRUE;
    } else {
      /* A copy may have been queued even if a later plane fails */
      priv->fallback_pending = TRUE;
      if (!gst_cuda_converter_preproc_copy_to_fallback (self, src_frame,
              stream_handle, params->filter_mode, texture)) {
        gst_cuda_converter_preproc_drain (self, stream, FALSE);
        return GST_CUDA_CONVERTER_PREPROC_ERROR;
      }
    }
  }

  return GST_CUDA_CONVERTER_PREPROC_CONTINUE;
}

/* Called with the converter context current */
void
gst_cuda_converter_preproc_drain (GstCudaConverterPreproc * self,
    GstCudaStream * stream, gboolean prescaled)
{
  auto priv = self->priv;

  gst_cuda_converter_preproc_drain_pending (priv);
}
