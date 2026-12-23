/*
 * GStreamer
 * Copyright (C) 2026 David Maseda Neira <david.masedan@gmail.com>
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

#include <gst/gst.h>
#include <gst/check/gstcheck.h>
#include <gst/cuda/gstcuda.h>
#include <gst/video/video.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static GstCudaContext *context = NULL;

static void
setup_func (void)
{
  context = gst_cuda_context_new (0);
  fail_unless (GST_IS_CUDA_CONTEXT (context));
}

static void
teardown_func (void)
{
  gst_object_unref (context);
}

static GstCudaConverter *
create_converter (void)
{
  GstVideoInfo info;
  GstCudaConverter *conv;

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_RGBA, 64, 64);
  conv = gst_cuda_converter_new (context, &info, &info, NULL);
  fail_unless (conv != NULL);

  return conv;
}

GST_START_TEST (test_alpha_property)
{
  GstCudaConverter *conv = create_converter ();
  gdouble alpha;

  g_object_set (conv, "alpha", 0.5, NULL);
  g_object_get (conv, "alpha", &alpha, NULL);
  fail_unless_equals_float (alpha, 0.5);

  /* Going back to the default value must be applied too */
  g_object_set (conv, "alpha", 1.0, NULL);
  g_object_get (conv, "alpha", &alpha, NULL);
  fail_unless_equals_float (alpha, 1.0);

  g_object_set (conv, "alpha", 0.3, NULL);
  g_object_get (conv, "alpha", &alpha, NULL);
  fail_unless_equals_float (alpha, 0.3);

  gst_object_unref (conv);
}

GST_END_TEST;

GST_START_TEST (test_blend_property)
{
  GstCudaConverter *conv = create_converter ();
  gboolean blend;

  g_object_set (conv, "blend", TRUE, NULL);
  g_object_get (conv, "blend", &blend, NULL);
  fail_unless (blend);

  g_object_set (conv, "blend", FALSE, NULL);
  g_object_get (conv, "blend", &blend, NULL);
  fail_unless (!blend);

  gst_object_unref (conv);
}

GST_END_TEST;


static double
ref_sinc (double x)
{
  if (x == 0.0)
    return 1.0;
  x *= G_PI;
  return sin (x) / x;
}

static void
ref_axis_filter (const guint8 * src, gint src_stride, gint in_len, gint out_len,
    gint channels, gboolean use_lanczos, gdouble * dst)
{
  const double a = 3.0;
  const double s = (double) in_len / out_len;
  const gboolean down = out_len < in_len;

  for (gint j = 0; j < out_len; j++) {
    double centre = (j + 0.5) * s - 0.5;
    if (!use_lanczos && !down) {
      gint s0 = (gint) floor (centre);
      double d = centre - s0;
      gint i0 = CLAMP (s0, 0, in_len - 1);
      gint i1 = CLAMP (s0 + 1, 0, in_len - 1);
      for (gint c = 0; c < channels; c++) {
        dst[j * channels + c] =
            src[i0 * src_stride + c] * (1.0 - d) +
            src[i1 * src_stride + c] * d;
      }
      continue;
    }

    double radius = use_lanczos ? (down ? a * s : a) : (down ? s : 1.0);
    gint start = (gint) ceil (centre - radius);
    gint end = (gint) floor (centre + radius);
    double wsum = 0.0;
    double acc[4] = { 0.0, 0.0, 0.0, 0.0 };

    for (gint k = start; k <= end; k++) {
      double dist = fabs (k - centre);
      double w;
      if (use_lanczos) {
        double x = down ? dist / s : dist;
        w = x >= a ? 0.0 : ref_sinc (x) * ref_sinc (x / a);
      } else {
        double x = down ? dist / s : dist;
        w = x >= 1.0 ? 0.0 : (1.0 - x);
      }
      wsum += w;
      gint idx = CLAMP (k, 0, in_len - 1);
      for (gint c = 0; c < channels; c++)
        acc[c] += src[idx * src_stride + c] * w;
    }
    for (gint c = 0; c < channels; c++)
      dst[j * channels + c] = (wsum != 0.0) ? (acc[c] / wsum) : 0.0;
  }
}

static void
ref_scale_plane (const guint8 * src, gint src_pitch, gint in_w, gint in_h,
    guint8 * dst, gint dst_pitch, gint out_w, gint out_h, gint channels,
    gboolean use_lanczos, GstVideoOrientationMethod dir)
{
  gdouble *horiz = g_new (gdouble, (gsize) in_h * out_w * channels);
  gdouble *col_in = g_new (gdouble, (gsize) in_h * channels);
  guint8 *tmp_out = g_new (guint8, (gsize) out_h * out_w * channels);

  if (in_w == out_w && in_h == out_h) {
    for (gint y = 0; y < out_h; y++)
      memcpy (tmp_out + y * out_w * channels, src + y * src_pitch,
          out_w * channels);
  } else {
    for (gint y = 0; y < in_h; y++) {
      ref_axis_filter (src + y * src_pitch, channels, in_w, out_w, channels,
          use_lanczos, horiz + (gsize) y * out_w * channels);
    }

    const double a = 3.0;
    const double s = (double) in_h / out_h;
    const gboolean down = out_h < in_h;

    for (gint x = 0; x < out_w; x++) {
      for (gint y = 0; y < in_h; y++) {
        for (gint c = 0; c < channels; c++)
          col_in[y * channels + c] = horiz[((gsize) y * out_w + x) * channels + c];
      }
      for (gint j = 0; j < out_h; j++) {
        double centre = (j + 0.5) * s - 0.5;
        double acc[4] = { 0.0, 0.0, 0.0, 0.0 };
        if (!use_lanczos && !down) {
          gint s0 = (gint) floor (centre);
          double d = centre - s0;
          gint i0 = CLAMP (s0, 0, in_h - 1);
          gint i1 = CLAMP (s0 + 1, 0, in_h - 1);
          for (gint c = 0; c < channels; c++)
            acc[c] = col_in[i0 * channels + c] * (1.0 - d) +
                col_in[i1 * channels + c] * d;
        } else {
          double radius = use_lanczos ? (down ? a * s : a) : (down ? s : 1.0);
          gint start = (gint) ceil (centre - radius);
          gint end = (gint) floor (centre + radius);
          double wsum = 0.0;
          for (gint k = start; k <= end; k++) {
            double dist = fabs (k - centre);
            double w;
            if (use_lanczos) {
              double u = down ? dist / s : dist;
              w = u >= a ? 0.0 : ref_sinc (u) * ref_sinc (u / a);
            } else {
              double u = down ? dist / s : dist;
              w = u >= 1.0 ? 0.0 : (1.0 - u);
            }
            wsum += w;
            gint idx = CLAMP (k, 0, in_h - 1);
            for (gint c = 0; c < channels; c++)
              acc[c] += col_in[idx * channels + c] * w;
          }
          for (gint c = 0; c < channels; c++)
            acc[c] = (wsum != 0.0) ? (acc[c] / wsum) : 0.0;
        }
        for (gint c = 0; c < channels; c++) {
          gint v = (gint) llrint (acc[c]);
          tmp_out[(j * out_w + x) * channels + c] = (guint8) CLAMP (v, 0, 255);
        }
      }
    }
  }

  for (gint y = 0; y < out_h; y++) {
    for (gint x = 0; x < out_w; x++) {
      gint dx = x, dy = y;
      switch (dir) {
        case GST_VIDEO_ORIENTATION_90R:
          dx = out_h - 1 - y;
          dy = x;
          break;
        case GST_VIDEO_ORIENTATION_180:
          dx = out_w - 1 - x;
          dy = out_h - 1 - y;
          break;
        case GST_VIDEO_ORIENTATION_90L:
          dx = y;
          dy = out_w - 1 - x;
          break;
        case GST_VIDEO_ORIENTATION_HORIZ:
          dx = out_w - 1 - x;
          break;
        case GST_VIDEO_ORIENTATION_VERT:
          dy = out_h - 1 - y;
          break;
        case GST_VIDEO_ORIENTATION_UL_LR:
          dx = y;
          dy = x;
          break;
        case GST_VIDEO_ORIENTATION_UR_LL:
          dx = out_h - 1 - y;
          dy = out_w - 1 - x;
          break;
        default:
          break;
      }
      for (gint c = 0; c < channels; c++) {
        dst[dy * dst_pitch + dx * channels + c] =
            tmp_out[(y * out_w + x) * channels + c];
      }
    }
  }

  g_free (tmp_out);
  g_free (col_in);
  g_free (horiz);
}

static GstBuffer *
alloc_cuda_buffer (const GstVideoInfo * info)
{
  GstMemory *mem = gst_cuda_allocator_alloc (NULL, context, NULL, info);
  fail_unless (mem != NULL);
  GstCudaMemory *cmem = GST_CUDA_MEMORY_CAST (mem);
  GstBuffer *buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, mem);
  gst_buffer_add_video_meta_full (buf, GST_VIDEO_FRAME_FLAG_NONE,
      GST_VIDEO_INFO_FORMAT (&cmem->info), GST_VIDEO_INFO_WIDTH (&cmem->info),
      GST_VIDEO_INFO_HEIGHT (&cmem->info), GST_VIDEO_INFO_N_PLANES (&cmem->info),
      cmem->info.offset, cmem->info.stride);
  return buf;
}

static void
fill_pattern_buffer (GstBuffer * buf, const GstVideoInfo * info)
{
  GstVideoFrame frame;
  fail_unless (gst_video_frame_map (&frame, info, buf, GST_MAP_WRITE));
  for (guint p = 0; p < GST_VIDEO_FRAME_N_PLANES (&frame); p++) {
    guint8 *data = GST_VIDEO_FRAME_PLANE_DATA (&frame, p);
    gint stride = GST_VIDEO_FRAME_PLANE_STRIDE (&frame, p);
    gint w_bytes = GST_VIDEO_FRAME_COMP_WIDTH (&frame, p) *
        GST_VIDEO_FRAME_COMP_PSTRIDE (&frame, p);
    gint h = GST_VIDEO_FRAME_COMP_HEIGHT (&frame, p);
    for (gint y = 0; y < h; y++) {
      for (gint x = 0; x < w_bytes; x++)
        data[y * stride + x] = (guint8) ((x * 17 + y * 53 + p * 97 + 13) % 256);
    }
  }
  gst_video_frame_unmap (&frame);
}

static void
verify_lanczos_nv12 (gint in_w, gint in_h, gint out_w, gint out_h,
    GstVideoOrientationMethod dir)
{
  GstVideoInfo in_info, out_info;
  GstStructure *config;
  GstCudaConverter *conv;
  GstBuffer *in_buf, *out_buf;
  GstVideoFrame in_cuda, out_cuda, in_sys, out_sys;
  gboolean swap = (dir == GST_VIDEO_ORIENTATION_90R ||
      dir == GST_VIDEO_ORIENTATION_90L ||
      dir == GST_VIDEO_ORIENTATION_UL_LR ||
      dir == GST_VIDEO_ORIENTATION_UR_LL);
  gint final_w = swap ? out_h : out_w;
  gint final_h = swap ? out_w : out_h;

  gst_video_info_set_format (&in_info, GST_VIDEO_FORMAT_NV12, in_w, in_h);
  gst_video_info_set_format (&out_info, GST_VIDEO_FORMAT_NV12, final_w, final_h);

  config = gst_structure_new ("converter-config",
      GST_VIDEO_CONVERTER_OPT_RESAMPLER_METHOD, GST_TYPE_VIDEO_RESAMPLER_METHOD,
      GST_VIDEO_RESAMPLER_METHOD_LANCZOS, NULL);
  conv = gst_cuda_converter_new (context, &in_info, &out_info, config);
  fail_unless (conv != NULL);
  g_object_set (conv, "video-direction", dir, NULL);

  in_buf = alloc_cuda_buffer (&in_info);
  out_buf = alloc_cuda_buffer (&out_info);
  fill_pattern_buffer (in_buf, &in_info);

  fail_unless (gst_video_frame_map (&in_cuda, &in_info, in_buf,
          GST_MAP_READ | GST_MAP_CUDA));
  fail_unless (gst_video_frame_map (&out_cuda, &out_info, out_buf,
          GST_MAP_WRITE | GST_MAP_CUDA));
  fail_unless (gst_cuda_converter_convert_frame (conv, NULL, &in_cuda,
          &out_cuda));
  gst_video_frame_unmap (&out_cuda);
  gst_video_frame_unmap (&in_cuda);

  fail_unless (gst_video_frame_map (&in_sys, &in_info, in_buf, GST_MAP_READ));
  fail_unless (gst_video_frame_map (&out_sys, &out_info, out_buf, GST_MAP_READ));

  for (guint p = 0; p < 2; p++) {
    gint ch = (p == 0) ? 1 : 2;
    gint iw = GST_VIDEO_FRAME_COMP_WIDTH (&in_sys, p);
    gint ih = GST_VIDEO_FRAME_COMP_HEIGHT (&in_sys, p);
    gint fw = GST_VIDEO_FRAME_COMP_WIDTH (&out_sys, p);
    gint fh = GST_VIDEO_FRAME_COMP_HEIGHT (&out_sys, p);
    gint pw = swap ? fh : fw;
    gint ph = swap ? fw : fh;
    guint8 *ref = g_malloc0 ((gsize) fh * fw * ch);

    ref_scale_plane (GST_VIDEO_FRAME_PLANE_DATA (&in_sys, p),
        GST_VIDEO_FRAME_PLANE_STRIDE (&in_sys, p), iw, ih,
        ref, fw * ch, pw, ph, ch, p == 0, dir);

    const guint8 *actual = GST_VIDEO_FRAME_PLANE_DATA (&out_sys, p);
    gint actual_stride = GST_VIDEO_FRAME_PLANE_STRIDE (&out_sys, p);
    for (gint y = 0; y < fh; y++) {
      for (gint x = 0; x < fw * ch; x++) {
        gint diff = abs ((gint) actual[y * actual_stride + x] -
            (gint) ref[y * fw * ch + x]);
        fail_unless (diff <= 1,
            "Mismatch %dx%d->%dx%d dir=%d plane=%u (%d,%d): actual=%u ref=%u",
            in_w, in_h, final_w, final_h, dir, p, x, y,
            actual[y * actual_stride + x], ref[y * fw * ch + x]);
      }
    }
    g_free (ref);
  }

  gst_video_frame_unmap (&out_sys);
  gst_video_frame_unmap (&in_sys);
  gst_buffer_unref (out_buf);
  gst_buffer_unref (in_buf);
  gst_object_unref (conv);
}

GST_START_TEST (test_resampler_method_property)
{
  GstVideoInfo info;
  GstStructure *config;
  GstCudaConverter *conv;
  GstVideoResamplerMethod method;

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_NV12, 64, 64);
  config = gst_structure_new ("converter-config",
      GST_VIDEO_CONVERTER_OPT_RESAMPLER_METHOD, GST_TYPE_VIDEO_RESAMPLER_METHOD,
      GST_VIDEO_RESAMPLER_METHOD_LANCZOS, NULL);
  conv = gst_cuda_converter_new (context, &info, &info, config);
  fail_unless (conv != NULL);

  g_object_get (conv, "resampler-method", &method, NULL);
  fail_unless_equals_int (method, GST_VIDEO_RESAMPLER_METHOD_LANCZOS);

  g_object_set (conv, "resampler-method", GST_VIDEO_RESAMPLER_METHOD_NEAREST,
      NULL);
  g_object_get (conv, "resampler-method", &method, NULL);
  fail_unless_equals_int (method, GST_VIDEO_RESAMPLER_METHOD_NEAREST);

  g_object_set (conv, "resampler-method", GST_VIDEO_RESAMPLER_METHOD_LINEAR,
      NULL);
  g_object_get (conv, "resampler-method", &method, NULL);
  fail_unless_equals_int (method, GST_VIDEO_RESAMPLER_METHOD_LINEAR);

  gst_object_unref (conv);
}

GST_END_TEST;

GST_START_TEST (test_lanczos_nv12_downscale)
{
  verify_lanczos_nv12 (68, 36, 44, 26, GST_VIDEO_ORIENTATION_IDENTITY);
  verify_lanczos_nv12 (128, 72, 40, 24, GST_VIDEO_ORIENTATION_IDENTITY);
}

GST_END_TEST;

GST_START_TEST (test_lanczos_nv12_upscale)
{
  verify_lanczos_nv12 (32, 18, 68, 38, GST_VIDEO_ORIENTATION_IDENTITY);
  verify_lanczos_nv12 (4, 4, 12, 12, GST_VIDEO_ORIENTATION_IDENTITY);
}

GST_END_TEST;

GST_START_TEST (test_lanczos_nv12_extreme_reduction)
{
  verify_lanczos_nv12 (64, 1080, 64, 8, GST_VIDEO_ORIENTATION_IDENTITY);
}

GST_END_TEST;

GST_START_TEST (test_lanczos_nv12_orientations)
{
  for (gint dir = GST_VIDEO_ORIENTATION_IDENTITY;
      dir <= GST_VIDEO_ORIENTATION_UR_LL; dir++) {
    verify_lanczos_nv12 (68, 36, 44, 26, (GstVideoOrientationMethod) dir);
  }
}

GST_END_TEST;

GST_START_TEST (test_lanczos_odd_dimensions)
{
  verify_lanczos_nv12 (65, 37, 33, 19, GST_VIDEO_ORIENTATION_IDENTITY);
  verify_lanczos_nv12 (65, 36, 33, 18, GST_VIDEO_ORIENTATION_90R);
}

GST_END_TEST;

GST_START_TEST (test_lanczos_borders_and_crop)
{
  GstVideoInfo in_info, out_info;
  GstStructure *config;
  GstCudaConverter *conv;
  GstBuffer *in_buf, *out_buf;
  GstVideoFrame in_cuda, out_cuda, in_sys, out_sys;

  gst_video_info_set_format (&in_info, GST_VIDEO_FORMAT_NV12, 68, 36);
  gst_video_info_set_format (&out_info, GST_VIDEO_FORMAT_NV12, 40, 28);
  in_info.colorimetry.range = GST_VIDEO_COLOR_RANGE_16_235;
  in_info.colorimetry.matrix = GST_VIDEO_COLOR_MATRIX_BT709;
  out_info.colorimetry.range = GST_VIDEO_COLOR_RANGE_16_235;
  out_info.colorimetry.matrix = GST_VIDEO_COLOR_MATRIX_BT709;

  config = gst_structure_new ("converter-config",
      GST_VIDEO_CONVERTER_OPT_RESAMPLER_METHOD, GST_TYPE_VIDEO_RESAMPLER_METHOD,
      GST_VIDEO_RESAMPLER_METHOD_LANCZOS, NULL);
  conv = gst_cuda_converter_new (context, &in_info, &out_info, config);
  fail_unless (conv != NULL);

  /* Even crop + even borders (direct fast path) */
  g_object_set (conv, "src-x", 8, "src-y", 4, "src-width", 48, "src-height", 28,
      "dest-x", 4, "dest-y", 4, "dest-width", 32, "dest-height", 20,
      "fill-border", TRUE, NULL);

  in_buf = alloc_cuda_buffer (&in_info);
  out_buf = alloc_cuda_buffer (&out_info);
  fill_pattern_buffer (in_buf, &in_info);

  fail_unless (gst_video_frame_map (&in_cuda, &in_info, in_buf,
          GST_MAP_READ | GST_MAP_CUDA));
  fail_unless (gst_video_frame_map (&out_cuda, &out_info, out_buf,
          GST_MAP_WRITE | GST_MAP_CUDA));
  fail_unless (gst_cuda_converter_convert_frame (conv, NULL, &in_cuda,
          &out_cuda));
  gst_video_frame_unmap (&out_cuda);
  gst_video_frame_unmap (&in_cuda);

  fail_unless (gst_video_frame_map (&in_sys, &in_info, in_buf, GST_MAP_READ));
  fail_unless (gst_video_frame_map (&out_sys, &out_info, out_buf, GST_MAP_READ));

  /* Verify border pixels are studio black (Y=16, U=128, V=128) */
  const guint8 *y_plane = GST_VIDEO_FRAME_PLANE_DATA (&out_sys, 0);
  gint y_stride = GST_VIDEO_FRAME_PLANE_STRIDE (&out_sys, 0);
  for (gint y = 0; y < 28; y++) {
    for (gint x = 0; x < 40; x++) {
      if (x < 4 || x >= 36 || y < 4 || y >= 24)
        fail_unless_equals_int (y_plane[y * y_stride + x], 16);
    }
  }
  const guint8 *uv_plane = GST_VIDEO_FRAME_PLANE_DATA (&out_sys, 1);
  gint uv_stride = GST_VIDEO_FRAME_PLANE_STRIDE (&out_sys, 1);
  for (gint y = 0; y < 14; y++) {
    for (gint x = 0; x < 20; x++) {
      if (x < 2 || x >= 18 || y < 2 || y >= 12) {
        fail_unless_equals_int (uv_plane[y * uv_stride + x * 2], 128);
        fail_unless_equals_int (uv_plane[y * uv_stride + x * 2 + 1], 128);
      }
    }
  }

  /* Verify cropped interior Y matches analytic Lanczos-3 */
  guint8 *ref_y = g_malloc0 (32 * 20);
  ref_scale_plane ((const guint8 *) GST_VIDEO_FRAME_PLANE_DATA (&in_sys, 0) +
      4 * GST_VIDEO_FRAME_PLANE_STRIDE (&in_sys, 0) + 8,
      GST_VIDEO_FRAME_PLANE_STRIDE (&in_sys, 0), 48, 28,
      ref_y, 32, 32, 20, 1, TRUE, GST_VIDEO_ORIENTATION_IDENTITY);
  for (gint y = 0; y < 20; y++) {
    for (gint x = 0; x < 32; x++) {
      gint diff = abs ((gint) y_plane[(y + 4) * y_stride + (x + 4)] -
          (gint) ref_y[y * 32 + x]);
      fail_unless (diff <= 1);
    }
  }
  g_free (ref_y);

  gst_video_frame_unmap (&out_sys);
  gst_video_frame_unmap (&in_sys);

  /* Now test odd dest offset (exercises 2-stage prescale fallback) */
  g_object_set (conv, "dest-x", 3, "dest-y", 5, "dest-width", 32,
      "dest-height", 18, "fill-border", TRUE, NULL);
  fail_unless (gst_video_frame_map (&in_cuda, &in_info, in_buf,
          GST_MAP_READ | GST_MAP_CUDA));
  fail_unless (gst_video_frame_map (&out_cuda, &out_info, out_buf,
          GST_MAP_WRITE | GST_MAP_CUDA));
  fail_unless (gst_cuda_converter_convert_frame (conv, NULL, &in_cuda,
          &out_cuda));
  gst_video_frame_unmap (&out_cuda);
  gst_video_frame_unmap (&in_cuda);

  fail_unless (gst_video_frame_map (&out_sys, &out_info, out_buf, GST_MAP_READ));
  y_plane = GST_VIDEO_FRAME_PLANE_DATA (&out_sys, 0);
  y_stride = GST_VIDEO_FRAME_PLANE_STRIDE (&out_sys, 0);
  /* Top border row 0 should be studio black */
  for (gint x = 0; x < 40; x++)
    fail_unless_equals_int (y_plane[x], 16);
  gst_video_frame_unmap (&out_sys);

  gst_buffer_unref (out_buf);
  gst_buffer_unref (in_buf);
  gst_object_unref (conv);
}

GST_END_TEST;

GST_START_TEST (test_lanczos_rgba_and_color_convert)
{
  GstVideoInfo in_info, out_info;
  GstStructure *config;
  GstCudaConverter *conv;
  GstBuffer *in_buf, *out_buf;
  GstVideoFrame in_cuda, out_cuda, in_sys, out_sys;

  /* Direct 4-channel RGBA -> RGBA */
  gst_video_info_set_format (&in_info, GST_VIDEO_FORMAT_RGBA, 64, 36);
  gst_video_info_set_format (&out_info, GST_VIDEO_FORMAT_RGBA, 32, 18);
  config = gst_structure_new ("converter-config",
      GST_VIDEO_CONVERTER_OPT_RESAMPLER_METHOD, GST_TYPE_VIDEO_RESAMPLER_METHOD,
      GST_VIDEO_RESAMPLER_METHOD_LANCZOS, NULL);
  conv = gst_cuda_converter_new (context, &in_info, &out_info, config);
  fail_unless (conv != NULL);

  in_buf = alloc_cuda_buffer (&in_info);
  out_buf = alloc_cuda_buffer (&out_info);
  fill_pattern_buffer (in_buf, &in_info);

  fail_unless (gst_video_frame_map (&in_cuda, &in_info, in_buf,
          GST_MAP_READ | GST_MAP_CUDA));
  fail_unless (gst_video_frame_map (&out_cuda, &out_info, out_buf,
          GST_MAP_WRITE | GST_MAP_CUDA));
  fail_unless (gst_cuda_converter_convert_frame (conv, NULL, &in_cuda,
          &out_cuda));
  gst_video_frame_unmap (&out_cuda);
  gst_video_frame_unmap (&in_cuda);

  fail_unless (gst_video_frame_map (&in_sys, &in_info, in_buf, GST_MAP_READ));
  fail_unless (gst_video_frame_map (&out_sys, &out_info, out_buf, GST_MAP_READ));

  guint8 *ref = g_malloc0 (32 * 18 * 4);
  ref_scale_plane (GST_VIDEO_FRAME_PLANE_DATA (&in_sys, 0),
      GST_VIDEO_FRAME_PLANE_STRIDE (&in_sys, 0), 64, 36,
      ref, 32 * 4, 32, 18, 4, TRUE, GST_VIDEO_ORIENTATION_IDENTITY);
  const guint8 *actual = GST_VIDEO_FRAME_PLANE_DATA (&out_sys, 0);
  gint stride = GST_VIDEO_FRAME_PLANE_STRIDE (&out_sys, 0);
  for (gint y = 0; y < 18; y++) {
    for (gint x = 0; x < 32 * 4; x++) {
      gint diff = abs ((gint) actual[y * stride + x] - (gint) ref[y * 32 * 4 + x]);
      fail_unless (diff <= 1);
    }
  }
  g_free (ref);
  gst_video_frame_unmap (&out_sys);
  gst_video_frame_unmap (&in_sys);
  gst_buffer_unref (out_buf);
  gst_buffer_unref (in_buf);
  gst_object_unref (conv);

  /* Two-stage NV12 -> RGBA Lanczos */
  gst_video_info_set_format (&in_info, GST_VIDEO_FORMAT_NV12, 64, 36);
  gst_video_info_set_format (&out_info, GST_VIDEO_FORMAT_RGBA, 32, 18);
  config = gst_structure_new ("converter-config",
      GST_VIDEO_CONVERTER_OPT_RESAMPLER_METHOD, GST_TYPE_VIDEO_RESAMPLER_METHOD,
      GST_VIDEO_RESAMPLER_METHOD_LANCZOS, NULL);
  conv = gst_cuda_converter_new (context, &in_info, &out_info, config);
  fail_unless (conv != NULL);

  in_buf = alloc_cuda_buffer (&in_info);
  out_buf = alloc_cuda_buffer (&out_info);
  fill_pattern_buffer (in_buf, &in_info);

  fail_unless (gst_video_frame_map (&in_cuda, &in_info, in_buf,
          GST_MAP_READ | GST_MAP_CUDA));
  fail_unless (gst_video_frame_map (&out_cuda, &out_info, out_buf,
          GST_MAP_WRITE | GST_MAP_CUDA));
  fail_unless (gst_cuda_converter_convert_frame (conv, NULL, &in_cuda,
          &out_cuda));
  gst_video_frame_unmap (&out_cuda);
  gst_video_frame_unmap (&in_cuda);

  gst_buffer_unref (out_buf);
  gst_buffer_unref (in_buf);
  gst_object_unref (conv);
}

GST_END_TEST;


GST_START_TEST (test_lanczos_premultiplied_alpha)
{
  GstVideoInfo in_info, out_info;
  GstStructure *config;
  GstCudaConverter *conv;
  GstBuffer *in_buf, *out_buf;
  GstVideoFrame in_cuda, out_cuda, in_sys, out_sys;

  gst_video_info_set_format (&in_info, GST_VIDEO_FORMAT_RGBA, 64, 36);
  gst_video_info_set_format (&out_info, GST_VIDEO_FORMAT_RGBA, 32, 18);

  config = gst_structure_new ("converter-config",
      GST_VIDEO_CONVERTER_OPT_RESAMPLER_METHOD, GST_TYPE_VIDEO_RESAMPLER_METHOD,
      GST_VIDEO_RESAMPLER_METHOD_LANCZOS, NULL);
  conv = gst_cuda_converter_new (context, &in_info, &out_info, config);
  fail_unless (conv != NULL);
  g_object_set (conv, "src-alpha-mode",
      GST_CUDA_CONVERTER_ALPHA_MODE_PREMULTIPLIED, NULL);

  in_buf = alloc_cuda_buffer (&in_info);
  out_buf = alloc_cuda_buffer (&out_info);

  /* Fill uniform premultiplied RGBA: (128, 64, 32, 128) -> straight ~(255, 128, 64, 128) */
  fail_unless (gst_video_frame_map (&in_sys, &in_info, in_buf, GST_MAP_WRITE));
  for (gint y = 0; y < 36; y++) {
    guint8 *row = (guint8 *) GST_VIDEO_FRAME_PLANE_DATA (&in_sys, 0) +
        y * GST_VIDEO_FRAME_PLANE_STRIDE (&in_sys, 0);
    for (gint x = 0; x < 64; x++) {
      row[x * 4 + 0] = 128;
      row[x * 4 + 1] = 64;
      row[x * 4 + 2] = 32;
      row[x * 4 + 3] = 128;
    }
  }
  gst_video_frame_unmap (&in_sys);

  fail_unless (gst_video_frame_map (&in_cuda, &in_info, in_buf,
          GST_MAP_READ | GST_MAP_CUDA));
  fail_unless (gst_video_frame_map (&out_cuda, &out_info, out_buf,
          GST_MAP_WRITE | GST_MAP_CUDA));
  fail_unless (gst_cuda_converter_convert_frame (conv, NULL, &in_cuda,
          &out_cuda));
  gst_video_frame_unmap (&out_cuda);
  gst_video_frame_unmap (&in_cuda);

  fail_unless (gst_video_frame_map (&out_sys, &out_info, out_buf, GST_MAP_READ));
  const guint8 *row = GST_VIDEO_FRAME_PLANE_DATA (&out_sys, 0);
  /* Un-premultiplied R should be ~255, G ~127-128, B ~63-64, A ~128 */
  fail_unless (row[0] >= 253);
  fail_unless (abs ((gint) row[1] - 127) <= 2);
  fail_unless (abs ((gint) row[2] - 64) <= 2);
  fail_unless (abs ((gint) row[3] - 128) <= 1);
  gst_video_frame_unmap (&out_sys);

  gst_buffer_unref (out_buf);
  gst_buffer_unref (in_buf);
  gst_object_unref (conv);
}

GST_END_TEST;

static gboolean
check_cuda_device (void)
{
  GstCudaContext *context;

  if (!gst_cuda_load_library ())
    return FALSE;

  context = gst_cuda_context_new (0);
  if (context) {
    gst_object_unref (context);
    return TRUE;
  }

  return FALSE;
}

static Suite *
cudaconverter_suite (void)
{
  Suite *s;
  TCase *tc_chain;

  s = suite_create ("cudaconverter");
  tc_chain = tcase_create ("general");

  suite_add_tcase (s, tc_chain);
  tcase_add_checked_fixture (tc_chain, setup_func, teardown_func);

  if (!check_cuda_device ())
    return s;

  tcase_add_test (tc_chain, test_alpha_property);
  tcase_add_test (tc_chain, test_blend_property);
  tcase_add_test (tc_chain, test_resampler_method_property);
  tcase_add_test (tc_chain, test_lanczos_nv12_downscale);
  tcase_add_test (tc_chain, test_lanczos_nv12_upscale);
  tcase_add_test (tc_chain, test_lanczos_nv12_extreme_reduction);
  tcase_add_test (tc_chain, test_lanczos_nv12_orientations);
  tcase_add_test (tc_chain, test_lanczos_odd_dimensions);
  tcase_add_test (tc_chain, test_lanczos_borders_and_crop);
  tcase_add_test (tc_chain, test_lanczos_rgba_and_color_convert);
  tcase_add_test (tc_chain, test_lanczos_premultiplied_alpha);

  return s;
}

GST_CHECK_MAIN_NOFORK (cudaconverter);
