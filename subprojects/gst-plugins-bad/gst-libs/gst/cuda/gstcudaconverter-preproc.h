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

#pragma once

#include <gst/cuda/gstcuda.h>

G_BEGIN_DECLS

#define GST_TYPE_CUDA_CONVERTER_PREPROC (gst_cuda_converter_preproc_get_type ())
G_DECLARE_FINAL_TYPE (GstCudaConverterPreproc, gst_cuda_converter_preproc,
    GST, CUDA_CONVERTER_PREPROC, GstObject);

typedef enum
{
  GST_CUDA_CONVERTER_PREPROC_ERROR = 0,
  /* Direct path wrote dst_frame directly; skip the main conversion kernel */
  GST_CUDA_CONVERTER_PREPROC_DONE,
  /* Input textures are ready for the main conversion kernel */
  GST_CUDA_CONVERTER_PREPROC_CONTINUE,
} GstCudaConverterPreprocResult;

typedef struct _GstCudaConverterPreprocParams
{
  gint src_x;
  gint src_y;
  gint src_width;
  gint src_height;
  gint dest_x;
  gint dest_y;
  gint dest_width;
  gint dest_height;
  GstVideoOrientationMethod video_direction;
  gboolean fill_border;
  gboolean do_convert;
  gboolean blend;
  gdouble alpha;
  gboolean premultiplied_alpha;
  GstVideoResamplerMethod resampler_method;
  GstVideoResamplerMethod chroma_resampler_method;
  CUfilter_mode filter_mode;
  gfloat border_color[4];
} GstCudaConverterPreprocParams;

GstCudaConverterPreproc *gst_cuda_converter_preproc_new (GstCudaContext * context,
    const GstVideoInfo * in_info, const GstVideoInfo * out_info,
    GstCudaStream * alloc_stream);

void gst_cuda_converter_preproc_get_texture_info (GstCudaConverterPreproc * self,
    GstVideoInfo * texture_info);

GstCudaConverterPreprocResult
gst_cuda_converter_preproc_process (GstCudaConverterPreproc * self,
    GstCudaStream * stream, GstVideoFrame * src_frame,
    GstVideoFrame * dst_frame, GstCudaMemory * cmem,
    const GstCudaConverterPreprocParams * params,
    CUtexObject texture[GST_VIDEO_MAX_COMPONENTS], gboolean * prescaled);

void gst_cuda_converter_preproc_drain (GstCudaConverterPreproc * self,
    GstCudaStream * stream, gboolean prescaled);

G_END_DECLS
