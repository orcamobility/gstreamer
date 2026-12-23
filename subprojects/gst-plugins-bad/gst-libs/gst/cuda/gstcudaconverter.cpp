/* GStreamer
 * Copyright (C) 2022 Seungha Yang <seungha@centricular.com>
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

#include <gst/cuda/gstcuda.h>
#include <gst/cuda/gstcuda-private.h>
#include "gstcudaloader-private.h"
#include <gst/cuda/gstcudanvrtc-private.h>
#include <algorithm>
#include <math.h>
#include <string.h>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>
#include "kernel/gstcudaconverter.cu"
#include "kernel/gstcudaconverter-unpack.cu"
#include "kernel/gstcudaconverter-lanczos.cu"

/* *INDENT-OFF* */
#ifdef NVCODEC_CUDA_PRECOMPILED
#include "kernel/converter_ptx.h"
#else
static std::unordered_map<std::string, const char *> g_precompiled_ptx_table;
#endif

static std::unordered_map<std::string, const char *> g_cubin_table;
static std::unordered_map<std::string, const char *> g_ptx_table;
/* Bounded process-lifetime cache of context-independent CUDA 12+ libraries
 * (matching g_cubin_table/g_ptx_table) so converter disposal never triggers
 * context-wide cuModuleUnload synchronization. */
static std::unordered_map<std::string, GstCudaLibraryHandle> g_library_table;
static std::mutex g_kernel_table_lock;
/* *INDENT-ON* */

GST_DEBUG_CATEGORY_STATIC (gst_cuda_converter_debug);
#define GST_CAT_DEFAULT gst_cuda_converter_debug

#define CUDA_BLOCK_X 16
#define CUDA_BLOCK_Y 16
#define DIV_UP(size,block) (((size) + ((block) - 1)) / (block))

/* from GstD3D11 */
struct GstCudaColorMatrix
{
  gdouble matrix[3][3];
  gdouble offset[3];
  gdouble min[3];
  gdouble max[3];
};

static gchar *
gst_cuda_dump_color_matrix (GstCudaColorMatrix * matrix)
{
  /* *INDENT-OFF* */
  static const gchar format[] =
      "[MATRIX]\n"
      "|% .6f, % .6f, % .6f|\n"
      "|% .6f, % .6f, % .6f|\n"
      "|% .6f, % .6f, % .6f|\n"
      "[OFFSET]\n"
      "|% .6f, % .6f, % .6f|\n"
      "[MIN]\n"
      "|% .6f, % .6f, % .6f|\n"
      "[MAX]\n"
      "|% .6f, % .6f, % .6f|";
  /* *INDENT-ON* */

  return g_strdup_printf (format,
      matrix->matrix[0][0], matrix->matrix[0][1], matrix->matrix[0][2],
      matrix->matrix[1][0], matrix->matrix[1][1], matrix->matrix[1][2],
      matrix->matrix[2][0], matrix->matrix[2][1], matrix->matrix[2][2],
      matrix->offset[0], matrix->offset[1], matrix->offset[2],
      matrix->min[0], matrix->min[1], matrix->min[2],
      matrix->max[0], matrix->max[1], matrix->max[2]);
}

static void
color_matrix_copy (GstCudaColorMatrix * dst, const GstCudaColorMatrix * src)
{
  for (guint i = 0; i < 3; i++) {
    for (guint j = 0; j < 3; j++) {
      dst->matrix[i][j] = src->matrix[i][j];
    }
  }
}

static void
color_matrix_multiply (GstCudaColorMatrix * dst, GstCudaColorMatrix * a,
    GstCudaColorMatrix * b)
{
  GstCudaColorMatrix tmp;

  for (guint i = 0; i < 3; i++) {
    for (guint j = 0; j < 3; j++) {
      gdouble val = 0;
      for (guint k = 0; k < 3; k++) {
        val += a->matrix[i][k] * b->matrix[k][j];
      }

      tmp.matrix[i][j] = val;
    }
  }

  color_matrix_copy (dst, &tmp);
}

static void
color_matrix_identity (GstCudaColorMatrix * m)
{
  for (guint i = 0; i < 3; i++) {
    for (guint j = 0; j < 3; j++) {
      if (i == j)
        m->matrix[i][j] = 1.0;
      else
        m->matrix[i][j] = 0;
    }
  }
}

/**
 * gst_cuda_color_range_adjust_matrix_unorm:
 * @in_info: a #GstVideoInfo
 * @out_info: a #GstVideoInfo
 * @matrix: a #GstCudaColorMatrix
 *
 * Calculates matrix for color range adjustment. Both input and output
 * signals are in normalized [0.0..1.0] space.
 *
 * Resulting values can be calculated by
 * | Yout |                           | Yin |   | matrix.offset[0] |
 * | Uout | = clamp ( matrix.matrix * | Uin | + | matrix.offset[1] |, matrix.min, matrix.max )
 * | Vout |                           | Vin |   | matrix.offset[2] |
 *
 * Returns: %TRUE if successful
 */
static gboolean
gst_cuda_color_range_adjust_matrix_unorm (const GstVideoInfo * in_info,
    const GstVideoInfo * out_info, GstCudaColorMatrix * matrix)
{
  gboolean in_rgb, out_rgb;
  gdouble in_offset[GST_VIDEO_MAX_COMPONENTS];
  gdouble in_scale[GST_VIDEO_MAX_COMPONENTS];
  gdouble out_offset[GST_VIDEO_MAX_COMPONENTS];
  gdouble out_scale[GST_VIDEO_MAX_COMPONENTS];
  gdouble in_depth[GST_VIDEO_MAX_COMPONENTS];
  gdouble out_depth[GST_VIDEO_MAX_COMPONENTS];
  GstVideoColorRange in_range;
  GstVideoColorRange out_range;
  gdouble src_fullscale, dst_fullscale;

  memset (matrix, 0, sizeof (GstCudaColorMatrix));
  for (guint i = 0; i < 3; i++) {
    matrix->matrix[i][i] = 1.0;
    matrix->matrix[i][i] = 1.0;
    matrix->matrix[i][i] = 1.0;
    matrix->max[i] = 1.0;
  }

  in_rgb = GST_VIDEO_INFO_IS_RGB (in_info);
  out_rgb = GST_VIDEO_INFO_IS_RGB (out_info);

  if (in_rgb != out_rgb) {
    GST_WARNING ("Invalid format conversion");
    return FALSE;
  }

  in_range = in_info->colorimetry.range;
  out_range = out_info->colorimetry.range;

  if (in_range == GST_VIDEO_COLOR_RANGE_UNKNOWN) {
    GST_WARNING ("Unknown input color range");
    if (in_rgb || GST_VIDEO_INFO_IS_GRAY (in_info))
      in_range = GST_VIDEO_COLOR_RANGE_0_255;
    else
      in_range = GST_VIDEO_COLOR_RANGE_16_235;
  }

  if (out_range == GST_VIDEO_COLOR_RANGE_UNKNOWN) {
    GST_WARNING ("Unknown output color range");
    if (out_rgb || GST_VIDEO_INFO_IS_GRAY (out_info))
      out_range = GST_VIDEO_COLOR_RANGE_0_255;
    else
      out_range = GST_VIDEO_COLOR_RANGE_16_235;
  }

  gst_video_color_range_offsets_full (in_range,
      in_info->finfo, in_offset, in_scale, in_depth);
  gst_video_color_range_offsets_full (out_range,
      out_info->finfo, out_offset, out_scale, out_depth);

  src_fullscale = in_depth[0];
  dst_fullscale = out_depth[0];

  matrix->min[0] = matrix->min[1] = matrix->min[2] =
      (gdouble) out_offset[0] / dst_fullscale;

  matrix->max[0] = (out_scale[0] + out_offset[0]) / dst_fullscale;
  matrix->max[1] = matrix->max[2] =
      (out_scale[1] + out_offset[0]) / dst_fullscale;

  if (in_info->colorimetry.range == out_info->colorimetry.range) {
    GST_DEBUG ("Same color range");
    return TRUE;
  }

  /* Formula
   *
   * 1) Scales and offset compensates input to [0..1] range
   * SRC_NORM[i] = (src[i] * src_fullscale - in_offset[i]) / in_scale[i]
   *             = (src[i] * src_fullscale / in_scale[i]) - in_offset[i] / in_scale[i]
   *
   * 2) Reverse to output UNIT scale
   * DST_UINT[i] = SRC_NORM[i] * out_scale[i] + out_offset[i]
   *             = src[i] * src_fullscale * out_scale[i] / in_scale[i]
   *               - in_offset[i] * out_scale[i] / in_scale[i]
   *               + out_offset[i]
   *
   * 3) Back to [0..1] scale
   * dst[i] = DST_UINT[i] / dst_fullscale
   *        = COEFF[i] * src[i] + OFF[i]
   * where
   *             src_fullscale * out_scale[i]
   * COEFF[i] = ------------------------------
   *             dst_fullscale * in_scale[i]
   *
   *            out_offset[i]     in_offset[i] * out_scale[i]
   * OFF[i] =  -------------- -  ------------------------------
   *            dst_fullscale     dst_fullscale * in_scale[i]
   */
  for (guint i = 0; i < 3; i++) {
    matrix->matrix[i][i] = (src_fullscale * out_scale[i]) /
        (dst_fullscale * in_scale[i]);
    matrix->offset[i] = (out_offset[i] / dst_fullscale) -
        ((gdouble) in_offset[i] * out_scale[i] / (dst_fullscale * in_scale[i]));
  }

  return TRUE;
}

/**
 * gst_cuda_yuv_to_rgb_matrix_unorm:
 * @in_yuv_info: a #GstVideoInfo of input YUV signal
 * @out_rgb_info: a #GstVideoInfo of output RGB signal
 * @matrix: a #GstCudaColorMatrix
 *
 * Calculates transform matrix from YUV to RGB conversion. Both input and output
 * signals are in normalized [0.0..1.0] space and additional gamma decoding
 * or primary/transfer function transform is not performed by this matrix.
 *
 * Resulting non-linear RGB values can be calculated by
 * | R' |                           | Y' |   | matrix.offset[0] |
 * | G' | = clamp ( matrix.matrix * | Cb | + | matrix.offset[1] | matrix.min, matrix.max )
 * | B' |                           | Cr |   | matrix.offset[2] |
 *
 * Returns: %TRUE if successful
 */
static gboolean
gst_cuda_yuv_to_rgb_matrix_unorm (const GstVideoInfo * in_yuv_info,
    const GstVideoInfo * out_rgb_info, GstCudaColorMatrix * matrix)
{
  gdouble offset[4], scale[4], depth[4];
  gdouble Kr, Kb, Kg;

  /*
   * <Formula>
   *
   * Input: Unsigned normalized Y'CbCr(unorm), [0.0..1.0] range
   * Output: Unsigned normalized non-linear R'G'B'(unorm), [0.0..1.0] range
   *
   * 1) Y'CbCr(unorm) to scaled Y'CbCr
   * | Y' |     | Y'(unorm) |
   * | Cb | = S | Cb(unorm) |
   * | Cb |     | Cr(unorm) |
   * where S = (2 ^ bitdepth) - 1
   *
   * 2) Y'CbCr to YPbPr
   * Y  = (Y' - offsetY )    / scaleY
   * Pb = [(Cb - offsetCbCr) / scaleCbCr]
   * Pr = [(Cr - offsetCrCr) / scaleCrCr]
   * =>
   * Y  = Y'(unorm) * Sy  + Oy
   * Pb = Cb(unorm) * Suv + Ouv
   * Pb = Cr(unorm) * Suv + Ouv
   * where
   * Sy  = S / scaleY
   * Suv = S / scaleCbCr
   * Oy  = -(offsetY / scaleY)
   * Ouv = -(offsetCbCr / scaleCbCr)
   *
   * 3) YPbPr to R'G'B'
   * | R' |      | Y  |
   * | G' | = M *| Pb |
   * | B' |      | Pr |
   * where
   *     | vecR |
   * M = | vecG |
   *     | vecB |
   * vecR = | 1,         0           ,       2(1 - Kr)      |
   * vecG = | 1, -(Kb/Kg) * 2(1 - Kb), -(Kr/Kg) * 2(1 - Kr) |
   * vecB = | 1,       2(1 - Kb)     ,          0           |
   * =>
   * R' = dot(vecR, (Syuv * Y'CbCr(unorm))) + dot(vecR, Offset)
   * G' = dot(vecG, (Svuy * Y'CbCr(unorm))) + dot(vecG, Offset)
   * B' = dot(vecB, (Syuv * Y'CbCr(unorm)) + dot(vecB, Offset)
   * where
   *        | Sy,   0,   0 |
   * Syuv = |  0, Suv,   0 |
   *        |  0    0, Suv |
   *
   *          | Oy  |
   * Offset = | Ouv |
   *          | Ouv |
   *
   * 4) YUV -> RGB matrix
   * | R' |            | Y'(unorm) |   | offsetA |
   * | G' | = Matrix * | Cb(unorm) | + | offsetB |
   * | B' |            | Cr(unorm) |   | offsetC |
   *
   * where
   *          | vecR |
   * Matrix = | vecG | * Syuv
   *          | vecB |
   *
   * offsetA = dot(vecR, Offset)
   * offsetB = dot(vecG, Offset)
   * offsetC = dot(vecB, Offset)
   *
   * 4) Consider 16-235 scale RGB
   * RGBfull(0..255) -> RGBfull(16..235) matrix is represented by
   * | Rs |      | Rf |   | Or |
   * | Gs | = Ms | Gf | + | Og |
   * | Bs |      | Bf |   | Ob |
   *
   * Combining all matrix into
   * | Rs |                   | Y'(unorm) |   | offsetA |     | Or |
   * | Gs | = Ms * ( Matrix * | Cb(unorm) | + | offsetB | ) + | Og |
   * | Bs |                   | Cr(unorm) |   | offsetC |     | Ob |
   *
   *                        | Y'(unorm) |      | offsetA |   | Or |
   *        = Ms * Matrix * | Cb(unorm) | + Ms | offsetB | + | Og |
   *                        | Cr(unorm) |      | offsetC |   | Ob |
   */

  memset (matrix, 0, sizeof (GstCudaColorMatrix));
  for (guint i = 0; i < 3; i++)
    matrix->max[i] = 1.0;

  gst_video_color_range_offsets_full (in_yuv_info->colorimetry.range,
      in_yuv_info->finfo, offset, scale, depth);

  if (gst_video_color_matrix_get_Kr_Kb (in_yuv_info->colorimetry.matrix,
          &Kr, &Kb)) {
    gdouble S;
    gdouble Sy, Suv;
    gdouble Oy, Ouv;
    gdouble vecR[3], vecG[3], vecB[3];

    Kg = 1.0 - Kr - Kb;

    vecR[0] = 1.0;
    vecR[1] = 0;
    vecR[2] = 2 * (1 - Kr);

    vecG[0] = 1.0;
    vecG[1] = -(Kb / Kg) * 2 * (1 - Kb);
    vecG[2] = -(Kr / Kg) * 2 * (1 - Kr);

    vecB[0] = 1.0;
    vecB[1] = 2 * (1 - Kb);
    vecB[2] = 0;

    /* Assume all components has the same bitdepth */
    S = depth[0];
    Sy = (gdouble) S / scale[0];
    Suv = (gdouble) S / scale[1];
    Oy = -((gdouble) offset[0] / scale[0]);
    Ouv = -((gdouble) offset[1] / scale[1]);

    matrix->matrix[0][0] = Sy * vecR[0];
    matrix->matrix[1][0] = Sy * vecG[0];
    matrix->matrix[2][0] = Sy * vecB[0];

    matrix->matrix[0][1] = Suv * vecR[1];
    matrix->matrix[1][1] = Suv * vecG[1];
    matrix->matrix[2][1] = Suv * vecB[1];

    matrix->matrix[0][2] = Suv * vecR[2];
    matrix->matrix[1][2] = Suv * vecG[2];
    matrix->matrix[2][2] = Suv * vecB[2];

    matrix->offset[0] = vecR[0] * Oy + vecR[1] * Ouv + vecR[2] * Ouv;
    matrix->offset[1] = vecG[0] * Oy + vecG[1] * Ouv + vecG[2] * Ouv;
    matrix->offset[2] = vecB[0] * Oy + vecB[1] * Ouv + vecB[2] * Ouv;

    /* Apply RGB range scale matrix */
    if (out_rgb_info->colorimetry.range == GST_VIDEO_COLOR_RANGE_16_235) {
      GstCudaColorMatrix scale_matrix, rst;
      GstVideoInfo full_rgb = *out_rgb_info;

      full_rgb.colorimetry.range = GST_VIDEO_COLOR_RANGE_0_255;

      if (gst_cuda_color_range_adjust_matrix_unorm (&full_rgb,
              out_rgb_info, &scale_matrix)) {
        /* Ms * Matrix */
        color_matrix_multiply (&rst, &scale_matrix, matrix);

        /* Ms * transform offsets */
        for (guint i = 0; i < 3; i++) {
          gdouble val = 0;
          for (guint j = 0; j < 3; j++) {
            val += scale_matrix.matrix[i][j] * matrix->offset[j];
          }
          rst.offset[i] = val + scale_matrix.offset[i];
        }

        /* copy back to output matrix */
        for (guint i = 0; i < 3; i++) {
          for (guint j = 0; j < 3; j++) {
            matrix->matrix[i][j] = rst.matrix[i][j];
          }
          matrix->offset[i] = rst.offset[i];
          matrix->min[i] = scale_matrix.min[i];
          matrix->max[i] = scale_matrix.max[i];
        }
      }
    }
  } else {
    /* Unknown matrix */
    matrix->matrix[0][0] = 1.0;
    matrix->matrix[1][1] = 1.0;
    matrix->matrix[2][2] = 1.0;
  }

  return TRUE;
}

/**
 * gst_cuda_rgb_to_yuv_matrix_unorm:
 * @in_rgb_info: a #GstVideoInfo of input RGB signal
 * @out_yuv_info: a #GstVideoInfo of output YUV signal
 * @matrix: a #GstCudaColorMatrix
 *
 * Calculates transform matrix from RGB to YUV conversion. Both input and output
 * signals are in normalized [0.0..1.0] space and additional gamma decoding
 * or primary/transfer function transform is not performed by this matrix.
 *
 * Resulting RGB values can be calculated by
 * | Y' |                           | R' |   | matrix.offset[0] |
 * | Cb | = clamp ( matrix.matrix * | G' | + | matrix.offset[1] |, matrix.min, matrix.max )
 * | Cr |                           | B' |   | matrix.offset[2] |
 *
 * Returns: %TRUE if successful
 */
static gboolean
gst_cuda_rgb_to_yuv_matrix_unorm (const GstVideoInfo * in_rgb_info,
    const GstVideoInfo * out_yuv_info, GstCudaColorMatrix * matrix)
{
  gdouble offset[4], scale[4], depth[4];
  gdouble Kr, Kb, Kg;

  /*
   * <Formula>
   *
   * Input: Unsigned normalized non-linear R'G'B'(unorm), [0.0..1.0] range
   * Output: Unsigned normalized Y'CbCr(unorm), [0.0..1.0] range
   *
   * 1) R'G'B' to YPbPr
   * | Y  |      | R' |
   * | Pb | = M *| G' |
   * | Pr |      | B' |
   * where
   *     | vecY |
   * M = | vecU |
   *     | vecV |
   * vecY = |       Kr      ,       Kg      ,      Kb       |
   * vecU = | -0.5*Kr/(1-Kb), -0.5*Kg/(1-Kb),     0.5       |
   * vecV = |      0.5      , -0.5*Kg/(1-Kr), -0.5*Kb(1-Kr) |
   *
   * 2) YPbPr to Y'CbCr(unorm)
   * Y'(unorm) = (Y  * scaleY + offsetY)       / S
   * Cb(unorm) = (Pb * scaleCbCr + offsetCbCr) / S
   * Cr(unorm) = (Pr * scaleCbCr + offsetCbCr) / S
   * =>
   * Y'(unorm) = (Y  * scaleY    / S) + (offsetY    / S)
   * Cb(unorm) = (Pb * scaleCbCr / S) + (offsetCbCr / S)
   * Cr(unorm) = (Pb * scaleCbCr / S) + (offsetCbCr / S)
   * where S = (2 ^ bitdepth) - 1
   *
   * 3) RGB -> YUV matrix
   * | Y'(unorm) |            | R' |   | offsetA |
   * | Cb(unorm) | = Matrix * | G' | + | offsetB |
   * | Cr(unorm) |            | B' |   | offsetC |
   *
   * where
   *          | (scaleY/S)    * vecY |
   * Matrix = | (scaleCbCr/S) * vecU |
   *          | (scaleCbCr/S) * vecV |
   *
   * offsetA = offsetY    / S
   * offsetB = offsetCbCr / S
   * offsetC = offsetCbCr / S
   *
   * 4) Consider 16-235 scale RGB
   * RGBstudio(16..235) -> RGBfull(0..255) matrix is represented by
   * | Rf |      | Rs |   | Or |
   * | Gf | = Ms | Gs | + | Og |
   * | Bf |      | Bs |   | Ob |
   *
   * Combining all matrix into
   * | Y'(unorm) |                 | Rs |   | Or |     | offsetA |
   * | Cb(unorm) | = Matrix * ( Ms | Gs | + | Og | ) + | offsetB |
   * | Cr(unorm) |                 | Bs |   | Ob |     | offsetC |
   *
   *                             | Rs |          | Or |   | offsetA |
   *               = Matrix * Ms | Gs | + Matrix | Og | + | offsetB |
   *                             | Bs |          | Ob |   | offsetB |
   */

  memset (matrix, 0, sizeof (GstCudaColorMatrix));
  for (guint i = 0; i < 3; i++)
    matrix->max[i] = 1.0;

  gst_video_color_range_offsets_full (out_yuv_info->colorimetry.range,
      out_yuv_info->finfo, offset, scale, depth);

  if (gst_video_color_matrix_get_Kr_Kb (out_yuv_info->colorimetry.matrix,
          &Kr, &Kb)) {
    gdouble S;
    gdouble Sy, Suv;
    gdouble Oy, Ouv;
    gdouble vecY[3], vecU[3], vecV[3];

    Kg = 1.0 - Kr - Kb;

    vecY[0] = Kr;
    vecY[1] = Kg;
    vecY[2] = Kb;

    vecU[0] = -0.5 * Kr / (1 - Kb);
    vecU[1] = -0.5 * Kg / (1 - Kb);
    vecU[2] = 0.5;

    vecV[0] = 0.5;
    vecV[1] = -0.5 * Kg / (1 - Kr);
    vecV[2] = -0.5 * Kb / (1 - Kr);

    /* Assume all components has the same bitdepth */
    S = depth[0];
    Sy = (gdouble) scale[0] / S;
    Suv = (gdouble) scale[1] / S;
    Oy = (gdouble) offset[0] / S;
    Ouv = (gdouble) offset[1] / S;

    for (guint i = 0; i < 3; i++) {
      matrix->matrix[0][i] = Sy * vecY[i];
      matrix->matrix[1][i] = Suv * vecU[i];
      matrix->matrix[2][i] = Suv * vecV[i];
    }

    matrix->offset[0] = Oy;
    matrix->offset[1] = Ouv;
    matrix->offset[2] = Ouv;

    matrix->min[0] = Oy;
    matrix->min[1] = Oy;
    matrix->min[2] = Oy;

    matrix->max[0] = ((gdouble) scale[0] + offset[0]) / S;
    matrix->max[1] = ((gdouble) scale[1] + offset[0]) / S;
    matrix->max[2] = ((gdouble) scale[1] + offset[0]) / S;

    /* Apply RGB range scale matrix */
    if (in_rgb_info->colorimetry.range == GST_VIDEO_COLOR_RANGE_16_235) {
      GstCudaColorMatrix scale_matrix, rst;
      GstVideoInfo full_rgb = *in_rgb_info;

      full_rgb.colorimetry.range = GST_VIDEO_COLOR_RANGE_0_255;

      if (gst_cuda_color_range_adjust_matrix_unorm (in_rgb_info,
              &full_rgb, &scale_matrix)) {
        /* Matrix * Ms */
        color_matrix_multiply (&rst, matrix, &scale_matrix);

        /* Matrix * scale offsets */
        for (guint i = 0; i < 3; i++) {
          gdouble val = 0;
          for (guint j = 0; j < 3; j++) {
            val += matrix->matrix[i][j] * scale_matrix.offset[j];
          }
          rst.offset[i] = val + matrix->offset[i];
        }

        /* copy back to output matrix */
        for (guint i = 0; i < 3; i++) {
          for (guint j = 0; j < 3; j++) {
            matrix->matrix[i][j] = rst.matrix[i][j];
          }
          matrix->offset[i] = rst.offset[i];
        }
      }
    }
  } else {
    /* Unknown matrix */
    matrix->matrix[0][0] = 1.0;
    matrix->matrix[1][1] = 1.0;
    matrix->matrix[2][2] = 1.0;
  }

  return TRUE;
}

struct ColorMatrix
{
  float coeffX[3];
  float coeffY[3];
  float coeffZ[3];
  float offset[3];
  float min[3];
  float max[3];
};

struct ConstBuffer
{
  ColorMatrix convert_matrix;
  int out_width;
  int out_height;
  int left;
  int top;
  int right;
  int bottom;
  int view_width;
  int view_height;
  float border_x;
  float border_y;
  float border_z;
  float border_w;
  int fill_border;
  float alpha;
  int do_blend;
  int do_convert;
  int premultiplied_alpha;
  float transform_u[2];
  float transform_v[2];
  float transform_offset[2];
};

#define COLOR_SPACE_IDENTITY "color_space_identity"
#define COLOR_SPACE_CONVERT "color_space_convert"

#define SAMPLE_YUV_PLANAR "I420"
#define SAMPLE_YV12 "YV12"
#define SAMPLE_YUV_PLANAR_10BIS "I420_10"
#define SAMPLE_YUV_PLANAR_12BIS "I420_12"
#define SAMPLE_SEMI_PLANAR "NV12"
#define SAMPLE_SEMI_PLANAR_SWAP "NV21"
#define SAMPLE_RGBA "RGBA"
#define SAMPLE_BGRA "BGRA"
#define SAMPLE_RGBx "RGBx"
#define SAMPLE_BGRx "BGRx"
#define SAMPLE_ARGB "ARGB"
/* same as ARGB */
#define SAMPLE_ABGR "ABGR"
#define SAMPLE_RGBP "RGBP"
#define SAMPLE_BGRP "BGRP"
#define SAMPLE_GBR "GBR"
#define SAMPLE_GBR_10 "GBR_10"
#define SAMPLE_GBR_12 "GBR_12"
#define SAMPLE_GBRA "GBRA"
#define SAMPLE_VUYA "VUYA"

typedef struct _TextureFormat
{
  GstVideoFormat format;
  CUarray_format array_format[GST_VIDEO_MAX_COMPONENTS];
  guint channels[GST_VIDEO_MAX_COMPONENTS];
  const gchar *sample_func;
} TextureFormat;

#define CU_AD_FORMAT_NONE ((CUarray_format)0)
#define MAKE_FORMAT_YUV_PLANAR(f,cf,sample_func) \
  { GST_VIDEO_FORMAT_ ##f,  { CU_AD_FORMAT_ ##cf, CU_AD_FORMAT_ ##cf, \
      CU_AD_FORMAT_ ##cf, CU_AD_FORMAT_NONE },  {1, 1, 1, 0}, sample_func }
#define MAKE_FORMAT_YUV_SEMI_PLANAR(f,cf,sample_func) \
  { GST_VIDEO_FORMAT_ ##f,  { CU_AD_FORMAT_ ##cf, CU_AD_FORMAT_ ##cf, \
      CU_AD_FORMAT_NONE, CU_AD_FORMAT_NONE }, {1, 2, 0, 0}, sample_func }
#define MAKE_FORMAT_RGB(f,cf,sample_func) \
  { GST_VIDEO_FORMAT_ ##f,  { CU_AD_FORMAT_ ##cf, CU_AD_FORMAT_NONE, \
      CU_AD_FORMAT_NONE, CU_AD_FORMAT_NONE }, {4, 0, 0, 0}, sample_func }
#define MAKE_FORMAT_RGBP(f,cf,sample_func) \
  { GST_VIDEO_FORMAT_ ##f,  { CU_AD_FORMAT_ ##cf, CU_AD_FORMAT_ ##cf, \
      CU_AD_FORMAT_ ##cf, CU_AD_FORMAT_NONE }, {1, 1, 1, 0}, sample_func }
#define MAKE_FORMAT_RGBAP(f,cf,sample_func) \
  { GST_VIDEO_FORMAT_ ##f,  { CU_AD_FORMAT_ ##cf, CU_AD_FORMAT_ ##cf, \
      CU_AD_FORMAT_ ##cf, CU_AD_FORMAT_ ##cf }, {1, 1, 1, 1}, sample_func }

static const TextureFormat format_map[] = {
  MAKE_FORMAT_YUV_PLANAR (I420, UNSIGNED_INT8, SAMPLE_YUV_PLANAR),
  MAKE_FORMAT_YUV_PLANAR (YV12, UNSIGNED_INT8, SAMPLE_YV12),
  MAKE_FORMAT_YUV_SEMI_PLANAR (NV12, UNSIGNED_INT8, SAMPLE_SEMI_PLANAR),
  MAKE_FORMAT_YUV_SEMI_PLANAR (NV21, UNSIGNED_INT8, SAMPLE_SEMI_PLANAR_SWAP),
  MAKE_FORMAT_YUV_SEMI_PLANAR (P010_10LE, UNSIGNED_INT16, SAMPLE_SEMI_PLANAR),
  MAKE_FORMAT_YUV_SEMI_PLANAR (P012_LE, UNSIGNED_INT16, SAMPLE_SEMI_PLANAR),
  MAKE_FORMAT_YUV_SEMI_PLANAR (P016_LE, UNSIGNED_INT16, SAMPLE_SEMI_PLANAR),
  MAKE_FORMAT_YUV_PLANAR (I420_10LE, UNSIGNED_INT16, SAMPLE_YUV_PLANAR_10BIS),
  MAKE_FORMAT_YUV_PLANAR (I420_12LE, UNSIGNED_INT16, SAMPLE_YUV_PLANAR_12BIS),
  MAKE_FORMAT_YUV_PLANAR (Y444, UNSIGNED_INT8, SAMPLE_YUV_PLANAR),
  MAKE_FORMAT_YUV_PLANAR (Y444_10LE, UNSIGNED_INT16, SAMPLE_YUV_PLANAR_10BIS),
  MAKE_FORMAT_YUV_PLANAR (Y444_12LE, UNSIGNED_INT16, SAMPLE_YUV_PLANAR_12BIS),
  MAKE_FORMAT_YUV_PLANAR (Y444_16LE, UNSIGNED_INT16, SAMPLE_YUV_PLANAR),
  MAKE_FORMAT_RGB (RGBA, UNSIGNED_INT8, SAMPLE_RGBA),
  MAKE_FORMAT_RGB (BGRA, UNSIGNED_INT8, SAMPLE_BGRA),
  MAKE_FORMAT_RGB (RGBx, UNSIGNED_INT8, SAMPLE_RGBx),
  MAKE_FORMAT_RGB (BGRx, UNSIGNED_INT8, SAMPLE_BGRx),
  MAKE_FORMAT_RGB (ARGB, UNSIGNED_INT8, SAMPLE_ARGB),
  MAKE_FORMAT_RGB (ARGB64, UNSIGNED_INT16, SAMPLE_ARGB),
  MAKE_FORMAT_RGB (ABGR, UNSIGNED_INT8, SAMPLE_ABGR),
  MAKE_FORMAT_YUV_PLANAR (Y42B, UNSIGNED_INT8, SAMPLE_YUV_PLANAR),
  MAKE_FORMAT_YUV_PLANAR (I422_10LE, UNSIGNED_INT16, SAMPLE_YUV_PLANAR_10BIS),
  MAKE_FORMAT_YUV_PLANAR (I422_12LE, UNSIGNED_INT16, SAMPLE_YUV_PLANAR_12BIS),
  MAKE_FORMAT_RGBP (RGBP, UNSIGNED_INT8, SAMPLE_RGBP),
  MAKE_FORMAT_RGBP (BGRP, UNSIGNED_INT8, SAMPLE_BGRP),
  MAKE_FORMAT_RGBP (GBR, UNSIGNED_INT8, SAMPLE_GBR),
  MAKE_FORMAT_RGBP (GBR_10LE, UNSIGNED_INT16, SAMPLE_GBR_10),
  MAKE_FORMAT_RGBP (GBR_12LE, UNSIGNED_INT16, SAMPLE_GBR_12),
  MAKE_FORMAT_RGBP (GBR_16LE, UNSIGNED_INT16, SAMPLE_GBR),
  MAKE_FORMAT_RGBAP (GBRA, UNSIGNED_INT8, SAMPLE_GBRA),
  MAKE_FORMAT_RGB (VUYA, UNSIGNED_INT8, SAMPLE_VUYA),
};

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

enum
{
  PROP_0,
  PROP_DEST_X,
  PROP_DEST_Y,
  PROP_DEST_WIDTH,
  PROP_DEST_HEIGHT,
  PROP_SRC_X,
  PROP_SRC_Y,
  PROP_SRC_WIDTH,
  PROP_SRC_HEIGHT,
  PROP_FILL_BORDER,
  PROP_VIDEO_DIRECTION,
  PROP_ALPHA,
  PROP_BLEND,
  PROP_SRC_ALPHA_MODE,
  PROP_RESAMPLER_METHOD,
  PROP_CHROMA_RESAMPLER_METHOD,
};

GType
gst_cuda_converter_alpha_mode_get_type (void)
{
  static GType type = 0;
  static const GEnumValue alpha_mode[] = {
    {GST_CUDA_CONVERTER_ALPHA_MODE_UNSPECIFIED,
        "GST_CUDA_CONVERTER_ALPHA_MODE_UNSPECIFIED", "unspecified"},
    {GST_CUDA_CONVERTER_ALPHA_MODE_PREMULTIPLIED,
        "GST_CUDA_CONVERTER_ALPHA_MODE_PREMULTIPLIED", "premultiplied"},
    {GST_CUDA_CONVERTER_ALPHA_MODE_STRAIGHT,
        "GST_CUDA_CONVERTER_ALPHA_MODE_STRAIGHT", "straight"},
    {0, nullptr, nullptr},
  };

  GST_CUDA_CALL_ONCE_BEGIN {
    type = g_enum_register_static ("GstCudaConverterAlphaMode", alpha_mode);
  } GST_CUDA_CALL_ONCE_END;

  return type;
}

struct _GstCudaConverterPrivate
{
  _GstCudaConverterPrivate ()
  {
    config = gst_structure_new_empty ("converter-config");
    const_buf = g_new0 (ConstBuffer, 1);
  }

   ~_GstCudaConverterPrivate ()
  {
    if (config)
      gst_structure_free (config);
    g_free (const_buf);
  }

  std::mutex lock;

  GstVideoInfo in_info;
  GstVideoInfo out_info;

  GstStructure *config = nullptr;

  GstVideoInfo texture_info;
  const TextureFormat *texture_fmt;
  gint texture_align;

  GstCudaMemory *fallback_mem = nullptr;
  ConstBuffer *const_buf = nullptr;

  CUmodule main_module = nullptr;
  CUfunction main_func = nullptr;

  CUmodule unpack_module = nullptr;
  CUfunction unpack_func = nullptr;

  CUmodule lanczos_module = nullptr;
  CUfunction lanczos_func = nullptr;
  CUfunction fill_border_func = nullptr;
  CUdeviceptr lanczos_params_dev = 0;
  gsize lanczos_params_cap = 0;
  guint32 lanczos_params_size = 0;
  GstCudaLanczosParamKey lanczos_key;
  gboolean lanczos_key_valid = FALSE;
  GstCudaMemory *lanczos_tmp_mem = nullptr;
  GstCudaStream *last_lanczos_stream = nullptr;
  gboolean last_lanczos_used_default_stream = FALSE;

  gboolean update_const_buf = FALSE;
  gint prev_src_width = 0;
  gint prev_src_height = 0;

  GstCudaStream *stream = nullptr;

  /* properties */
  gint dest_x = 0;
  gint dest_y = 0;
  gint dest_width = 0;
  gint dest_height = 0;
  gint src_x = 0;
  gint src_y = 0;
  gint src_width = 0;
  gint src_height = 0;
  GstVideoOrientationMethod video_direction = GST_VIDEO_ORIENTATION_IDENTITY;
  gboolean fill_border = FALSE;
  CUfilter_mode filter_mode = CU_TR_FILTER_MODE_LINEAR;
  GstVideoResamplerMethod resampler_method = GST_VIDEO_RESAMPLER_METHOD_LINEAR;
  GstVideoResamplerMethod chroma_resampler_method =
      GST_VIDEO_RESAMPLER_METHOD_LINEAR;
  gdouble alpha = 1.0;
  gboolean blend = FALSE;
  GstCudaConverterAlphaMode src_alpha_mode =
      GST_CUDA_CONVERTER_ALPHA_MODE_UNSPECIFIED;
};

static void gst_cuda_converter_dispose (GObject * object);
static void gst_cuda_converter_finalize (GObject * object);
static void gst_cuda_converter_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec);
static void gst_cuda_converter_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec);

#define gst_cuda_converter_parent_class parent_class
G_DEFINE_TYPE (GstCudaConverter, gst_cuda_converter, GST_TYPE_OBJECT);

static void
gst_cuda_converter_class_init (GstCudaConverterClass * klass)
{
  auto object_class = G_OBJECT_CLASS (klass);
  auto param_flags = (GParamFlags) (G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS);

  object_class->dispose = gst_cuda_converter_dispose;
  object_class->finalize = gst_cuda_converter_finalize;
  object_class->set_property = gst_cuda_converter_set_property;
  object_class->get_property = gst_cuda_converter_get_property;

  g_object_class_install_property (object_class, PROP_DEST_X,
      g_param_spec_int ("dest-x", "Dest X",
          "x position in the destination frame", G_MININT, G_MAXINT, 0,
          param_flags));
  g_object_class_install_property (object_class, PROP_DEST_Y,
      g_param_spec_int ("dest-y", "Dest Y",
          "y position in the destination frame", G_MININT, G_MAXINT, 0,
          param_flags));
  g_object_class_install_property (object_class, PROP_DEST_WIDTH,
      g_param_spec_int ("dest-width", "Dest Width",
          "Width in the destination frame", 0, G_MAXINT, 0, param_flags));
  g_object_class_install_property (object_class, PROP_DEST_HEIGHT,
      g_param_spec_int ("dest-height", "Dest Height",
          "Height in the destination frame", 0, G_MAXINT, 0, param_flags));
  g_object_class_install_property (object_class, PROP_SRC_X,
      g_param_spec_int ("src-x", "Src X",
          "x position in the source frame", G_MININT, G_MAXINT, 0,
          param_flags));
  g_object_class_install_property (object_class, PROP_SRC_Y,
      g_param_spec_int ("src-y", "Src Y",
          "y position in the source frame", G_MININT, G_MAXINT, 0,
          param_flags));
  g_object_class_install_property (object_class, PROP_SRC_WIDTH,
      g_param_spec_int ("src-width", "Src Width",
          "Width in the source frame", 0, G_MAXINT, 0, param_flags));
  g_object_class_install_property (object_class, PROP_SRC_HEIGHT,
      g_param_spec_int ("src-height", "Src Height",
          "Height in the source frame", 0, G_MAXINT, 0, param_flags));
  g_object_class_install_property (object_class, PROP_FILL_BORDER,
      g_param_spec_boolean ("fill-border", "Fill border",
          "Fill border", FALSE, param_flags));
  g_object_class_install_property (object_class, PROP_VIDEO_DIRECTION,
      g_param_spec_enum ("video-direction", "Video Direction",
          "Video direction", GST_TYPE_VIDEO_ORIENTATION_METHOD,
          GST_VIDEO_ORIENTATION_IDENTITY, param_flags));
  g_object_class_install_property (object_class, PROP_ALPHA,
      g_param_spec_double ("alpha", "Alpha",
          "The alpha color value to use", 0, 1.0, 1.0, param_flags));
  g_object_class_install_property (object_class, PROP_BLEND,
      g_param_spec_boolean ("blend", "Blend",
          "Enable alpha blending", FALSE, param_flags));
  g_object_class_install_property (object_class, PROP_SRC_ALPHA_MODE,
      g_param_spec_enum ("src-alpha-mode", "Source Alpha Mode",
          "Source alpha mode", GST_TYPE_CUDA_CONVERTER_ALPHA_MODE,
          GST_CUDA_CONVERTER_ALPHA_MODE_UNSPECIFIED, param_flags));
  /**
   * GstCudaConverter:resampler-method:
   *
   * Resampler method to use for scaling. Supported methods are
   * %GST_VIDEO_RESAMPLER_METHOD_NEAREST, %GST_VIDEO_RESAMPLER_METHOD_LINEAR,
   * and %GST_VIDEO_RESAMPLER_METHOD_LANCZOS.
   *
   * Since: 1.30
   */
  g_object_class_install_property (object_class, PROP_RESAMPLER_METHOD,
      g_param_spec_enum ("resampler-method", "Resampler Method",
          "Resampler method to use for scaling",
          GST_TYPE_VIDEO_RESAMPLER_METHOD, GST_VIDEO_RESAMPLER_METHOD_LINEAR,
          param_flags));

  /**
   * GstCudaConverter:chroma-resampler-method:
   *
   * Resampler method to use for subsampled chroma planes when
   * #GstCudaConverter:resampler-method is %GST_VIDEO_RESAMPLER_METHOD_LANCZOS.
   * Supported methods are %GST_VIDEO_RESAMPLER_METHOD_LINEAR and
   * %GST_VIDEO_RESAMPLER_METHOD_LANCZOS.
   *
   * Since: 1.30
   */
  g_object_class_install_property (object_class, PROP_CHROMA_RESAMPLER_METHOD,
      g_param_spec_enum ("chroma-resampler-method", "Chroma Resampler Method",
          "Resampler method to use for chroma scaling",
          GST_TYPE_VIDEO_RESAMPLER_METHOD, GST_VIDEO_RESAMPLER_METHOD_LINEAR,
          param_flags));

  GST_DEBUG_CATEGORY_INIT (gst_cuda_converter_debug,
      "cudaconverter", 0, "cudaconverter");
}

static void
gst_cuda_converter_init (GstCudaConverter * self)
{
  self->priv = new GstCudaConverterPrivate ();
}

static void
gst_cuda_converter_dispose (GObject * object)
{
  auto self = GST_CUDA_CONVERTER (object);
  auto priv = self->priv;
  auto stream = gst_cuda_stream_get_handle (priv->stream);

  if (self->context && gst_cuda_context_push (self->context)) {
    if (stream)
      CuStreamSynchronize (stream);

    if (priv->last_lanczos_stream) {
      auto lstream = gst_cuda_stream_get_handle (priv->last_lanczos_stream);
      if (lstream != stream)
        CuStreamSynchronize (lstream);
    } else if (priv->last_lanczos_used_default_stream) {
      CuStreamSynchronize (nullptr);
    }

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

    if (priv->main_module) {
      CuModuleUnload (priv->main_module);
      priv->main_module = nullptr;
    }

    gst_cuda_context_pop (nullptr);
  }

  if (priv->lanczos_tmp_mem) {
    gst_memory_unref ((GstMemory *) priv->lanczos_tmp_mem);
    priv->lanczos_tmp_mem = nullptr;
  }
  gst_clear_cuda_stream (&priv->last_lanczos_stream);

  if (priv->fallback_mem) {
    gst_memory_unref ((GstMemory *) priv->fallback_mem);
    priv->fallback_mem = nullptr;
  }

  gst_clear_cuda_stream (&priv->stream);
  gst_clear_object (&self->context);

  G_OBJECT_CLASS (parent_class)->dispose (object);
}

static void
gst_cuda_converter_finalize (GObject * object)
{
  auto self = GST_CUDA_CONVERTER (object);

  delete self->priv;

  G_OBJECT_CLASS (parent_class)->finalize (object);
}

static void
gst_cuda_converter_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec)
{
  auto self = GST_CUDA_CONVERTER (object);
  auto priv = self->priv;

  std::lock_guard < std::mutex > lk (priv->lock);
  switch (prop_id) {
    case PROP_DEST_X:
    {
      auto dest_x = g_value_get_int (value);
      if (priv->dest_x != dest_x) {
        priv->update_const_buf = TRUE;
        priv->dest_x = dest_x;
        priv->const_buf->left = dest_x;
        priv->const_buf->right = priv->dest_x + priv->dest_width;
      }
      break;
    }
    case PROP_DEST_Y:
    {
      auto dest_y = g_value_get_int (value);
      if (priv->dest_y != dest_y) {
        priv->update_const_buf = TRUE;
        priv->dest_y = dest_y;
        priv->const_buf->top = dest_y;
        priv->const_buf->bottom = priv->dest_y + priv->dest_height;
      }
      break;
    }
    case PROP_DEST_WIDTH:
    {
      auto dest_width = g_value_get_int (value);
      if (priv->dest_width != dest_width) {
        priv->update_const_buf = TRUE;
        priv->dest_width = dest_width;
        priv->const_buf->right = priv->dest_x + dest_width;
        priv->const_buf->view_width = dest_width;
      }
      break;
    }
    case PROP_DEST_HEIGHT:
    {
      auto dest_height = g_value_get_int (value);
      if (priv->dest_height != dest_height) {
        priv->update_const_buf = TRUE;
        priv->dest_height = dest_height;
        priv->const_buf->bottom = priv->dest_y + dest_height;
        priv->const_buf->view_height = dest_height;
      }
      break;
    }
    case PROP_SRC_X:
    {
      auto src_x = g_value_get_int (value);
      if (priv->src_x != src_x) {
        priv->src_x = src_x;
        priv->update_const_buf = TRUE;
      }
      break;
    }
    case PROP_SRC_Y:
    {
      auto src_y = g_value_get_int (value);
      if (priv->src_y != src_y) {
        priv->src_y = src_y;
        priv->update_const_buf = TRUE;
      }
      break;
    }
    case PROP_SRC_WIDTH:
    {
      auto src_width = g_value_get_int (value);
      if (priv->src_width != src_width) {
        priv->src_width = src_width;
        priv->update_const_buf = TRUE;
      }
      break;
    }
    case PROP_SRC_HEIGHT:
    {
      auto src_height = g_value_get_int (value);
      if (priv->src_height != src_height) {
        priv->src_height = src_height;
        priv->update_const_buf = TRUE;
      }
      break;
    }
    case PROP_FILL_BORDER:
    {
      auto fill_border = g_value_get_boolean (value);
      if (priv->fill_border != fill_border) {
        priv->update_const_buf = TRUE;
        priv->fill_border = fill_border;
        priv->const_buf->fill_border = fill_border;
      }
      break;
    }
    case PROP_VIDEO_DIRECTION:
    {
      auto video_direction =
          (GstVideoOrientationMethod) g_value_get_enum (value);
      if (priv->video_direction != video_direction) {
        priv->update_const_buf = TRUE;
        priv->video_direction = video_direction;
      }
      break;
    }
    case PROP_ALPHA:
    {
      auto alpha = g_value_get_double (value);
      if (priv->alpha != alpha) {
        priv->update_const_buf = TRUE;
        priv->const_buf->alpha = (float) alpha;
        priv->alpha = alpha;
      }
      break;
    }
    case PROP_BLEND:
    {
      auto blend = g_value_get_boolean (value);
      if (priv->blend != blend) {
        priv->update_const_buf = TRUE;
        priv->const_buf->do_blend = blend;
        priv->blend = blend;
      }
      break;
    }
    case PROP_SRC_ALPHA_MODE:
    {
      auto mode = (GstCudaConverterAlphaMode) g_value_get_enum (value);
      if (priv->src_alpha_mode != mode) {
        priv->update_const_buf = TRUE;
        priv->src_alpha_mode = mode;
        priv->const_buf->premultiplied_alpha =
            (mode == GST_CUDA_CONVERTER_ALPHA_MODE_PREMULTIPLIED) ? 1 : 0;
      }
      break;
    }
    case PROP_RESAMPLER_METHOD:
    {
      auto method = (GstVideoResamplerMethod) g_value_get_enum (value);
      if (method != GST_VIDEO_RESAMPLER_METHOD_NEAREST &&
          method != GST_VIDEO_RESAMPLER_METHOD_LINEAR &&
          method != GST_VIDEO_RESAMPLER_METHOD_LANCZOS) {
        GST_WARNING_OBJECT (self,
            "Unsupported resampler method %d, falling back to linear", method);
        method = GST_VIDEO_RESAMPLER_METHOD_LINEAR;
      }
      priv->resampler_method = method;
      priv->filter_mode = (method == GST_VIDEO_RESAMPLER_METHOD_NEAREST) ?
          CU_TR_FILTER_MODE_POINT : CU_TR_FILTER_MODE_LINEAR;
      break;
    }
    case PROP_CHROMA_RESAMPLER_METHOD:
    {
      auto method = (GstVideoResamplerMethod) g_value_get_enum (value);
      if (method != GST_VIDEO_RESAMPLER_METHOD_LINEAR &&
          method != GST_VIDEO_RESAMPLER_METHOD_LANCZOS) {
        GST_WARNING_OBJECT (self,
            "Unsupported chroma resampler method %d, falling back to linear",
            method);
        method = GST_VIDEO_RESAMPLER_METHOD_LINEAR;
      }
      priv->chroma_resampler_method = method;
      break;
    }
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
}

static void
gst_cuda_converter_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec)
{
  auto self = GST_CUDA_CONVERTER (object);
  auto priv = self->priv;

  std::lock_guard < std::mutex > lk (priv->lock);
  switch (prop_id) {
    case PROP_DEST_X:
      g_value_set_int (value, priv->dest_x);
      break;
    case PROP_DEST_Y:
      g_value_set_int (value, priv->dest_y);
      break;
    case PROP_DEST_WIDTH:
      g_value_set_int (value, priv->dest_width);
      break;
    case PROP_DEST_HEIGHT:
      g_value_set_int (value, priv->dest_height);
      break;
    case PROP_SRC_X:
      g_value_set_int (value, priv->src_x);
      break;
    case PROP_SRC_Y:
      g_value_set_int (value, priv->src_y);
      break;
    case PROP_SRC_WIDTH:
      g_value_set_int (value, priv->src_width);
      break;
    case PROP_SRC_HEIGHT:
      g_value_set_int (value, priv->src_height);
      break;
    case PROP_FILL_BORDER:
      g_value_set_boolean (value, priv->fill_border);
      break;
    case PROP_VIDEO_DIRECTION:
      g_value_set_enum (value, priv->video_direction);
      break;
    case PROP_ALPHA:
      g_value_set_double (value, priv->alpha);
      break;
    case PROP_BLEND:
      g_value_set_boolean (value, priv->blend);
      break;
    case PROP_SRC_ALPHA_MODE:
      g_value_set_enum (value, priv->src_alpha_mode);
      break;
    case PROP_RESAMPLER_METHOD:
      g_value_set_enum (value, priv->resampler_method);
      break;
    case PROP_CHROMA_RESAMPLER_METHOD:
      g_value_set_enum (value, priv->chroma_resampler_method);
      break;
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
}

static const gchar *
get_color_range_name (GstVideoColorRange range)
{
  switch (range) {
    case GST_VIDEO_COLOR_RANGE_0_255:
      return "FULL";
    case GST_VIDEO_COLOR_RANGE_16_235:
      return "STUDIO";
    default:
      break;
  }

  return "UNKNOWN";
}

static void
gst_cuda_converter_fill_transform (ConstBuffer * cb,
    GstVideoOrientationMethod direction, float sx, float sy, float ox, float oy)
{
  switch (direction) {
    case GST_VIDEO_ORIENTATION_90R:
      cb->transform_u[0] = 0;
      cb->transform_u[1] = -sy;
      cb->transform_v[0] = sx;
      cb->transform_v[1] = 0;
      cb->transform_offset[0] = ox;
      cb->transform_offset[1] = oy + sy;
      break;
    case GST_VIDEO_ORIENTATION_180:
      cb->transform_u[0] = -sx;
      cb->transform_u[1] = 0;
      cb->transform_v[0] = 0;
      cb->transform_v[1] = -sy;
      cb->transform_offset[0] = ox + sx;
      cb->transform_offset[1] = oy + sy;
      break;
    case GST_VIDEO_ORIENTATION_90L:
      cb->transform_u[0] = 0;
      cb->transform_u[1] = sy;
      cb->transform_v[0] = -sx;
      cb->transform_v[1] = 0;
      cb->transform_offset[0] = ox + sx;
      cb->transform_offset[1] = oy;
      break;
    case GST_VIDEO_ORIENTATION_HORIZ:
      cb->transform_u[0] = -sx;
      cb->transform_u[1] = 0;
      cb->transform_v[0] = 0;
      cb->transform_v[1] = sy;
      cb->transform_offset[0] = ox + sx;
      cb->transform_offset[1] = oy;
      break;
    case GST_VIDEO_ORIENTATION_VERT:
      cb->transform_u[0] = sx;
      cb->transform_u[1] = 0;
      cb->transform_v[0] = 0;
      cb->transform_v[1] = -sy;
      cb->transform_offset[0] = ox;
      cb->transform_offset[1] = oy + sy;
      break;
    case GST_VIDEO_ORIENTATION_UL_LR:
      cb->transform_u[0] = 0;
      cb->transform_u[1] = sy;
      cb->transform_v[0] = sx;
      cb->transform_v[1] = 0;
      cb->transform_offset[0] = ox;
      cb->transform_offset[1] = oy;
      break;
    case GST_VIDEO_ORIENTATION_UR_LL:
      cb->transform_u[0] = 0;
      cb->transform_u[1] = -sy;
      cb->transform_v[0] = -sx;
      cb->transform_v[1] = 0;
      cb->transform_offset[0] = ox + sx;
      cb->transform_offset[1] = oy + sy;
      break;
    case GST_VIDEO_ORIENTATION_IDENTITY:
    default:
      cb->transform_u[0] = sx;
      cb->transform_u[1] = 0;
      cb->transform_v[0] = 0;
      cb->transform_v[1] = sy;
      cb->transform_offset[0] = ox;
      cb->transform_offset[1] = oy;
      break;
  }
}

static void
gst_cuda_converter_update_transform (GstCudaConverter * self, float input_width,
    float input_height)
{
  auto priv = self->priv;

  float sx = (float) priv->src_width / input_width;
  float sy = (float) priv->src_height / input_height;

  float ox = (float) priv->src_x / input_width;
  float oy = (float) priv->src_y / input_height;

  gst_cuda_converter_fill_transform (priv->const_buf, priv->video_direction,
      sx, sy, ox, oy);

  GST_DEBUG_OBJECT (self, "transform, sx: %lf, sy: %lf, ox: %lf, oy %lf, "
      "matrix: {%lf, %lf, %lf, %lf}, offset: {%lf, %lf}",
      sx, sy, ox, oy, priv->const_buf->transform_u[0],
      priv->const_buf->transform_u[1],
      priv->const_buf->transform_v[0], priv->const_buf->transform_v[1],
      priv->const_buf->transform_offset[0],
      priv->const_buf->transform_offset[1]);
}

static gboolean
gst_cuda_converter_resolve_library_func (GstCudaConverter * self,
    GstCudaLibraryHandle lib, const char *func_name, CUfunction * out_func)
{
  GstCudaKernelHandle kernel = nullptr;
  CUresult ret = GstCuLibraryGetKernel (&kernel, lib, func_name);
  if (!gst_cuda_result (ret)) {
    GST_WARNING_OBJECT (self, "Could not get kernel %s from CUDA library",
        func_name);
    return FALSE;
  }

  /* Uses the currently pushed CUDA context. */
  ret = GstCuKernelGetFunction (out_func, kernel);
  if (!gst_cuda_result (ret)) {
    GST_WARNING_OBJECT (self, "Could not get function %s for current context",
        func_name);
    *out_func = nullptr;
    return FALSE;
  }

  return TRUE;
}

static gboolean
gst_cuda_converter_lookup_cached_library_func (GstCudaConverter * self,
    const std::string & cache_key, const char *func_name, CUfunction * out_func)
{
  GstCudaLibraryHandle lib = nullptr;
  {
    std::lock_guard < std::mutex > lk (g_kernel_table_lock);
    auto it = g_library_table.find (cache_key);
    if (it == g_library_table.end ())
      return FALSE;
    lib = it->second;
  }

  return gst_cuda_converter_resolve_library_func (self, lib, func_name,
      out_func);
}

static gboolean
gst_cuda_converter_load_library_func (GstCudaConverter * self,
    const std::string & cache_key, const char *program,
    const char *func_name, CUfunction * out_func)
{
  if (!program)
    return FALSE;

  GstCudaLibraryHandle loaded = nullptr;
  CUresult ret = GstCuLibraryLoadData (&loaded, program, nullptr, nullptr, 0,
      nullptr, nullptr, 0);
  if (ret != CUDA_SUCCESS) {
    GST_WARNING_OBJECT (self, "Could not load CUDA library for %s (err=%d)",
        cache_key.c_str (), (int) ret);
    return FALSE;
  }

  /* Validate kernel + function resolution before publishing into the cache so
   * a broken binary never poisons fallback to CUBIN/PTX. */
  if (!gst_cuda_converter_resolve_library_func (self, loaded, func_name,
          out_func)) {
    CUresult unload_ret = GstCuLibraryUnload (loaded);
    if (unload_ret != CUDA_SUCCESS) {
      GST_WARNING_OBJECT (self,
          "Failed to unload invalid CUDA library (err=%d)", (int) unload_ret);
    }
    return FALSE;
  }

  GstCudaLibraryHandle lib = nullptr;
  GstCudaLibraryHandle duplicate = nullptr;
  {
    std::lock_guard < std::mutex > lk (g_kernel_table_lock);
    auto res = g_library_table.emplace (cache_key, loaded);
    lib = res.first->second;
    if (!res.second)
      duplicate = loaded;
  }

  if (duplicate) {
    CUresult unload_ret = GstCuLibraryUnload (duplicate);
    if (unload_ret != CUDA_SUCCESS) {
      GST_WARNING_OBJECT (self,
          "Failed to unload duplicate CUDA library (err=%d)", (int) unload_ret);
    }
    if (!gst_cuda_converter_resolve_library_func (self, lib, func_name,
            out_func)) {
      return FALSE;
    }
  }

  return TRUE;
}

static gboolean
gst_cuda_converter_setup (GstCudaConverter * self)
{
  GstCudaConverterPrivate *priv = self->priv;
  const GstVideoInfo *in_info;
  const GstVideoInfo *out_info;
  const GstVideoInfo *texture_info;
  GstCudaColorMatrix convert_matrix;
  GstCudaColorMatrix border_color_matrix;
  gdouble border_color[4];
  guint i, j;
  const GstVideoColorimetry *in_color;
  const GstVideoColorimetry *out_color;
  gchar *str = nullptr;
  const gchar *program = nullptr;
  CUresult ret;
  std::string output_name;
  std::string unpack_name;

  in_info = &priv->in_info;
  out_info = &priv->out_info;
  texture_info = &priv->texture_info;
  in_color = &in_info->colorimetry;
  out_color = &out_info->colorimetry;

  memset (&convert_matrix, 0, sizeof (GstCudaColorMatrix));
  color_matrix_identity (&convert_matrix);

  switch (GST_VIDEO_INFO_FORMAT (out_info)) {
    case GST_VIDEO_FORMAT_I420:
      output_name = "I420";
      break;
    case GST_VIDEO_FORMAT_YV12:
      output_name = "YV12";
      break;
    case GST_VIDEO_FORMAT_NV12:
      output_name = "NV12";
      break;
    case GST_VIDEO_FORMAT_NV21:
      output_name = "NV21";
      break;
    case GST_VIDEO_FORMAT_P010_10LE:
    case GST_VIDEO_FORMAT_P012_LE:
    case GST_VIDEO_FORMAT_P016_LE:
      output_name = "P010";
      break;
    case GST_VIDEO_FORMAT_I420_10LE:
      output_name = "I420_10";
      break;
    case GST_VIDEO_FORMAT_I420_12LE:
      output_name = "I420_12";
      break;
    case GST_VIDEO_FORMAT_Y444:
      output_name = "Y444";
      break;
    case GST_VIDEO_FORMAT_Y444_10LE:
      output_name = "Y444_10";
      break;
    case GST_VIDEO_FORMAT_Y444_12LE:
      output_name = "Y444_12";
      break;
    case GST_VIDEO_FORMAT_Y444_16LE:
      output_name = "Y444_16";
      break;
    case GST_VIDEO_FORMAT_RGBA:
      output_name = "RGBA";
      break;
    case GST_VIDEO_FORMAT_RGBx:
      output_name = "RGBx";
      break;
    case GST_VIDEO_FORMAT_BGRA:
      output_name = "BGRA";
      break;
    case GST_VIDEO_FORMAT_BGRx:
      output_name = "BGRx";
      break;
    case GST_VIDEO_FORMAT_ARGB:
      output_name = "ARGB";
      break;
    case GST_VIDEO_FORMAT_ABGR:
      output_name = "ABGR";
      break;
    case GST_VIDEO_FORMAT_RGB:
      output_name = "RGB";
      break;
    case GST_VIDEO_FORMAT_BGR:
      output_name = "BGR";
      break;
    case GST_VIDEO_FORMAT_RGB10A2_LE:
      output_name = "RGB10A2";
      break;
    case GST_VIDEO_FORMAT_BGR10A2_LE:
      output_name = "BGR10A2";
      break;
    case GST_VIDEO_FORMAT_Y42B:
      output_name = "Y42B";
      break;
    case GST_VIDEO_FORMAT_I422_10LE:
      output_name = "I422_10";
      break;
    case GST_VIDEO_FORMAT_I422_12LE:
      output_name = "I422_12";
      break;
    case GST_VIDEO_FORMAT_RGBP:
      output_name = "RGBP";
      break;
    case GST_VIDEO_FORMAT_BGRP:
      output_name = "BGRP";
      break;
    case GST_VIDEO_FORMAT_GBR:
      output_name = "GBR";
      break;
    case GST_VIDEO_FORMAT_GBR_10LE:
      output_name = "GBR_10";
      break;
    case GST_VIDEO_FORMAT_GBR_12LE:
      output_name = "GBR_12";
      break;
    case GST_VIDEO_FORMAT_GBR_16LE:
      output_name = "GBR_16";
      break;
    case GST_VIDEO_FORMAT_GBRA:
      output_name = "GBRA";
      break;
    case GST_VIDEO_FORMAT_VUYA:
      output_name = "VUYA";
      break;
    default:
      break;
  }

  if (output_name.empty ()) {
    GST_ERROR_OBJECT (self, "Unknown write function for format %s",
        gst_video_format_to_string (GST_VIDEO_INFO_FORMAT (out_info)));
    return FALSE;
  }

  /* Decide texture info to use, 3 channel RGB or 10bits packed RGB
   * need be converted to other format */
  priv->texture_info = priv->in_info;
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

  for (i = 0; i < G_N_ELEMENTS (format_map); i++) {
    if (format_map[i].format == GST_VIDEO_INFO_FORMAT (texture_info)) {
      priv->texture_fmt = &format_map[i];
      break;
    }
  }

  if (!priv->texture_fmt) {
    GST_ERROR_OBJECT (self, "Couldn't find texture format for %s (%s)",
        gst_video_format_to_string (GST_VIDEO_INFO_FORMAT (in_info)),
        gst_video_format_to_string (GST_VIDEO_INFO_FORMAT (texture_info)));
    return FALSE;
  }

  /* calculate black color
   * TODO: add support border color */
  if (GST_VIDEO_INFO_IS_RGB (out_info)) {
    GstVideoInfo rgb_info = *out_info;
    rgb_info.colorimetry.range = GST_VIDEO_COLOR_RANGE_0_255;
    gst_cuda_color_range_adjust_matrix_unorm (&rgb_info, out_info,
        &border_color_matrix);
  } else {
    GstVideoInfo rgb_info;

    gst_video_info_set_format (&rgb_info, GST_VIDEO_FORMAT_RGBA64_LE,
        out_info->width, out_info->height);

    gst_cuda_rgb_to_yuv_matrix_unorm (&rgb_info,
        out_info, &border_color_matrix);
  }

  for (i = 0; i < 3; i++) {
    /* TODO: property */
    gdouble border_rgba[4] = { 0, 0, 0 };
    border_color[i] = 0;
    for (j = 0; j < 3; j++)
      border_color[i] += border_color_matrix.matrix[i][j] * border_rgba[i];
    border_color[i] = border_color_matrix.offset[i];
    border_color[i] = CLAMP (border_color[i],
        border_color_matrix.min[i], border_color_matrix.max[i]);
  }
  border_color[3] = 1.0;

  /* FIXME: handle primaries and transfer functions */
  priv->const_buf->do_convert = 0;
  if (GST_VIDEO_INFO_IS_RGB (texture_info)) {
    if (GST_VIDEO_INFO_IS_RGB (out_info)) {
      /* RGB -> RGB */
      if (in_color->range == out_color->range) {
        GST_DEBUG_OBJECT (self, "RGB -> RGB conversion without matrix");
      } else {
        if (!gst_cuda_color_range_adjust_matrix_unorm (in_info, out_info,
                &convert_matrix)) {
          GST_ERROR_OBJECT (self, "Failed to get RGB range adjust matrix");
          return FALSE;
        }

        str = gst_cuda_dump_color_matrix (&convert_matrix);
        GST_DEBUG_OBJECT (self, "RGB range adjust %s -> %s\n%s",
            get_color_range_name (in_color->range),
            get_color_range_name (out_color->range), str);
        g_free (str);

        priv->const_buf->do_convert = 1;
      }
    } else {
      /* RGB -> YUV */
      if (!gst_cuda_rgb_to_yuv_matrix_unorm (in_info,
              out_info, &convert_matrix)) {
        GST_ERROR_OBJECT (self, "Failed to get RGB -> YUV transform matrix");
        return FALSE;
      }

      str = gst_cuda_dump_color_matrix (&convert_matrix);
      GST_DEBUG_OBJECT (self, "RGB -> YUV matrix:\n%s", str);
      g_free (str);

      priv->const_buf->do_convert = 1;
    }
  } else {
    if (GST_VIDEO_INFO_IS_RGB (out_info)) {
      /* YUV -> RGB */
      if (!gst_cuda_yuv_to_rgb_matrix_unorm (in_info, out_info,
              &convert_matrix)) {
        GST_ERROR_OBJECT (self, "Failed to get YUV -> RGB transform matrix");
        return FALSE;
      }

      str = gst_cuda_dump_color_matrix (&convert_matrix);
      GST_DEBUG_OBJECT (self, "YUV -> RGB matrix:\n%s", str);
      g_free (str);

      priv->const_buf->do_convert = 1;
    } else {
      /* YUV -> YUV */
      if (in_color->range == out_color->range) {
        GST_DEBUG_OBJECT (self, "YUV -> YU conversion without matrix");
      } else {
        if (!gst_cuda_color_range_adjust_matrix_unorm (in_info, out_info,
                &convert_matrix)) {
          GST_ERROR_OBJECT (self, "Failed to get GRAY range adjust matrix");
          return FALSE;
        }

        str = gst_cuda_dump_color_matrix (&convert_matrix);
        GST_DEBUG_OBJECT (self, "YUV range adjust matrix:\n%s", str);
        g_free (str);

        priv->const_buf->do_convert = 1;
      }
    }
  }

  for (i = 0; i < 3; i++) {
    priv->const_buf->convert_matrix.coeffX[i] = convert_matrix.matrix[0][i];
    priv->const_buf->convert_matrix.coeffY[i] = convert_matrix.matrix[1][i];
    priv->const_buf->convert_matrix.coeffZ[i] = convert_matrix.matrix[2][i];
    priv->const_buf->convert_matrix.offset[i] = convert_matrix.offset[i];
    priv->const_buf->convert_matrix.min[i] = convert_matrix.min[i];
    priv->const_buf->convert_matrix.max[i] = convert_matrix.max[i];
  }

  priv->const_buf->out_width = out_info->width;
  priv->const_buf->out_height = out_info->height;
  priv->const_buf->left = 0;
  priv->const_buf->top = 0;
  priv->const_buf->right = out_info->width;
  priv->const_buf->bottom = out_info->height;
  priv->const_buf->view_width = out_info->width;
  priv->const_buf->view_height = out_info->height;
  priv->const_buf->border_x = border_color[0];
  priv->const_buf->border_y = border_color[1];
  priv->const_buf->border_z = border_color[2];
  priv->const_buf->border_w = border_color[3];
  priv->const_buf->fill_border = 0;
  priv->const_buf->alpha = 1;
  priv->const_buf->do_blend = 0;
  priv->const_buf->premultiplied_alpha = 0;

  gst_cuda_converter_update_transform (self, (float) priv->src_width,
      (float) priv->src_height);

  guint cuda_device;
  g_object_get (self->context, "cuda-device-id", &cuda_device, nullptr);

  const gboolean use_library = gst_cuda_library_symbol_loaded ();
  std::string kernel_name = "GstCudaConverterMain_" +
      std::string (priv->texture_fmt->sample_func) + "_" + output_name;
  std::string main_lib_key =
      kernel_name + "_device_" + std::to_string (cuda_device);

  if (!gst_cuda_context_push (self->context)) {
    GST_ERROR_OBJECT (self, "Couldn't push context");
    return FALSE;
  }

  if (!use_library ||
      !gst_cuda_converter_lookup_cached_library_func (self, main_lib_key,
          "GstCudaConverterMain", &priv->main_func)) {
    auto precompiled = g_precompiled_ptx_table.find (kernel_name);
    if (precompiled != g_precompiled_ptx_table.end ())
      program = precompiled->second;

    if (program) {
      GST_DEBUG_OBJECT (self, "Precompiled PTX available");
      if (use_library) {
        if (!gst_cuda_converter_load_library_func (self, main_lib_key, program,
                "GstCudaConverterMain", &priv->main_func)) {
          GST_WARNING_OBJECT (self,
              "Could not load library from precompiled PTX");
          priv->main_func = nullptr;
          program = nullptr;
        }
      } else {
        ret = CuModuleLoadData (&priv->main_module, program);
        if (ret != CUDA_SUCCESS) {
          GST_WARNING_OBJECT (self,
              "Could not load module from precompiled PTX");
          priv->main_module = nullptr;
          program = nullptr;
        }
      }
    }

    if (!program) {
      std::string sampler_define = std::string ("-DSAMPLER=Sample") +
          std::string (priv->texture_fmt->sample_func);
      std::string output_define = std::string ("-DOUTPUT=Output") + output_name;
      const gchar *opts[2] =
          { sampler_define.c_str (), output_define.c_str () };
      std::string cubin_kernel_name =
          kernel_name + "_device_" + std::to_string (cuda_device);

      {
        std::lock_guard < std::mutex > lk (g_kernel_table_lock);
        auto cubin = g_cubin_table.find (cubin_kernel_name);
        if (cubin == g_cubin_table.end ()) {
          GST_DEBUG_OBJECT (self, "Building CUBIN");
          program =
              gst_cuda_nvrtc_compile_cubin_with_option
              (GstCudaConverterMain_str, cuda_device, opts, 2);
          if (program)
            g_cubin_table[cubin_kernel_name] = program;
        } else {
          GST_DEBUG_OBJECT (self, "Found cached CUBIN");
          program = cubin->second;
        }
      }

      if (program) {
        GST_DEBUG_OBJECT (self, "Loading CUBIN module");
        if (use_library) {
          if (!gst_cuda_converter_load_library_func (self, main_lib_key,
                  program, "GstCudaConverterMain", &priv->main_func)) {
            GST_WARNING_OBJECT (self,
                "Could not load library from cached CUBIN");
            program = nullptr;
            priv->main_func = nullptr;
          }
        } else {
          ret = CuModuleLoadData (&priv->main_module, program);
          if (ret != CUDA_SUCCESS) {
            GST_WARNING_OBJECT (self,
                "Could not load module from cached CUBIN");
            program = nullptr;
            priv->main_module = nullptr;
          }
        }
      }

      if (!program) {
        std::lock_guard < std::mutex > lk (g_kernel_table_lock);
        auto ptx = g_ptx_table.find (kernel_name);
        if (ptx == g_ptx_table.end ()) {
          GST_DEBUG_OBJECT (self, "Building PTX");
          program =
              gst_cuda_nvrtc_compile_with_option (GstCudaConverterMain_str,
              opts, 2);
          if (program)
            g_ptx_table[kernel_name] = program;
        } else {
          GST_DEBUG_OBJECT (self, "Found cached PTX");
          program = ptx->second;
        }
      }

      if (program && !priv->main_module && !priv->main_func) {
        GST_DEBUG_OBJECT (self, "Loading PTX module");
        if (use_library) {
          if (!gst_cuda_converter_load_library_func (self, main_lib_key,
                  program, "GstCudaConverterMain", &priv->main_func)) {
            GST_ERROR_OBJECT (self, "Could not load library from PTX");
            program = nullptr;
            priv->main_func = nullptr;
          }
        } else {
          ret = CuModuleLoadData (&priv->main_module, program);
          if (ret != CUDA_SUCCESS) {
            GST_ERROR_OBJECT (self, "Could not load module from PTX");
            program = nullptr;
            priv->main_module = nullptr;
          }
        }
      }
    }

    if (!priv->main_func) {
      if (!priv->main_module) {
        GST_ERROR_OBJECT (self, "Couldn't load module");
        gst_cuda_context_pop (nullptr);
        return FALSE;
      }

      ret = CuModuleGetFunction (&priv->main_func,
          priv->main_module, "GstCudaConverterMain");
      if (!gst_cuda_result (ret)) {
        GST_ERROR_OBJECT (self, "Could not get main function");
        gst_cuda_context_pop (nullptr);
        return FALSE;
      }
    }
  }

  /* Allocates intermediate memory for texture */
  if (!unpack_name.empty ()) {
    program = nullptr;
    const std::string unpack_module_name = "GstCudaConverterUnpack";
    const std::string unpack_lib_key =
        unpack_module_name + "_device_" + std::to_string (cuda_device);
    if (!use_library ||
        !gst_cuda_converter_lookup_cached_library_func (self, unpack_lib_key,
            unpack_name.c_str (), &priv->unpack_func)) {
      auto precompiled = g_precompiled_ptx_table.find (unpack_module_name);
      if (precompiled != g_precompiled_ptx_table.end ()) {
        program = precompiled->second;

        GST_DEBUG_OBJECT (self, "Precompiled PTX available");
        if (use_library) {
          if (!gst_cuda_converter_load_library_func (self, unpack_lib_key,
                  program, unpack_name.c_str (), &priv->unpack_func)) {
            GST_WARNING_OBJECT (self,
                "Could not load library from precompiled PTX");
            priv->unpack_func = nullptr;
            program = nullptr;
          }
        } else {
          ret = CuModuleLoadData (&priv->unpack_module, program);
          if (ret != CUDA_SUCCESS) {
            GST_WARNING_OBJECT (self,
                "Could not load module from precompiled PTX");
            priv->unpack_module = nullptr;
            program = nullptr;
          }
        }
      }

      if (!program) {
        std::string cubin_kernel_name =
            unpack_module_name + "_device_" + std::to_string (cuda_device);

        {
          std::lock_guard < std::mutex > lk (g_kernel_table_lock);
          auto cubin = g_cubin_table.find (cubin_kernel_name);
          if (cubin == g_cubin_table.end ()) {
            GST_DEBUG_OBJECT (self, "Building CUBIN");
            program = gst_cuda_nvrtc_compile_cubin (GstCudaConverterUnpack_str,
                cuda_device);
            if (program)
              g_cubin_table[cubin_kernel_name] = program;
          } else {
            GST_DEBUG_OBJECT (self, "Found cached CUBIN");
            program = cubin->second;
          }
        }

        if (program) {
          GST_DEBUG_OBJECT (self, "Loading CUBIN module");
          if (use_library) {
            if (!gst_cuda_converter_load_library_func (self, unpack_lib_key,
                    program, unpack_name.c_str (), &priv->unpack_func)) {
              GST_WARNING_OBJECT (self, "Could not load library from CUBIN");
              program = nullptr;
              priv->unpack_func = nullptr;
            }
          } else {
            ret = CuModuleLoadData (&priv->unpack_module, program);
            if (ret != CUDA_SUCCESS) {
              GST_WARNING_OBJECT (self, "Could not load module from CUBIN");
              program = nullptr;
              priv->unpack_module = nullptr;
            }
          }
        }

        if (!program) {
          std::lock_guard < std::mutex > lk (g_kernel_table_lock);
          auto ptx = g_ptx_table.find (unpack_module_name);
          if (ptx == g_ptx_table.end ()) {
            GST_DEBUG_OBJECT (self, "Building PTX");
            program = gst_cuda_nvrtc_compile (GstCudaConverterUnpack_str);
            if (program)
              g_ptx_table[unpack_module_name] = program;
          } else {
            GST_DEBUG_OBJECT (self, "Found cached PTX");
            program = ptx->second;
          }
        }

        if (program && !priv->unpack_module && !priv->unpack_func) {
          GST_DEBUG_OBJECT (self, "PTX CUBIN module");
          if (use_library) {
            if (!gst_cuda_converter_load_library_func (self, unpack_lib_key,
                    program, unpack_name.c_str (), &priv->unpack_func)) {
              GST_ERROR_OBJECT (self, "Could not load library from PTX");
              program = nullptr;
              priv->unpack_func = nullptr;
            }
          } else {
            ret = CuModuleLoadData (&priv->unpack_module, program);
            if (ret != CUDA_SUCCESS) {
              GST_ERROR_OBJECT (self, "Could not load module from PTX");
              program = nullptr;
              priv->unpack_module = nullptr;
            }
          }
        }
      }

      if (!priv->unpack_func) {
        if (!priv->unpack_module) {
          GST_ERROR_OBJECT (self, "Couldn't load unpack module");
          gst_cuda_context_pop (nullptr);
          return FALSE;
        }

        ret = CuModuleGetFunction (&priv->unpack_func,
            priv->unpack_module, unpack_name.c_str ());
        if (!gst_cuda_result (ret)) {
          GST_ERROR_OBJECT (self, "Could not get unpack function");
          gst_cuda_context_pop (nullptr);
          return FALSE;
        }
      }
    }
  }

  gst_cuda_context_pop (nullptr);

  return TRUE;
}

static gboolean
copy_config (const GstIdStr * fieldname, const GValue * value,
    gpointer user_data)
{
  GstCudaConverter *self = (GstCudaConverter *) user_data;

  gst_structure_id_str_set_value (self->priv->config, fieldname, value);

  return TRUE;
}

static void
gst_cuda_converter_set_config (GstCudaConverter * self, GstStructure * config)
{
  auto priv = self->priv;
  gint val;

  gst_structure_foreach_id_str (config, copy_config, self);
  gst_structure_free (config);

  if (gst_structure_get_enum (priv->config,
          GST_VIDEO_CONVERTER_OPT_RESAMPLER_METHOD,
          GST_TYPE_VIDEO_RESAMPLER_METHOD, &val)) {
    auto method = (GstVideoResamplerMethod) val;
    if (method != GST_VIDEO_RESAMPLER_METHOD_NEAREST &&
        method != GST_VIDEO_RESAMPLER_METHOD_LINEAR &&
        method != GST_VIDEO_RESAMPLER_METHOD_LANCZOS) {
      GST_WARNING_OBJECT (self,
          "Unsupported resampler method %d, falling back to linear", method);
      method = GST_VIDEO_RESAMPLER_METHOD_LINEAR;
    }
    priv->resampler_method = method;
    priv->filter_mode = (method == GST_VIDEO_RESAMPLER_METHOD_NEAREST) ?
        CU_TR_FILTER_MODE_POINT : CU_TR_FILTER_MODE_LINEAR;
  }

  if (gst_structure_get_enum (priv->config,
          GST_VIDEO_CONVERTER_OPT_CHROMA_RESAMPLER_METHOD,
          GST_TYPE_VIDEO_RESAMPLER_METHOD, &val)) {
    auto method = (GstVideoResamplerMethod) val;
    if (method != GST_VIDEO_RESAMPLER_METHOD_LINEAR &&
        method != GST_VIDEO_RESAMPLER_METHOD_LANCZOS) {
      GST_WARNING_OBJECT (self,
          "Unsupported chroma resampler method %d, falling back to linear",
          method);
      method = GST_VIDEO_RESAMPLER_METHOD_LINEAR;
    }
    priv->chroma_resampler_method = method;
  }
}

static gboolean
default_stream_ordered_alloc_enabled (void)
{
  static gboolean enabled = FALSE;
  GST_CUDA_CALL_ONCE_BEGIN {
    if (g_getenv ("GST_CUDA_ENABLE_STREAM_ORDERED_ALLOC"))
      enabled = TRUE;
  }
  GST_CUDA_CALL_ONCE_END;

  return enabled;
}

/**
 * gst_cuda_converter_new:
 * @context: a #GstCudaContext
 * @in_info: a #GstVideoInfo
 * @out_info: a #GstVideoInfo
 * @config: (transfer full) (nullable): a #GstStructure with configuration options
 *
 * Creates a new converter instance.
 *
 * Supported @config options include %GST_VIDEO_CONVERTER_OPT_RESAMPLER_METHOD
 * and %GST_VIDEO_CONVERTER_OPT_CHROMA_RESAMPLER_METHOD.
 *
 * Returns: (transfer full) (nullable): a new #GstCudaConverter instance
 * or %NULL if conversion is not supported
 *
 * Since: 1.30
 */
GstCudaConverter *
gst_cuda_converter_new (GstCudaContext * context, const GstVideoInfo * in_info,
    const GstVideoInfo * out_info, GstStructure * config)
{
  GstCudaConverter *self;
  GstCudaConverterPrivate *priv;
  gboolean use_stream_ordered = FALSE;

  g_return_val_if_fail (GST_IS_CUDA_CONTEXT (context), nullptr);
  g_return_val_if_fail (in_info != nullptr, nullptr);
  g_return_val_if_fail (out_info != nullptr, nullptr);

  self = (GstCudaConverter *) g_object_new (GST_TYPE_CUDA_CONVERTER, nullptr);

  if (!GST_IS_CUDA_CONTEXT (context)) {
    GST_WARNING_OBJECT (self, "Not a valid cuda context object");
    goto error;
  }

  self->context = (GstCudaContext *) gst_object_ref (context);
  priv = self->priv;
  priv->in_info = *in_info;
  priv->out_info = *out_info;
  priv->dest_width = out_info->width;
  priv->dest_height = out_info->height;
  priv->src_x = 0;
  priv->src_y = 0;
  priv->src_width = in_info->width;
  priv->src_height = in_info->height;
  priv->prev_src_width = in_info->width;
  priv->prev_src_height = in_info->height;

  g_object_get (context, "prefer-stream-ordered-alloc",
      &use_stream_ordered, nullptr);
  if (!use_stream_ordered)
    use_stream_ordered = default_stream_ordered_alloc_enabled ();

  if (use_stream_ordered)
    priv->stream = gst_cuda_stream_new (context);

  if (config)
    gst_cuda_converter_set_config (self, config);

  if (!gst_cuda_converter_setup (self))
    goto error;

  priv->texture_align = gst_cuda_context_get_texture_alignment (context);

  gst_object_ref_sink (self);
  return self;

error:
  gst_object_unref (self);
  return nullptr;
}

static gboolean
gst_cuda_converter_unpack_rgb (GstCudaConverter * self,
    GstVideoFrame * src_frame, CUstream stream)
{
  GstCudaConverterPrivate *priv = self->priv;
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
gst_cuda_converter_copy_to_fallback (GstCudaConverter * self,
    GstVideoFrame * in_frame, CUstream stream, CUtexObject * texture)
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
        * GST_VIDEO_FRAME_COMP_PSTRIDE (in_frame, i),
        params.Height = GST_VIDEO_FRAME_COMP_HEIGHT (in_frame, i);

    auto cuda_ret = CuMemcpy2DAsync (&params, stream);
    if (!gst_cuda_result (cuda_ret)) {
      GST_ERROR_OBJECT (self, "Couldn't copy to fallback buffer");
      goto out;
    }

    if (!gst_cuda_memory_get_texture (priv->fallback_mem, 0, priv->filter_mode,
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
    const ConstBuffer * cb, guint out[4])
{
  guint c0 = (guint) CLAMP ((gint) lrint ((double) cb->border_x * 255.0), 0, 255);
  guint c1 = (guint) CLAMP ((gint) lrint ((double) cb->border_y * 255.0), 0, 255);
  guint c2 = (guint) CLAMP ((gint) lrint ((double) cb->border_z * 255.0), 0, 255);
  guint c3 = (guint) CLAMP ((gint) lrint ((double) cb->border_w * 255.0), 0, 255);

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
    GByteArray * bytes, GstCudaLanczosAxis * axis)
{
  if (in == 0 || out == 0)
    return FALSE;

  if (in == 1) {
    gsize offset_size = static_cast < gsize > (out) * sizeof (guint32);
    gsize end =
        bytes->len + offset_size + static_cast < gsize > (out) * sizeof (gfloat);
    if (end > G_MAXUINT32)
      return FALSE;
    axis->offsets = bytes->len;
    axis->weights = bytes->len + offset_size;
    axis->taps = 1;
    g_byte_array_set_size (bytes, end);
    guint32 *offsets =
        reinterpret_cast < guint32 * >(bytes->data + axis->offsets);
    gfloat *weights =
        reinterpret_cast < gfloat * >(bytes->data + axis->weights);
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
  gsize end = bytes->len + offset_size + tap_count * sizeof (gfloat);
  if (end > G_MAXUINT32)
    return FALSE;

  axis->offsets = bytes->len;
  axis->weights = bytes->len + offset_size;
  axis->taps = taps;
  g_byte_array_set_size (bytes, end);
  guint32 *offsets =
      reinterpret_cast < guint32 * >(bytes->data + axis->offsets);
  gfloat *weights =
      reinterpret_cast < gfloat * >(bytes->data + axis->weights);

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
gst_cuda_converter_ensure_lanczos_kernels (GstCudaConverter * self)
{
  auto priv = self->priv;

  if (priv->lanczos_func && priv->fill_border_func)
    return TRUE;

  guint cuda_device;
  g_object_get (self->context, "cuda-device-id", &cuda_device, nullptr);

  const gboolean use_library = gst_cuda_library_symbol_loaded ();
  const std::string module_name = "GstCudaConverterLanczos";
  const std::string lib_key =
      module_name + "_device_" + std::to_string (cuda_device);
  const gchar *program = nullptr;
  CUresult ret;

  if (use_library &&
      gst_cuda_converter_lookup_cached_library_func (self, lib_key,
          "GstCudaConverterLanczos_u8", &priv->lanczos_func) &&
      gst_cuda_converter_lookup_cached_library_func (self, lib_key,
          "GstCudaConverterFillBorder_u8", &priv->fill_border_func)) {
    return TRUE;
  }

  priv->lanczos_func = nullptr;
  priv->fill_border_func = nullptr;

  auto precompiled = g_precompiled_ptx_table.find (module_name);
  if (precompiled != g_precompiled_ptx_table.end ()) {
    program = precompiled->second;
    GST_DEBUG_OBJECT (self, "Precompiled Lanczos PTX available");
    if (use_library) {
      if (!gst_cuda_converter_load_library_func (self, lib_key, program,
              "GstCudaConverterLanczos_u8", &priv->lanczos_func) ||
          !gst_cuda_converter_lookup_cached_library_func (self, lib_key,
              "GstCudaConverterFillBorder_u8", &priv->fill_border_func)) {
        GST_WARNING_OBJECT (self,
            "Could not load Lanczos library from precompiled PTX");
        priv->lanczos_func = nullptr;
        priv->fill_border_func = nullptr;
        program = nullptr;
      }
    } else {
      ret = CuModuleLoadData (&priv->lanczos_module, program);
      if (ret != CUDA_SUCCESS) {
        GST_WARNING_OBJECT (self,
            "Could not load Lanczos module from precompiled PTX");
        priv->lanczos_module = nullptr;
        program = nullptr;
      }
    }
  }

  if (!program) {
    std::string cubin_name = lib_key;
    {
      std::lock_guard < std::mutex > lk (g_kernel_table_lock);
      auto cubin = g_cubin_table.find (cubin_name);
      if (cubin == g_cubin_table.end ()) {
        GST_DEBUG_OBJECT (self, "Building Lanczos CUBIN");
        program =
            gst_cuda_nvrtc_compile_cubin (GstCudaConverterLanczos_str,
            cuda_device);
        if (program)
          g_cubin_table[cubin_name] = program;
      } else {
        GST_DEBUG_OBJECT (self, "Found cached Lanczos CUBIN");
        program = cubin->second;
      }
    }

    if (program) {
      if (use_library) {
        if (!gst_cuda_converter_load_library_func (self, lib_key, program,
                "GstCudaConverterLanczos_u8", &priv->lanczos_func) ||
            !gst_cuda_converter_lookup_cached_library_func (self, lib_key,
                "GstCudaConverterFillBorder_u8", &priv->fill_border_func)) {
          GST_WARNING_OBJECT (self,
              "Could not load Lanczos library from CUBIN");
          priv->lanczos_func = nullptr;
          priv->fill_border_func = nullptr;
          program = nullptr;
        }
      } else {
        ret = CuModuleLoadData (&priv->lanczos_module, program);
        if (ret != CUDA_SUCCESS) {
          GST_WARNING_OBJECT (self,
              "Could not load Lanczos module from CUBIN");
          priv->lanczos_module = nullptr;
          program = nullptr;
        }
      }
    }

    if (!program) {
      std::lock_guard < std::mutex > lk (g_kernel_table_lock);
      auto ptx = g_ptx_table.find (module_name);
      if (ptx == g_ptx_table.end ()) {
        GST_DEBUG_OBJECT (self, "Building Lanczos PTX");
        program = gst_cuda_nvrtc_compile (GstCudaConverterLanczos_str);
        if (program)
          g_ptx_table[module_name] = program;
      } else {
        GST_DEBUG_OBJECT (self, "Found cached Lanczos PTX");
        program = ptx->second;
      }
    }

    if (program && !priv->lanczos_func && !priv->lanczos_module) {
      if (use_library) {
        if (!gst_cuda_converter_load_library_func (self, lib_key, program,
                "GstCudaConverterLanczos_u8", &priv->lanczos_func) ||
            !gst_cuda_converter_lookup_cached_library_func (self, lib_key,
                "GstCudaConverterFillBorder_u8", &priv->fill_border_func)) {
          GST_ERROR_OBJECT (self, "Could not load Lanczos library from PTX");
          priv->lanczos_func = nullptr;
          priv->fill_border_func = nullptr;
          return FALSE;
        }
      } else {
        ret = CuModuleLoadData (&priv->lanczos_module, program);
        if (ret != CUDA_SUCCESS) {
          GST_ERROR_OBJECT (self, "Could not load Lanczos module from PTX");
          priv->lanczos_module = nullptr;
          return FALSE;
        }
      }
    }
  }

  if (!use_library) {
    if (!priv->lanczos_module) {
      GST_ERROR_OBJECT (self, "Couldn't load Lanczos module");
      return FALSE;
    }

    ret = CuModuleGetFunction (&priv->lanczos_func, priv->lanczos_module,
        "GstCudaConverterLanczos_u8");
    if (!gst_cuda_result (ret)) {
      GST_ERROR_OBJECT (self, "Could not get Lanczos kernel function");
      return FALSE;
    }

    ret = CuModuleGetFunction (&priv->fill_border_func, priv->lanczos_module,
        "GstCudaConverterFillBorder_u8");
    if (!gst_cuda_result (ret)) {
      GST_ERROR_OBJECT (self, "Could not get fill border kernel function");
      return FALSE;
    }
  }

  return priv->lanczos_func != nullptr && priv->fill_border_func != nullptr;
}

static gboolean
gst_cuda_converter_lanczos_stream_changed (GstCudaConverter * self,
    GstCudaStream * stream)
{
  auto priv = self->priv;

  if (!priv->last_lanczos_stream && !priv->last_lanczos_used_default_stream)
    return FALSE;

  if (stream == nullptr)
    return !priv->last_lanczos_used_default_stream;

  return priv->last_lanczos_used_default_stream ||
      priv->last_lanczos_stream != stream;
}

static void
gst_cuda_converter_sync_lanczos_streams (GstCudaConverter * self,
    GstCudaStream * stream)
{
  auto priv = self->priv;
  auto cur = gst_cuda_stream_get_handle (stream);
  CUstream prev = nullptr;

  if (priv->last_lanczos_stream) {
    prev = gst_cuda_stream_get_handle (priv->last_lanczos_stream);
    if (prev)
      CuStreamSynchronize (prev);
  } else if (priv->last_lanczos_used_default_stream) {
    CuStreamSynchronize (nullptr);
  }

  if (cur && cur != prev)
    CuStreamSynchronize (cur);
}

static void
gst_cuda_converter_record_lanczos_stream (GstCudaConverter * self,
    GstCudaStream * stream)
{
  auto priv = self->priv;

  if (priv->last_lanczos_stream != stream) {
    gst_clear_cuda_stream (&priv->last_lanczos_stream);
    if (stream)
      priv->last_lanczos_stream = gst_cuda_stream_ref (stream);
  }
  priv->last_lanczos_used_default_stream = (stream == nullptr);
}

static gboolean
gst_cuda_converter_update_lanczos_params (GstCudaConverter * self,
    const GstCudaLanczosParamKey & key, const gboolean is_chroma[4],
    GstCudaStream * stream)
{
  auto priv = self->priv;

  if (priv->lanczos_key_valid && priv->lanczos_params_dev &&
      priv->lanczos_key == key) {
    return TRUE;
  }

  GstCudaLanczosParameters geometry = {};
  geometry.direction = (guint32) key.direction;

  g_autoptr (GByteArray) bytes = g_byte_array_new ();
  g_byte_array_set_size (bytes, sizeof (geometry));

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

  memcpy (bytes->data, &geometry, sizeof (geometry));

  /* Sync any prior stream reading lanczos_params_dev before overwriting or
   * reallocating, then upload synchronously so bytes->data is consumed before
   * being freed. Parameter rebuilds only occur on geometry/direction change. */
  if (priv->lanczos_params_dev)
    gst_cuda_converter_sync_lanczos_streams (self, stream);

  priv->lanczos_key_valid = FALSE;

  if (bytes->len > priv->lanczos_params_cap) {
    if (priv->lanczos_params_dev) {
      CuMemFree (priv->lanczos_params_dev);
      priv->lanczos_params_dev = 0;
      priv->lanczos_params_cap = 0;
    }
    if (!gst_cuda_result (CuMemAlloc (&priv->lanczos_params_dev, bytes->len))) {
      GST_ERROR_OBJECT (self, "Failed to allocate Lanczos parameter buffer");
      return FALSE;
    }
    priv->lanczos_params_cap = bytes->len;
  }

  if (!gst_cuda_result (CuMemcpyHtoD (priv->lanczos_params_dev,
              bytes->data, bytes->len))) {
    GST_ERROR_OBJECT (self, "Failed to upload Lanczos parameter buffer");
    return FALSE;
  }

  priv->lanczos_params_size = bytes->len;
  priv->lanczos_key = key;
  priv->lanczos_key_valid = TRUE;
  gst_cuda_converter_record_lanczos_stream (self, stream);
  return TRUE;
}

static gboolean
gst_cuda_converter_launch_lanczos_planes (GstCudaConverter * self,
    guint n_planes, const guint channels[4],
    const guint8 * src_ptrs[4], const guint64 src_pitches[4],
    const guint src_w[4], const guint src_h[4],
    guint8 * dst_ptrs[4], const guint64 dst_pitches[4],
    const guint dst_w[4], const guint dst_h[4],
    const guint dst_off_x[4], const guint dst_off_y[4],
    GstCudaStream * stream)
{
  auto priv = self->priv;
  auto stream_handle = gst_cuda_stream_get_handle (stream);
  const guint block_x = 32;

  if (gst_cuda_converter_lanczos_stream_changed (self, stream))
    gst_cuda_converter_sync_lanczos_streams (self, stream);
  const guint block_y = 8;
  const guint rows_per_block = 32;

  for (guint p = 0; p < n_planes; p++) {
    CUdeviceptr src_dev = (CUdeviceptr) src_ptrs[p];
    CUdeviceptr dst_dev = (CUdeviceptr) dst_ptrs[p];
    unsigned long long sp = (unsigned long long) src_pitches[p];
    unsigned long long dp = (unsigned long long) dst_pitches[p];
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
    if (p == 0)
      gst_cuda_converter_record_lanczos_stream (self, stream);
  }

  return TRUE;
}

static gboolean
gst_cuda_converter_rect_aligned (gint x, gint y, gint w, gint h,
    gint frame_w, gint frame_h, guint n_planes, const guint w_sub[4],
    const guint h_sub[4])
{
  if (x < 0 || y < 0 || w < 0 || h < 0 ||
      x + w > frame_w || y + h > frame_h)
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
gst_cuda_converter_try_lanczos_direct (GstCudaConverter * self,
    GstVideoFrame * src_frame, GstVideoFrame * dst_frame,
    GstCudaMemory * cmem, GstCudaStream * stream, gboolean * handled)
{
  auto priv = self->priv;
  *handled = FALSE;

  GstVideoFormat in_fmt = GST_VIDEO_INFO_FORMAT (&priv->in_info);
  GstVideoFormat out_fmt = GST_VIDEO_INFO_FORMAT (&priv->out_info);

  if (in_fmt != out_fmt || priv->const_buf->do_convert ||
      priv->blend || priv->alpha != 1.0 || priv->const_buf->premultiplied_alpha)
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

  if (priv->src_width <= 0 || priv->src_height <= 0)
    return TRUE;

  if (!gst_cuda_converter_rect_aligned (priv->src_x, priv->src_y,
          priv->src_width, priv->src_height, src_frame_w, src_frame_h,
          n_planes, w_sub, h_sub))
    return TRUE;

  if (!gst_cuda_converter_rect_aligned (priv->dest_x, priv->dest_y,
          priv->dest_width, priv->dest_height, dst_frame_w, dst_frame_h,
          n_planes, w_sub, h_sub))
    return TRUE;

  if (!gst_cuda_converter_ensure_lanczos_kernels (self))
    return FALSE;

  auto stream_handle = gst_cuda_stream_get_handle (stream);
  gboolean has_border = (priv->dest_x != 0 || priv->dest_y != 0 ||
      priv->dest_width != dst_frame_w || priv->dest_height != dst_frame_h);

  gboolean swaps_axes = gst_cuda_converter_swaps_axes (priv->video_direction);
  GstCudaLanczosParamKey key;
  const guint8 *src_ptrs[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  guint64 src_pitches[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint8 *dst_ptrs[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  guint64 dst_pitches[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_off_x[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_off_y[GST_VIDEO_MAX_COMPONENTS] = { 0, };

  if (priv->dest_width > 0 && priv->dest_height > 0) {
    key.format = in_fmt;
    key.direction = priv->video_direction;
    key.chroma_method = priv->chroma_resampler_method;
    key.n_planes = n_planes;

    for (guint p = 0; p < n_planes; p++) {
      guint sx_p = (guint) priv->src_x >> w_sub[p];
      guint sy_p = (guint) priv->src_y >> h_sub[p];
      guint sw_p = (priv->src_x == 0 && priv->src_width == src_frame_w) ?
          (guint) GST_VIDEO_INFO_COMP_WIDTH (&cmem->info, p) :
          ((guint) priv->src_width >> w_sub[p]);
      guint sh_p = (priv->src_y == 0 && priv->src_height == src_frame_h) ?
          (guint) GST_VIDEO_INFO_COMP_HEIGHT (&cmem->info, p) :
          ((guint) priv->src_height >> h_sub[p]);

      guint out_p_w = (priv->dest_x == 0 && priv->dest_width == dst_frame_w) ?
          (guint) GST_VIDEO_FRAME_COMP_WIDTH (dst_frame, p) :
          ((guint) priv->dest_width >> w_sub[p]);
      guint out_p_h = (priv->dest_y == 0 && priv->dest_height == dst_frame_h) ?
          (guint) GST_VIDEO_FRAME_COMP_HEIGHT (dst_frame, p) :
          ((guint) priv->dest_height >> h_sub[p]);

      key.src_w[p] = sw_p;
      key.src_h[p] = sh_p;
      key.dst_w[p] = swaps_axes ? out_p_h : out_p_w;
      key.dst_h[p] = swaps_axes ? out_p_w : out_p_h;

      src_pitches[p] = (guint64) GST_VIDEO_FRAME_PLANE_STRIDE (src_frame, p);
      src_ptrs[p] = (const guint8 *) GST_VIDEO_FRAME_PLANE_DATA (src_frame, p) +
          sy_p * src_pitches[p] + sx_p * channels[p];

      dst_pitches[p] = (guint64) GST_VIDEO_FRAME_PLANE_STRIDE (dst_frame, p);
      dst_ptrs[p] = (guint8 *) GST_VIDEO_FRAME_PLANE_DATA (dst_frame, p);
      dst_off_x[p] = (guint) priv->dest_x >> w_sub[p];
      dst_off_y[p] = (guint) priv->dest_y >> h_sub[p];
    }

    if (!gst_cuda_converter_update_lanczos_params (self, key, is_chroma,
            stream))
      return TRUE;
  }

  if (priv->fill_border && has_border) {
    for (guint p = 0; p < n_planes; p++) {
      CUdeviceptr dst_dev = (CUdeviceptr) GST_VIDEO_FRAME_PLANE_DATA (dst_frame, p);
      unsigned long long dp =
          (unsigned long long) GST_VIDEO_FRAME_PLANE_STRIDE (dst_frame, p);
      unsigned int pw = GST_VIDEO_FRAME_COMP_WIDTH (dst_frame, p);
      unsigned int ph = GST_VIDEO_FRAME_COMP_HEIGHT (dst_frame, p);
      unsigned int left = (unsigned int) priv->dest_x >> w_sub[p];
      unsigned int top = (unsigned int) priv->dest_y >> h_sub[p];
      unsigned int right = (priv->dest_x == 0 && priv->dest_width == dst_frame_w) ?
          pw : (unsigned int) (priv->dest_x + priv->dest_width) >> w_sub[p];
      unsigned int bottom = (priv->dest_y == 0 && priv->dest_height == dst_frame_h) ?
          ph : (unsigned int) (priv->dest_y + priv->dest_height) >> h_sub[p];
      unsigned int ch = channels[p];
      guint bvals[4];
      gst_cuda_converter_get_border_plane_bytes (out_fmt, p, priv->const_buf, bvals);
      unsigned int v0 = bvals[0], v1 = bvals[1], v2 = bvals[2], v3 = bvals[3];

      gpointer bargs[] = { &dst_dev, &dp, &pw, &ph, &left, &top, &right,
        &bottom, &ch, &v0, &v1, &v2, &v3
      };

      CUresult ret = CuLaunchKernel (priv->fill_border_func,
          DIV_UP (pw, CUDA_BLOCK_X), DIV_UP (ph, CUDA_BLOCK_Y), 1,
          CUDA_BLOCK_X, CUDA_BLOCK_Y, 1, 0, stream_handle, bargs, nullptr);
      if (!gst_cuda_result (ret)) {
        GST_ERROR_OBJECT (self, "Failed to launch border fill kernel on plane %u", p);
        return FALSE;
      }
    }
  }

  if (priv->dest_width == 0 || priv->dest_height == 0) {
    *handled = TRUE;
    return TRUE;
  }

  if (!gst_cuda_converter_launch_lanczos_planes (self, n_planes, channels,
          src_ptrs, src_pitches, key.src_w, key.src_h,
          dst_ptrs, dst_pitches, key.dst_w, key.dst_h,
          dst_off_x, dst_off_y, stream))
    return FALSE;

  *handled = TRUE;
  return TRUE;
}

static gboolean
gst_cuda_converter_try_lanczos_prescale (GstCudaConverter * self,
    GstVideoFrame * src_frame, GstCudaMemory * cmem, GstCudaStream * stream,
    CUtexObject * texture, gboolean * prescaled)
{
  auto priv = self->priv;
  auto stream_handle = gst_cuda_stream_get_handle (stream);
  *prescaled = FALSE;

  gboolean swaps_axes = gst_cuda_converter_swaps_axes (priv->video_direction);
  gint pre_w = swaps_axes ? priv->dest_height : priv->dest_width;
  gint pre_h = swaps_axes ? priv->dest_width : priv->dest_height;

  if (pre_w <= 0 || pre_h <= 0 || pre_w > 16384 || pre_h > 16384 ||
      priv->src_width <= 0 || priv->src_height <= 0)
    return TRUE;

  if (priv->src_width == pre_w && priv->src_height == pre_h)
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

  if (!gst_cuda_converter_rect_aligned (priv->src_x, priv->src_y,
          priv->src_width, priv->src_height, src_frame_w, src_frame_h,
          n_planes, w_sub, h_sub))
    return TRUE;

  if (!gst_cuda_converter_ensure_lanczos_kernels (self))
    return FALSE;

  if (priv->unpack_func) {
    if (!priv->fallback_mem) {
      gst_video_info_set_format (&priv->texture_info,
          GST_VIDEO_INFO_FORMAT (&priv->texture_info), cmem->info.width,
          cmem->info.height);
      if (priv->stream) {
        priv->fallback_mem =
            (GstCudaMemory *) gst_cuda_allocator_alloc_stream_ordered (nullptr,
            self->context, priv->stream, &priv->texture_info);
      } else {
        priv->fallback_mem =
            (GstCudaMemory *) gst_cuda_allocator_alloc (nullptr,
            self->context, nullptr, &priv->texture_info);
      }
      if (!priv->fallback_mem) {
        GST_ERROR_OBJECT (self, "Couldn't create unpack memory");
        return FALSE;
      }
    }
    if (!gst_cuda_converter_unpack_rgb (self, src_frame, stream_handle))
      return FALSE;
  }

  if (priv->lanczos_tmp_mem &&
      (priv->lanczos_tmp_mem->info.width != pre_w ||
          priv->lanczos_tmp_mem->info.height != pre_h ||
          GST_VIDEO_INFO_FORMAT (&priv->lanczos_tmp_mem->info) != stage_fmt)) {
    gst_cuda_converter_sync_lanczos_streams (self, stream);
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
  } else if (gst_cuda_converter_lanczos_stream_changed (self, stream)) {
    gst_cuda_converter_sync_lanczos_streams (self, stream);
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
  key.chroma_method = priv->chroma_resampler_method;
  key.n_planes = n_planes;

  const guint8 *src_ptrs[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  guint64 src_pitches[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint8 *dst_ptrs[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  guint64 dst_pitches[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_off_x[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint dst_off_y[GST_VIDEO_MAX_COMPONENTS] = { 0, };

  const GstVideoInfo *src_info_ref =
      priv->unpack_func ? &priv->fallback_mem->info : &cmem->info;

  for (guint p = 0; p < n_planes; p++) {
    guint sx_p = (guint) priv->src_x >> w_sub[p];
    guint sy_p = (guint) priv->src_y >> h_sub[p];
    guint sw_p = (priv->src_x == 0 && priv->src_width == src_frame_w) ?
        (guint) GST_VIDEO_INFO_COMP_WIDTH (src_info_ref, p) :
        ((guint) priv->src_width >> w_sub[p]);
    guint sh_p = (priv->src_y == 0 && priv->src_height == src_frame_h) ?
        (guint) GST_VIDEO_INFO_COMP_HEIGHT (src_info_ref, p) :
        ((guint) priv->src_height >> h_sub[p]);

    key.src_w[p] = sw_p;
    key.src_h[p] = sh_p;
    key.dst_w[p] =
        (guint) GST_VIDEO_INFO_COMP_WIDTH (&priv->lanczos_tmp_mem->info, p);
    key.dst_h[p] =
        (guint) GST_VIDEO_INFO_COMP_HEIGHT (&priv->lanczos_tmp_mem->info, p);

    if (priv->unpack_func) {
      src_pitches[p] = (guint64) priv->fallback_mem->info.stride[p];
      src_ptrs[p] = (const guint8 *) src_map.data +
          priv->fallback_mem->info.offset[p] +
          sy_p * src_pitches[p] + sx_p * channels[p];
    } else {
      src_pitches[p] = (guint64) GST_VIDEO_FRAME_PLANE_STRIDE (src_frame, p);
      src_ptrs[p] = (const guint8 *) GST_VIDEO_FRAME_PLANE_DATA (src_frame, p) +
          sy_p * src_pitches[p] + sx_p * channels[p];
    }

    dst_pitches[p] = (guint64) priv->lanczos_tmp_mem->info.stride[p];
    dst_ptrs[p] =
        (guint8 *) dst_map.data + priv->lanczos_tmp_mem->info.offset[p];
  }

  gboolean ok = gst_cuda_converter_update_lanczos_params (self, key, is_chroma,
      stream);
  if (ok) {
    ok = gst_cuda_converter_launch_lanczos_planes (self, n_planes, channels,
        src_ptrs, src_pitches, key.src_w, key.src_h,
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
      GST_ERROR_OBJECT (self, "Couldn't get Lanczos intermediate texture %u", p);
      CuStreamSynchronize (stream_handle);
      return FALSE;
    }
  }

  *prescaled = TRUE;
  return TRUE;
}

/**
 * gst_cuda_converter_convert_frame:
 * @convert: a #GstCudaConverter
 * @stream: (nullable): a #GstCudaStream
 * @src_frame: a #GstVideoFrame
 * @dst_frame: a #GstVideoFrame
 *
 * Performs conversion operation
 *
 * Returns: %TRUE if successful
 *
 * Since: 1.30
 */
gboolean
gst_cuda_converter_convert_frame (GstCudaConverter * converter,
    GstCudaStream * stream, GstVideoFrame * src_frame,
    GstVideoFrame * dst_frame)
{
  GstCudaConverterPrivate *priv;
  const TextureFormat *format;
  CUtexObject texture[GST_VIDEO_MAX_COMPONENTS] = { 0, };
  guint8 *dst[GST_VIDEO_MAX_COMPONENTS] = { nullptr, };
  gint stride[2] = { 0, };
  guint i;
  gboolean ret = FALSE;
  CUresult cuda_ret;
  gint width, height;
  gboolean need_sync = FALSE;
  GstCudaMemory *cmem;
  gint off_x = 0;
  gint off_y = 0;

  g_return_val_if_fail (GST_IS_CUDA_CONVERTER (converter), FALSE);
  g_return_val_if_fail (stream == nullptr ||
      GST_IS_CUDA_STREAM (stream), FALSE);
  g_return_val_if_fail (src_frame != nullptr, FALSE);
  g_return_val_if_fail (dst_frame != nullptr, FALSE);

  auto stream_handle = gst_cuda_stream_get_handle (stream);

  priv = converter->priv;
  format = priv->texture_fmt;

  g_assert (format);

  std::lock_guard < std::mutex > lk (priv->lock);

  width = GST_VIDEO_FRAME_WIDTH (dst_frame);
  height = GST_VIDEO_FRAME_HEIGHT (dst_frame);

  if (!priv->fill_border) {
    gint x1 = MAX (priv->dest_x, 0);
    gint y1 = MAX (priv->dest_y, 0);
    gint64 x2 = MIN ((gint64) priv->dest_x + priv->dest_width, (gint64) width);
    gint64 y2 =
        MIN ((gint64) priv->dest_y + priv->dest_height, (gint64) height);

    if (x2 <= x1 || y2 <= y1)
      return TRUE;

    off_x = x1;
    off_y = y1;
    width = (gint) (x2 - x1);
    height = (gint) (y2 - y1);
  }

  ConstBuffer launch_const_buf;
  ConstBuffer *const_buf_ptr = priv->const_buf;
  gboolean lanczos_prescaled = FALSE;

  cmem = (GstCudaMemory *) gst_buffer_peek_memory (src_frame->buffer, 0);
  g_return_val_if_fail (gst_is_cuda_memory (GST_MEMORY_CAST (cmem)), FALSE);

  if (!gst_cuda_context_push (converter->context)) {
    GST_ERROR_OBJECT (converter, "Couldn't push context");
    return FALSE;
  }

  if (cmem->info.width != priv->prev_src_width ||
      cmem->info.height != priv->prev_src_height) {
    GST_DEBUG_OBJECT (converter, "Input frame size updated %dx%d -> %dx%d",
        priv->prev_src_width, priv->prev_src_height,
        cmem->info.width, cmem->info.height);

    priv->prev_src_width = cmem->info.width;
    priv->prev_src_height = cmem->info.height;

    if (priv->fallback_mem) {
      if (priv->fallback_mem->info.width != cmem->info.width ||
          priv->fallback_mem->info.height != cmem->info.height) {
        GST_DEBUG_OBJECT (converter, "Releasing previous fallback memory");
        gst_memory_unref ((GstMemory *) priv->fallback_mem);
        priv->fallback_mem = nullptr;
      }
    }

    priv->update_const_buf = TRUE;
  }

  if (priv->update_const_buf) {
    gst_cuda_converter_update_transform (converter, (float) cmem->info.width,
        cmem->info.height);
    priv->update_const_buf = FALSE;
  }

  if (priv->resampler_method == GST_VIDEO_RESAMPLER_METHOD_LANCZOS) {
    gboolean handled = FALSE;
    if (!gst_cuda_converter_try_lanczos_direct (converter, src_frame, dst_frame,
            cmem, stream, &handled))
      goto out;
    if (handled) {
      ret = TRUE;
      goto out;
    }

    if (!gst_cuda_converter_try_lanczos_prescale (converter, src_frame, cmem,
            stream, texture, &lanczos_prescaled))
      goto out;

    if (lanczos_prescaled) {
      launch_const_buf = *priv->const_buf;
      gst_cuda_converter_fill_transform (&launch_const_buf,
          priv->video_direction, 1.0f, 1.0f, 0.0f, 0.0f);
      const_buf_ptr = &launch_const_buf;
    }
  }

  if (lanczos_prescaled) {
    /* Textures are already bound from priv->lanczos_tmp_mem */
  } else if (priv->unpack_func) {
    if (!priv->fallback_mem) {
      gst_video_info_set_format (&priv->texture_info,
          GST_VIDEO_INFO_FORMAT (&priv->texture_info), cmem->info.width,
          cmem->info.height);
      if (priv->stream) {
        priv->fallback_mem =
            (GstCudaMemory *) gst_cuda_allocator_alloc_stream_ordered (nullptr,
            converter->context, priv->stream, &priv->texture_info);
      } else {
        priv->fallback_mem =
            (GstCudaMemory *) gst_cuda_allocator_alloc (nullptr,
            converter->context, nullptr, &priv->texture_info);
      }

      if (!priv->fallback_mem) {
        GST_ERROR_OBJECT (converter, "Couldn't create unpack memory");
        goto out;
      }
    }

    if (!gst_cuda_memory_get_texture (priv->fallback_mem, 0, priv->filter_mode,
            &texture[0])) {
      GST_ERROR_OBJECT (converter, "Couldn't get unpack texture");
      goto out;
    }

    if (!gst_cuda_converter_unpack_rgb (converter, src_frame, stream_handle))
      goto out;
  } else {
    gboolean need_fallback = FALSE;
    for (i = 0; i < GST_VIDEO_FRAME_N_PLANES (src_frame); i++) {
      if (!gst_cuda_memory_get_texture (cmem,
              i, priv->filter_mode, &texture[i])) {
        need_fallback = TRUE;
        need_sync = TRUE;
        break;
      }
    }

    if (need_fallback) {
      if (!priv->fallback_mem) {
        GstVideoInfo fallback_info;
        gst_video_info_set_format (&fallback_info,
            GST_VIDEO_INFO_FORMAT (&priv->in_info), cmem->info.width,
            cmem->info.height);

        if (priv->stream) {
          priv->fallback_mem = (GstCudaMemory *)
              gst_cuda_allocator_alloc_stream_ordered (nullptr,
              converter->context, priv->stream, &fallback_info);
        } else {
          priv->fallback_mem =
              (GstCudaMemory *) gst_cuda_allocator_alloc (nullptr,
              converter->context, nullptr, &fallback_info);
        }

        if (!priv->fallback_mem) {
          GST_ERROR_OBJECT (converter, "Couldn't create fallback memory");
          goto out;
        }
      }

      if (!gst_cuda_converter_copy_to_fallback (converter,
              src_frame, stream_handle, texture)) {
        goto out;
      }
    }
  }

  for (i = 0; i < GST_VIDEO_FRAME_N_PLANES (dst_frame); i++)
    dst[i] = (guint8 *) GST_VIDEO_FRAME_PLANE_DATA (dst_frame, i);

  stride[0] = stride[1] = GST_VIDEO_FRAME_PLANE_STRIDE (dst_frame, 0);
  if (GST_VIDEO_FRAME_N_PLANES (dst_frame) > 1)
    stride[1] = GST_VIDEO_FRAME_PLANE_STRIDE (dst_frame, 1);

  {
    gpointer args[] = { &texture[0], &texture[1], &texture[2], &texture[3],
      &dst[0], &dst[1], &dst[2], &dst[3], &stride[0], &stride[1],
      const_buf_ptr, &off_x, &off_y
    };

    cuda_ret = CuLaunchKernel (priv->main_func, DIV_UP (width, CUDA_BLOCK_X),
        DIV_UP (height, CUDA_BLOCK_Y), 1, CUDA_BLOCK_X, CUDA_BLOCK_Y, 1, 0,
        stream_handle, args, nullptr);
  }

  if (!gst_cuda_result (cuda_ret)) {
    GST_ERROR_OBJECT (converter, "Couldn't convert frame");
    if (lanczos_prescaled)
      CuStreamSynchronize (stream_handle);
    goto out;
  }

  if (need_sync)
    CuStreamSynchronize (stream_handle);

  ret = TRUE;

out:
  gst_cuda_context_pop (nullptr);
  return ret;
}
