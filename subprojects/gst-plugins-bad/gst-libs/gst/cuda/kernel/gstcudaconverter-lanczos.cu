/* GStreamer
 * Copyright (C) 2026 Nirbheek Chauhan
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

/* *INDENT-OFF* */
#ifdef __NVCC__
struct GstCudaLanczosAxis
{
  unsigned int offsets;
  unsigned int weights;
  unsigned int taps;
};

struct GstCudaLanczosParameters
{
  unsigned int direction;
  GstCudaLanczosAxis horizontal[4];
  GstCudaLanczosAxis vertical[4];
};

namespace {
constexpr int kBlockWidth = 32;
constexpr int kBlockRows = 8;
constexpr int kRowsPerThread = 4;
constexpr int kOutRows = kBlockRows * kRowsPerThread;
constexpr int kTileRows = 128;
constexpr int kMaxSharedTaps = 48;

__device__ inline void
store_pixel (unsigned char * dst, unsigned int pitch,
    unsigned int x, unsigned int y, unsigned int width, unsigned int height,
    unsigned int dst_off_x, unsigned int dst_off_y,
    unsigned int channels, unsigned int direction, unsigned char value)
{
  const unsigned int pixel = x / channels;
  unsigned int dx = pixel;
  unsigned int dy = y;
  switch (direction) {
    case 1: dx = height - 1 - y; dy = pixel; break;
    case 2: dx = width - 1 - pixel; dy = height - 1 - y; break;
    case 3: dx = y; dy = width - 1 - pixel; break;
    case 4: dx = width - 1 - pixel; break;
    case 5: dy = height - 1 - y; break;
    case 6: dx = y; dy = pixel; break;
    case 7: dx = height - 1 - y; dy = width - 1 - pixel; break;
  }
  dst[static_cast<size_t> (dst_off_y + dy) * pitch +
      (dst_off_x + dx) * channels + x % channels] = value;
}
}

extern "C" {
__global__ void __launch_bounds__(256)
GstCudaConverterLanczos_u8 (
    const unsigned char * __restrict__ src, unsigned int src_pitch,
    unsigned char * __restrict__ dst, unsigned int dst_pitch,
    unsigned int src_width, unsigned int src_height,
    unsigned int dst_width, unsigned int dst_height,
    unsigned int dst_off_x, unsigned int dst_off_y,
    unsigned int channels, unsigned int plane,
    const unsigned char * __restrict__ parameters,
    unsigned int parameters_size)
{
  const unsigned int x = blockIdx.x * kBlockWidth + threadIdx.x;
  const unsigned int y0 = blockIdx.y * kOutRows;
  const bool valid_x = x < dst_width * channels;

  if (plane >= 4 || parameters_size < sizeof (GstCudaLanczosParameters))
    return;

  const GstCudaLanczosParameters geometry =
      *reinterpret_cast<const GstCudaLanczosParameters *> (parameters);

  if (src_width == dst_width && src_height == dst_height) {
    for (int r = 0; r < kRowsPerThread; ++r) {
      const unsigned int y = y0 + threadIdx.y + r * kBlockRows;
      if (valid_x && y < dst_height) {
        store_pixel (dst, dst_pitch, x, y, dst_width, dst_height,
            dst_off_x, dst_off_y, channels, geometry.direction,
            src[static_cast<size_t> (y) * src_pitch + x]);
      }
    }
    return;
  }

  const GstCudaLanczosAxis horizontal = geometry.horizontal[plane];
  const GstCudaLanczosAxis vertical = geometry.vertical[plane];
  const unsigned int * __restrict__ x_offset =
      reinterpret_cast<const unsigned int *> (parameters + horizontal.offsets);
  const unsigned int * __restrict__ y_offset =
      reinterpret_cast<const unsigned int *> (parameters + vertical.offsets);
  const float * __restrict__ x_weights =
      reinterpret_cast<const float *> (parameters + horizontal.weights);
  const float * __restrict__ y_weights =
      reinterpret_cast<const float *> (parameters + vertical.weights);
  const unsigned int htaps = horizontal.taps;
  const unsigned int vtaps = vertical.taps;
  const bool h_shared = htaps <= kMaxSharedTaps;
  const bool v_shared = vtaps <= kMaxSharedTaps;

  __shared__ float tile[kBlockWidth * kTileRows];
  __shared__ float hw[kMaxSharedTaps * kBlockWidth];
  __shared__ float vw[kMaxSharedTaps * kOutRows];

  const unsigned int tid = threadIdx.y * kBlockWidth + threadIdx.x;
  const unsigned int pixel = x / channels;
  const unsigned int channel = x % channels;
  const unsigned int y_last = min (dst_height, y0 + kOutRows) - 1;
  if (y0 > y_last)
    return;

  if (h_shared) {
    for (unsigned int k = threadIdx.y; k < htaps; k += kBlockRows) {
      hw[k * kBlockWidth + threadIdx.x] =
          valid_x ? x_weights[pixel * htaps + k] : 0.0f;
    }
  }
  if (v_shared) {
    const unsigned int n = (y_last - y0 + 1) * vtaps;
    for (unsigned int i = tid; i < n; i += kBlockWidth * kBlockRows) {
      const unsigned int r = i / vtaps;
      const unsigned int k = i % vtaps;
      vw[k * kOutRows + r] = y_weights[(y0 + r) * vtaps + k];
    }
  }

  const unsigned int first = y_offset[y0];
  const unsigned int last = y_offset[y_last] + vtaps;
  const unsigned int xo = valid_x ? x_offset[pixel] : 0;
  const unsigned char * __restrict__ col = src + xo * channels + channel;

  unsigned int my_off[kRowsPerThread];
  float sum[kRowsPerThread];
#pragma unroll
  for (int r = 0; r < kRowsPerThread; ++r) {
    const unsigned int y = min (y0 + threadIdx.y + r * kBlockRows, y_last);
    my_off[r] = y_offset[y];
    sum[r] = 0.0f;
  }
  __syncthreads ();

  for (unsigned int chunk = first; chunk < last; chunk += kTileRows) {
    const unsigned int end = min (chunk + kTileRows, last);
    if (valid_x) {
      for (unsigned int row = threadIdx.y; row < end - chunk;
           row += kBlockRows) {
        const unsigned char * __restrict__ p =
            col + static_cast<size_t> (chunk + row) * src_pitch;
        float filtered = 0.0f;
        if (h_shared) {
          for (unsigned int k = 0; k < htaps; ++k)
            filtered += __ldg (p + k * channels) * hw[k * kBlockWidth + threadIdx.x];
        } else {
          for (unsigned int k = 0; k < htaps; ++k)
            filtered += __ldg (p + k * channels) * x_weights[pixel * htaps + k];
        }
        tile[row * kBlockWidth + threadIdx.x] = filtered;
      }
    }
    __syncthreads ();

    if (valid_x) {
#pragma unroll
      for (int r = 0; r < kRowsPerThread; ++r) {
        const unsigned int ry = threadIdx.y + r * kBlockRows;
        const unsigned int y = y0 + ry;
        if (y <= y_last) {
          const unsigned int begin_row = max (chunk, my_off[r]);
          const unsigned int end_row = min (end, my_off[r] + vtaps);
          float s = sum[r];
          if (v_shared) {
            for (unsigned int row = begin_row; row < end_row; ++row) {
              s += tile[(row - chunk) * kBlockWidth + threadIdx.x] *
                  vw[(row - my_off[r]) * kOutRows + ry];
            }
          } else {
            for (unsigned int row = begin_row; row < end_row; ++row) {
              s += tile[(row - chunk) * kBlockWidth + threadIdx.x] *
                  y_weights[y * vtaps + row - my_off[r]];
            }
          }
          sum[r] = s;
        }
      }
    }
    if (end < last)
      __syncthreads ();
  }

  if (valid_x) {
#pragma unroll
    for (int r = 0; r < kRowsPerThread; ++r) {
      const unsigned int y = y0 + threadIdx.y + r * kBlockRows;
      if (y <= y_last) {
        store_pixel (dst, dst_pitch, x, y, dst_width, dst_height,
            dst_off_x, dst_off_y, channels, geometry.direction,
            static_cast<unsigned char> (min (255, max (0, __float2int_rn (sum[r])))));
      }
    }
  }
}

__global__ void
GstCudaConverterFillBorder_u8 (unsigned char * dst, unsigned int pitch,
    unsigned int width, unsigned int height,
    unsigned int left, unsigned int top, unsigned int right, unsigned int bottom,
    unsigned int channels, unsigned int val0, unsigned int val1,
    unsigned int val2, unsigned int val3)
{
  const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;
  if (x >= left && x < right && y >= top && y < bottom)
    return;
  unsigned char * p = dst + static_cast<size_t> (y) * pitch + x * channels;
  p[0] = static_cast<unsigned char> (val0);
  if (channels > 1)
    p[1] = static_cast<unsigned char> (val1);
  if (channels > 2)
    p[2] = static_cast<unsigned char> (val2);
  if (channels > 3)
    p[3] = static_cast<unsigned char> (val3);
}
}
#else
static const char GstCudaConverterLanczos_str[] =
"struct GstCudaLanczosAxis\n"
"{\n"
"  unsigned int offsets;\n"
"  unsigned int weights;\n"
"  unsigned int taps;\n"
"};\n"
"\n"
"struct GstCudaLanczosParameters\n"
"{\n"
"  unsigned int direction;\n"
"  GstCudaLanczosAxis horizontal[4];\n"
"  GstCudaLanczosAxis vertical[4];\n"
"};\n"
"\n"
"namespace {\n"
"constexpr int kBlockWidth = 32;\n"
"constexpr int kBlockRows = 8;\n"
"constexpr int kRowsPerThread = 4;\n"
"constexpr int kOutRows = kBlockRows * kRowsPerThread;\n"
"constexpr int kTileRows = 128;\n"
"constexpr int kMaxSharedTaps = 48;\n"
"\n"
"__device__ inline void\n"
"store_pixel (unsigned char * dst, unsigned int pitch,\n"
"    unsigned int x, unsigned int y, unsigned int width, unsigned int height,\n"
"    unsigned int dst_off_x, unsigned int dst_off_y,\n"
"    unsigned int channels, unsigned int direction, unsigned char value)\n"
"{\n"
"  const unsigned int pixel = x / channels;\n"
"  unsigned int dx = pixel;\n"
"  unsigned int dy = y;\n"
"  switch (direction) {\n"
"    case 1: dx = height - 1 - y; dy = pixel; break;\n"
"    case 2: dx = width - 1 - pixel; dy = height - 1 - y; break;\n"
"    case 3: dx = y; dy = width - 1 - pixel; break;\n"
"    case 4: dx = width - 1 - pixel; break;\n"
"    case 5: dy = height - 1 - y; break;\n"
"    case 6: dx = y; dy = pixel; break;\n"
"    case 7: dx = height - 1 - y; dy = width - 1 - pixel; break;\n"
"  }\n"
"  dst[static_cast<size_t> (dst_off_y + dy) * pitch +\n"
"      (dst_off_x + dx) * channels + x % channels] = value;\n"
"}\n"
"}\n"
"\n"
"extern \"C\" {\n"
"__global__ void __launch_bounds__(256)\n"
"GstCudaConverterLanczos_u8 (\n"
"    const unsigned char * __restrict__ src, unsigned int src_pitch,\n"
"    unsigned char * __restrict__ dst, unsigned int dst_pitch,\n"
"    unsigned int src_width, unsigned int src_height,\n"
"    unsigned int dst_width, unsigned int dst_height,\n"
"    unsigned int dst_off_x, unsigned int dst_off_y,\n"
"    unsigned int channels, unsigned int plane,\n"
"    const unsigned char * __restrict__ parameters,\n"
"    unsigned int parameters_size)\n"
"{\n"
"  const unsigned int x = blockIdx.x * kBlockWidth + threadIdx.x;\n"
"  const unsigned int y0 = blockIdx.y * kOutRows;\n"
"  const bool valid_x = x < dst_width * channels;\n"
"\n"
"  if (plane >= 4 || parameters_size < sizeof (GstCudaLanczosParameters))\n"
"    return;\n"
"\n"
"  const GstCudaLanczosParameters geometry =\n"
"      *reinterpret_cast<const GstCudaLanczosParameters *> (parameters);\n"
"\n"
"  if (src_width == dst_width && src_height == dst_height) {\n"
"    for (int r = 0; r < kRowsPerThread; ++r) {\n"
"      const unsigned int y = y0 + threadIdx.y + r * kBlockRows;\n"
"      if (valid_x && y < dst_height) {\n"
"        store_pixel (dst, dst_pitch, x, y, dst_width, dst_height,\n"
"            dst_off_x, dst_off_y, channels, geometry.direction,\n"
"            src[static_cast<size_t> (y) * src_pitch + x]);\n"
"      }\n"
"    }\n"
"    return;\n"
"  }\n"
"\n"
"  const GstCudaLanczosAxis horizontal = geometry.horizontal[plane];\n"
"  const GstCudaLanczosAxis vertical = geometry.vertical[plane];\n"
"  const unsigned int * __restrict__ x_offset =\n"
"      reinterpret_cast<const unsigned int *> (parameters + horizontal.offsets);\n"
"  const unsigned int * __restrict__ y_offset =\n"
"      reinterpret_cast<const unsigned int *> (parameters + vertical.offsets);\n"
"  const float * __restrict__ x_weights =\n"
"      reinterpret_cast<const float *> (parameters + horizontal.weights);\n"
"  const float * __restrict__ y_weights =\n"
"      reinterpret_cast<const float *> (parameters + vertical.weights);\n"
"  const unsigned int htaps = horizontal.taps;\n"
"  const unsigned int vtaps = vertical.taps;\n"
"  const bool h_shared = htaps <= kMaxSharedTaps;\n"
"  const bool v_shared = vtaps <= kMaxSharedTaps;\n"
"\n"
"  __shared__ float tile[kBlockWidth * kTileRows];\n"
"  __shared__ float hw[kMaxSharedTaps * kBlockWidth];\n"
"  __shared__ float vw[kMaxSharedTaps * kOutRows];\n"
"\n"
"  const unsigned int tid = threadIdx.y * kBlockWidth + threadIdx.x;\n"
"  const unsigned int pixel = x / channels;\n"
"  const unsigned int channel = x % channels;\n"
"  const unsigned int y_last = min (dst_height, y0 + kOutRows) - 1;\n"
"  if (y0 > y_last)\n"
"    return;\n"
"\n"
"  if (h_shared) {\n"
"    for (unsigned int k = threadIdx.y; k < htaps; k += kBlockRows) {\n"
"      hw[k * kBlockWidth + threadIdx.x] =\n"
"          valid_x ? x_weights[pixel * htaps + k] : 0.0f;\n"
"    }\n"
"  }\n"
"  if (v_shared) {\n"
"    const unsigned int n = (y_last - y0 + 1) * vtaps;\n"
"    for (unsigned int i = tid; i < n; i += kBlockWidth * kBlockRows) {\n"
"      const unsigned int r = i / vtaps;\n"
"      const unsigned int k = i % vtaps;\n"
"      vw[k * kOutRows + r] = y_weights[(y0 + r) * vtaps + k];\n"
"    }\n"
"  }\n"
"\n"
"  const unsigned int first = y_offset[y0];\n"
"  const unsigned int last = y_offset[y_last] + vtaps;\n"
"  const unsigned int xo = valid_x ? x_offset[pixel] : 0;\n"
"  const unsigned char * __restrict__ col = src + xo * channels + channel;\n"
"\n"
"  unsigned int my_off[kRowsPerThread];\n"
"  float sum[kRowsPerThread];\n"
"#pragma unroll\n"
"  for (int r = 0; r < kRowsPerThread; ++r) {\n"
"    const unsigned int y = min (y0 + threadIdx.y + r * kBlockRows, y_last);\n"
"    my_off[r] = y_offset[y];\n"
"    sum[r] = 0.0f;\n"
"  }\n"
"  __syncthreads ();\n"
"\n"
"  for (unsigned int chunk = first; chunk < last; chunk += kTileRows) {\n"
"    const unsigned int end = min (chunk + kTileRows, last);\n"
"    if (valid_x) {\n"
"      for (unsigned int row = threadIdx.y; row < end - chunk;\n"
"           row += kBlockRows) {\n"
"        const unsigned char * __restrict__ p =\n"
"            col + static_cast<size_t> (chunk + row) * src_pitch;\n"
"        float filtered = 0.0f;\n"
"        if (h_shared) {\n"
"          for (unsigned int k = 0; k < htaps; ++k)\n"
"            filtered += __ldg (p + k * channels) * hw[k * kBlockWidth + threadIdx.x];\n"
"        } else {\n"
"          for (unsigned int k = 0; k < htaps; ++k)\n"
"            filtered += __ldg (p + k * channels) * x_weights[pixel * htaps + k];\n"
"        }\n"
"        tile[row * kBlockWidth + threadIdx.x] = filtered;\n"
"      }\n"
"    }\n"
"    __syncthreads ();\n"
"\n"
"    if (valid_x) {\n"
"#pragma unroll\n"
"      for (int r = 0; r < kRowsPerThread; ++r) {\n"
"        const unsigned int ry = threadIdx.y + r * kBlockRows;\n"
"        const unsigned int y = y0 + ry;\n"
"        if (y <= y_last) {\n"
"          const unsigned int begin_row = max (chunk, my_off[r]);\n"
"          const unsigned int end_row = min (end, my_off[r] + vtaps);\n"
"          float s = sum[r];\n"
"          if (v_shared) {\n"
"            for (unsigned int row = begin_row; row < end_row; ++row) {\n"
"              s += tile[(row - chunk) * kBlockWidth + threadIdx.x] *\n"
"                  vw[(row - my_off[r]) * kOutRows + ry];\n"
"            }\n"
"          } else {\n"
"            for (unsigned int row = begin_row; row < end_row; ++row) {\n"
"              s += tile[(row - chunk) * kBlockWidth + threadIdx.x] *\n"
"                  y_weights[y * vtaps + row - my_off[r]];\n"
"            }\n"
"          }\n"
"          sum[r] = s;\n"
"        }\n"
"      }\n"
"    }\n"
"    if (end < last)\n"
"      __syncthreads ();\n"
"  }\n"
"\n"
"  if (valid_x) {\n"
"#pragma unroll\n"
"    for (int r = 0; r < kRowsPerThread; ++r) {\n"
"      const unsigned int y = y0 + threadIdx.y + r * kBlockRows;\n"
"      if (y <= y_last) {\n"
"        store_pixel (dst, dst_pitch, x, y, dst_width, dst_height,\n"
"            dst_off_x, dst_off_y, channels, geometry.direction,\n"
"            static_cast<unsigned char> (min (255, max (0, __float2int_rn (sum[r])))));\n"
"      }\n"
"    }\n"
"  }\n"
"}\n"
"\n"
"__global__ void\n"
"GstCudaConverterFillBorder_u8 (unsigned char * dst, unsigned int pitch,\n"
"    unsigned int width, unsigned int height,\n"
"    unsigned int left, unsigned int top, unsigned int right, unsigned int bottom,\n"
"    unsigned int channels, unsigned int val0, unsigned int val1,\n"
"    unsigned int val2, unsigned int val3)\n"
"{\n"
"  const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;\n"
"  const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;\n"
"  if (x >= width || y >= height)\n"
"    return;\n"
"  if (x >= left && x < right && y >= top && y < bottom)\n"
"    return;\n"
"  unsigned char * p = dst + static_cast<size_t> (y) * pitch + x * channels;\n"
"  p[0] = static_cast<unsigned char> (val0);\n"
"  if (channels > 1)\n"
"    p[1] = static_cast<unsigned char> (val1);\n"
"  if (channels > 2)\n"
"    p[2] = static_cast<unsigned char> (val2);\n"
"  if (channels > 3)\n"
"    p[3] = static_cast<unsigned char> (val3);\n"
"}\n"
"}\n";
#endif
/* *INDENT-ON* */
