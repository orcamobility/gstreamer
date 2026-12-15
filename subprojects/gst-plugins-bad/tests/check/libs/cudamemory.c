/*
 * GStreamer
 * Copyright (C) 2023 Seungha Yang <seungha@centricular.com>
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

static GstCudaContext *context = NULL;
static GQuark memory_tester_quark;

static void
setup_func (void)
{
  context = gst_cuda_context_new (0);
  fail_unless (GST_IS_CUDA_CONTEXT (context));

  memory_tester_quark = g_quark_from_static_string ("gst-cuda-memory-tester");
}

static void
teardown_func (void)
{
  gst_object_unref (context);
}

static void
allocator_finalize_cb (gboolean * alloc_finalized)
{
  *alloc_finalized = TRUE;
}

GST_START_TEST (test_free_active_allocator)
{
  GstCudaPoolAllocator *alloc;
  GstVideoInfo info;
  GstMemory *mem = NULL;
  gboolean ret;
  GstFlowReturn flow_ret;
  gboolean alloc_finalized = FALSE;

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_NV12, 320, 240);

  alloc = gst_cuda_pool_allocator_new (context, NULL, &info);
  fail_unless (alloc);

  g_object_set_qdata_full (G_OBJECT (alloc), memory_tester_quark,
      &alloc_finalized, (GDestroyNotify) allocator_finalize_cb);

  /* inactive pool should return flusing */
  flow_ret = gst_cuda_pool_allocator_acquire_memory (alloc, &mem);
  fail_unless (flow_ret == GST_FLOW_FLUSHING);
  fail_if (mem);

  ret = gst_cuda_allocator_set_active (GST_CUDA_ALLOCATOR (alloc), TRUE);
  fail_unless (ret);

  flow_ret = gst_cuda_pool_allocator_acquire_memory (alloc, &mem);
  fail_unless (flow_ret == GST_FLOW_OK);
  fail_unless (mem);

  gst_object_unref (alloc);
  /* Only memory should hold refcount at this moment */
  fail_unless (G_OBJECT (alloc)->ref_count == 1);
  fail_if (alloc_finalized);

  /* allocator should be finalized as well */
  gst_memory_unref (mem);
  fail_unless (alloc_finalized);
}

GST_END_TEST;

GST_START_TEST (test_free_buffer_after_deactivate)
{
  GstVideoInfo info;
  gboolean ret;
  GstFlowReturn flow_ret;
  GstBufferPool *pool;
  GstStructure *config;
  GstCaps *caps;
  GstBuffer *buffers[2];
  gboolean alloc_finalized = FALSE;

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_NV12, 320, 240);

  caps = gst_video_info_to_caps (&info);
  fail_unless (caps);

  pool = gst_cuda_buffer_pool_new (context);
  fail_unless (pool);

  g_object_set_qdata_full (G_OBJECT (pool), memory_tester_quark,
      &alloc_finalized, (GDestroyNotify) allocator_finalize_cb);

  config = gst_buffer_pool_get_config (pool);
  fail_unless (config);

  gst_buffer_pool_config_set_params (config, caps, info.size, 0, 0);
  gst_caps_unref (caps);

  ret = gst_buffer_pool_set_config (pool, config);
  fail_unless (ret);

  ret = gst_buffer_pool_set_active (pool, TRUE);
  fail_unless (ret);

  flow_ret = gst_buffer_pool_acquire_buffer (pool, &buffers[0], NULL);
  fail_unless (flow_ret == GST_FLOW_OK);

  flow_ret = gst_buffer_pool_acquire_buffer (pool, &buffers[1], NULL);
  fail_unless (flow_ret == GST_FLOW_OK);

  ret = gst_buffer_pool_set_active (pool, FALSE);
  fail_unless (ret);
  fail_if (alloc_finalized);

  gst_object_unref (pool);
  fail_if (alloc_finalized);

  gst_buffer_unref (buffers[0]);
  fail_if (alloc_finalized);

  gst_buffer_unref (buffers[1]);
  fail_unless (alloc_finalized);
}

GST_END_TEST;

GST_START_TEST (test_stream_ordered_pool_no_idle_retention)
{
  gboolean supported = FALSE;
  GstCudaStream *stream;
  GstCudaMemoryPool *mem_pool;
  GstVideoInfo info;
  GstCaps *caps;
  GstBufferPool *pool;
  GstStructure *config;
  GstBuffer *buffers[3] = { NULL, NULL, NULL };
  GstBufferPoolAcquireParams params = { 0, };
  guint64 used_bytes = 1;

  params.flags = GST_BUFFER_POOL_ACQUIRE_FLAG_DONTWAIT;

  g_object_get (context, "stream-ordered-alloc", &supported, NULL);
  if (!supported)
    return;

  stream = gst_cuda_stream_new (context);
  fail_unless (stream);

  mem_pool = gst_cuda_context_get_memory_pool (context);
  fail_unless (mem_pool);

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_NV12, 640, 480);
  caps = gst_video_info_to_caps (&info);
  fail_unless (caps);

  pool = gst_cuda_buffer_pool_new (context);
  fail_unless (pool);

  config = gst_buffer_pool_get_config (pool);
  gst_buffer_pool_config_set_params (config, caps, info.size, 0, 2);
  gst_buffer_pool_config_set_cuda_stream (config, stream);
  gst_buffer_pool_config_set_cuda_stream_ordered_alloc (config, TRUE);
  gst_caps_unref (caps);

  fail_unless (gst_buffer_pool_set_config (pool, config));
  fail_unless (gst_buffer_pool_set_active (pool, TRUE));

  fail_unless_equals_int (gst_buffer_pool_acquire_buffer (pool, &buffers[0],
          NULL), GST_FLOW_OK);
  fail_unless_equals_int (gst_buffer_pool_acquire_buffer (pool, &buffers[1],
          NULL), GST_FLOW_OK);
  /* max_buffers=2 backpressure must still be enforced */
  fail_unless_equals_int (gst_buffer_pool_acquire_buffer (pool, &buffers[2],
          &params), GST_FLOW_EOS);

  /* Steady-state multi-buffer recycling: releasing one buffer while another is
   * still outstanding must retain it as the single idle reserve so the next
   * acquire reuses it instead of churning CuMemFreeAsync/CuMemAllocFromPoolAsync. */
  {
    GstMemory *first_mem = gst_buffer_peek_memory (buffers[0], 0);
    gst_buffer_unref (buffers[0]);
    buffers[0] = NULL;
    fail_unless_equals_int (gst_buffer_pool_acquire_buffer (pool, &buffers[2],
            NULL), GST_FLOW_OK);
    fail_unless (gst_buffer_peek_memory (buffers[2], 0) == first_mem);
  }

  /* Release both buffers while pool stays active; the burst buffer must return
   * to CUDA immediately, leaving at most the single reusable idle buffer. */
  gst_buffer_unref (buffers[1]);
  gst_buffer_unref (buffers[2]);

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuStreamSynchronize (
          gst_cuda_stream_get_handle (stream))));
  fail_unless (gst_cuda_result (CuMemPoolGetAttribute (
          gst_cuda_memory_pool_get_handle (mem_pool),
          CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used_bytes)));
  gst_cuda_context_pop (NULL);

  fail_unless (used_bytes > 0);
  fail_unless (used_bytes < 2 * info.size);

  /* Deactivating the pool must release the single reserved buffer back to CUDA */
  fail_unless (gst_buffer_pool_set_active (pool, FALSE));

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuStreamSynchronize (
          gst_cuda_stream_get_handle (stream))));
  fail_unless (gst_cuda_result (CuMemPoolGetAttribute (
          gst_cuda_memory_pool_get_handle (mem_pool),
          CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used_bytes)));
  gst_cuda_context_pop (NULL);

  fail_unless_equals_uint64 (used_bytes, 0);

  gst_object_unref (pool);
  gst_cuda_memory_pool_unref (mem_pool);
  gst_cuda_stream_unref (stream);
}

GST_END_TEST;

GST_START_TEST (test_context_shared_memory_pool)
{
  gboolean supported = FALSE;
  GstCudaContext *local_ctx;
  GstCudaMemoryPool *pool1;
  GstCudaMemoryPool *pool2;
  guint64 threshold = 0;
  gboolean ctx_finalized = FALSE;

  g_object_get (context, "stream-ordered-alloc", &supported, NULL);
  if (!supported)
    return;

  local_ctx = gst_cuda_context_new (0);
  fail_unless (local_ctx);
  g_object_set_qdata_full (G_OBJECT (local_ctx), memory_tester_quark,
      &ctx_finalized, (GDestroyNotify) allocator_finalize_cb);

  pool1 = gst_cuda_context_get_memory_pool (local_ctx);
  pool2 = gst_cuda_context_get_memory_pool (local_ctx);
  fail_unless (pool1);
  fail_unless (pool2);
  fail_unless (gst_cuda_memory_pool_get_handle (pool1) ==
      gst_cuda_memory_pool_get_handle (pool2));

  fail_unless (gst_cuda_memory_pool_set_release_threshold (pool1,
          64ULL * 1024 * 1024));
  fail_unless (gst_cuda_memory_pool_get_release_threshold (pool2, &threshold));
  fail_unless_equals_uint64 (threshold, 64ULL * 1024 * 1024);

  gst_cuda_memory_pool_unref (pool1);
  gst_cuda_memory_pool_unref (pool2);

  /* Ensure no reference cycle between GstCudaContext and GstCudaMemoryPool */
  gst_object_unref (local_ctx);
  fail_unless (ctx_finalized);
}

GST_END_TEST;

GST_START_TEST (test_stream_dependency)
{
  gboolean supported = FALSE;
  GstCudaStream *stream_a;
  GstCudaStream *stream_b;
  GstVideoInfo info;
  GstMemory *mem;

  g_object_get (context, "stream-ordered-alloc", &supported, NULL);
  if (!supported)
    return;

  stream_a = gst_cuda_stream_new (context);
  stream_b = gst_cuda_stream_new (context);
  fail_unless (stream_a && stream_b);

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_NV12, 320, 240);
  mem = gst_cuda_allocator_alloc_stream_ordered (NULL, context, stream_a,
      &info);
  fail_unless (mem);

  fail_unless (gst_cuda_memory_add_stream_dependency (GST_CUDA_MEMORY_CAST (mem),
          stream_b));

  gst_memory_unref (mem);
  gst_cuda_stream_unref (stream_b);
  gst_cuda_stream_unref (stream_a);
}

GST_END_TEST;

typedef struct
{
  CUdeviceptr dev_ptr;
  guint8 *host_dst;
  gsize check_size;
  guint8 expected_byte;
  gboolean called;
  gboolean bytes_ready;
} WrappedNotifyData;

static void
wrapped_notify_cb (gpointer user_data)
{
  WrappedNotifyData *data = (WrappedNotifyData *) user_data;

  data->called = TRUE;
  data->bytes_ready = (data->host_dst[0] == data->expected_byte &&
      data->host_dst[data->check_size - 1] == data->expected_byte);
  if (data->dev_ptr) {
    fail_unless (gst_cuda_result (CuMemFree (data->dev_ptr)));
    data->dev_ptr = 0;
  }
}

static void
queue_async_read_chain (CUdeviceptr src_ptr, CUdeviceptr tmp_ptr,
    guint8 * host_dst, gsize size, CUstream stream)
{
  guint i;

  memset (host_dst, 0, size);
  for (i = 0; i < 8; i++) {
    fail_unless (gst_cuda_result (CuMemcpyDtoDAsync (tmp_ptr, src_ptr, size,
                stream)));
  }
  fail_unless (gst_cuda_result (CuMemcpyDtoHAsync (host_dst, tmp_ptr, size,
              stream)));
}

GST_START_TEST (test_stream_dependency_syncs_wrapped_notify)
{
  GstCudaStream *stream_a;
  GstCudaStream *stream_b;
  GstVideoInfo info;
  CUdeviceptr dev_ptr = 0;
  CUdeviceptr tmp_ptr = 0;
  gsize pitch = 0;
  gsize size;
  guint8 *host_dst = NULL;
  WrappedNotifyData notify_data = { 0, };
  GstMemory *mem;

  stream_a = gst_cuda_stream_new (context);
  stream_b = gst_cuda_stream_new (context);
  fail_unless (stream_a && stream_b);

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_RGBA, 1024, 1024);

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuMemAllocPitch (&dev_ptr, &pitch,
              info.stride[0], info.height, 16)));
  info.stride[0] = (gint) pitch;
  info.size = pitch * info.height;
  size = info.size;

  fail_unless (gst_cuda_result (CuMemsetD2D8 (dev_ptr, pitch, 0xA5,
              info.width * 4, info.height)));
  fail_unless (gst_cuda_result (CuMemAlloc (&tmp_ptr, size)));
  fail_unless (gst_cuda_result (CuMemAllocHost ((void **) &host_dst, size)));
  gst_cuda_context_pop (NULL);

  notify_data.dev_ptr = dev_ptr;
  notify_data.host_dst = host_dst;
  notify_data.check_size = size;
  notify_data.expected_byte = 0xA5;

  mem = gst_cuda_allocator_alloc_wrapped (NULL, context, stream_a, &info,
      dev_ptr, &notify_data, wrapped_notify_cb);
  fail_unless (mem);

  /* Mirror cudaconvertscale: upstream NEED_SYNC is cleared by
   * gst_cuda_memory_sync() before reading on stream_b. */
  GST_MINI_OBJECT_FLAG_SET (mem, GST_CUDA_MEMORY_TRANSFER_NEED_SYNC);
  gst_cuda_memory_sync (GST_CUDA_MEMORY_CAST (mem));
  fail_if (GST_MEMORY_FLAG_IS_SET (mem, GST_CUDA_MEMORY_TRANSFER_NEED_SYNC));

  fail_unless (gst_cuda_context_push (context));
  queue_async_read_chain (dev_ptr, tmp_ptr, host_dst, size,
      gst_cuda_stream_get_handle (stream_b));
  gst_cuda_context_pop (NULL);

  fail_unless (gst_cuda_memory_add_stream_dependency (GST_CUDA_MEMORY_CAST (mem),
          stream_b));
  fail_unless (GST_MEMORY_FLAG_IS_SET (mem,
          GST_CUDA_MEMORY_TRANSFER_NEED_SYNC));

  /* Freeing mem must synchronize stream_a (ordered after stream_b) before
   * running wrapped_notify_cb() and freeing dev_ptr. */
  gst_memory_unref (mem);
  fail_unless (notify_data.called);
  fail_unless (notify_data.bytes_ready);

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuStreamSynchronize (
              gst_cuda_stream_get_handle (stream_b))));
  fail_unless (gst_cuda_result (CuMemFree (tmp_ptr)));
  fail_unless (gst_cuda_result (CuMemFreeHost (host_dst)));
  gst_cuda_context_pop (NULL);

  gst_cuda_stream_unref (stream_b);
  gst_cuda_stream_unref (stream_a);
}

GST_END_TEST;

GST_START_TEST (test_stream_dependency_same_and_default_stream)
{
  GstCudaStream *stream_a;
  GstCudaStream *stream_b;
  GstVideoInfo info;
  CUdeviceptr dev_ptr = 0;
  CUdeviceptr tmp_ptr = 0;
  gsize pitch = 0;
  gsize size;
  guint8 *host_dst = NULL;
  WrappedNotifyData notify_data = { 0, };
  GstMemory *mem;

  stream_a = gst_cuda_stream_new (context);
  stream_b = gst_cuda_stream_new (context);
  fail_unless (stream_a && stream_b);

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_RGBA, 1024, 1024);

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuMemAllocPitch (&dev_ptr, &pitch,
              info.stride[0], info.height, 16)));
  info.stride[0] = (gint) pitch;
  info.size = pitch * info.height;
  size = info.size;

  fail_unless (gst_cuda_result (CuMemsetD2D8 (dev_ptr, pitch, 0x3C,
              info.width * 4, info.height)));
  fail_unless (gst_cuda_result (CuMemAlloc (&tmp_ptr, size)));
  fail_unless (gst_cuda_result (CuMemAllocHost ((void **) &host_dst, size)));
  gst_cuda_context_pop (NULL);

  /* Case 1: same owning stream must still mark NEED_SYNC so sync/free wait */
  notify_data.dev_ptr = dev_ptr;
  notify_data.host_dst = host_dst;
  notify_data.check_size = size;
  notify_data.expected_byte = 0x3C;

  mem = gst_cuda_allocator_alloc_wrapped (NULL, context, stream_a, &info,
      dev_ptr, &notify_data, wrapped_notify_cb);
  fail_unless (mem);
  fail_if (GST_MEMORY_FLAG_IS_SET (mem, GST_CUDA_MEMORY_TRANSFER_NEED_SYNC));

  fail_unless (gst_cuda_context_push (context));
  queue_async_read_chain (dev_ptr, tmp_ptr, host_dst, size,
      gst_cuda_stream_get_handle (stream_a));
  gst_cuda_context_pop (NULL);

  fail_unless (gst_cuda_memory_add_stream_dependency (GST_CUDA_MEMORY_CAST (mem),
          stream_a));
  fail_unless (GST_MEMORY_FLAG_IS_SET (mem,
          GST_CUDA_MEMORY_TRANSFER_NEED_SYNC));

  gst_cuda_memory_sync (GST_CUDA_MEMORY_CAST (mem));
  fail_if (GST_MEMORY_FLAG_IS_SET (mem, GST_CUDA_MEMORY_TRANSFER_NEED_SYNC));
  fail_unless_equals_int (host_dst[0], 0x3C);
  fail_unless_equals_int (host_dst[size - 1], 0x3C);

  /* Queue again on stream_a and verify free syncs before notify */
  fail_unless (gst_cuda_context_push (context));
  queue_async_read_chain (dev_ptr, tmp_ptr, host_dst, size,
      gst_cuda_stream_get_handle (stream_a));
  gst_cuda_context_pop (NULL);

  fail_unless (gst_cuda_memory_add_stream_dependency (GST_CUDA_MEMORY_CAST (mem),
          stream_a));
  gst_memory_unref (mem);
  fail_unless (notify_data.called);
  fail_unless (notify_data.bytes_ready);

  /* Case 2: default-stream memory (priv->stream == NULL) must synchronize
   * the external stream directly in add_stream_dependency(). */
  memset (&notify_data, 0, sizeof (notify_data));
  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuMemAllocPitch (&dev_ptr, &pitch,
              info.width * 4, info.height, 16)));
  info.stride[0] = (gint) pitch;
  info.size = pitch * info.height;
  fail_unless_equals_uint64 (info.size, size);
  fail_unless (gst_cuda_result (CuMemsetD2D8 (dev_ptr, pitch, 0x7E,
              info.width * 4, info.height)));
  gst_cuda_context_pop (NULL);

  notify_data.dev_ptr = dev_ptr;
  notify_data.host_dst = host_dst;
  notify_data.check_size = size;
  notify_data.expected_byte = 0x7E;

  mem = gst_cuda_allocator_alloc_wrapped (NULL, context, NULL, &info,
      dev_ptr, &notify_data, wrapped_notify_cb);
  fail_unless (mem);

  fail_unless (gst_cuda_context_push (context));
  queue_async_read_chain (dev_ptr, tmp_ptr, host_dst, size,
      gst_cuda_stream_get_handle (stream_b));
  gst_cuda_context_pop (NULL);

  fail_unless (gst_cuda_memory_add_stream_dependency (GST_CUDA_MEMORY_CAST (mem),
          stream_b));
  /* stream_b must already be completed immediately after add_stream_dependency */
  fail_unless_equals_int (host_dst[0], 0x7E);
  fail_unless_equals_int (host_dst[size - 1], 0x7E);

  gst_memory_unref (mem);
  fail_unless (notify_data.called);
  fail_unless (notify_data.bytes_ready);

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuStreamSynchronize (
              gst_cuda_stream_get_handle (stream_b))));
  fail_unless (gst_cuda_result (CuMemFree (tmp_ptr)));
  fail_unless (gst_cuda_result (CuMemFreeHost (host_dst)));
  gst_cuda_context_pop (NULL);

  gst_cuda_stream_unref (stream_b);
  gst_cuda_stream_unref (stream_a);
}

GST_END_TEST;

GST_START_TEST (test_stream_dependency_stream_ordered_with_texture)
{
  gboolean supported = FALSE;
  GstCudaStream *stream_a;
  GstCudaStream *stream_b;
  GstVideoInfo info;
  GstMemory *mem;
  GstCudaMemory *cmem;
  GstMapInfo map;
  CUtexObject tex = 0;
  CUdeviceptr tmp_ptr = 0;
  guint8 *host_dst = NULL;
  gsize size;

  g_object_get (context, "stream-ordered-alloc", &supported, NULL);
  if (!supported)
    return;

  stream_a = gst_cuda_stream_new (context);
  stream_b = gst_cuda_stream_new (context);
  fail_unless (stream_a && stream_b);

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_RGBA, 1024, 1024);
  mem = gst_cuda_allocator_alloc_stream_ordered (NULL, context, stream_a,
      &info);
  fail_unless (mem);
  cmem = GST_CUDA_MEMORY_CAST (mem);
  size = cmem->info.size;

  fail_unless (gst_memory_map (mem, &map, GST_MAP_WRITE | GST_MAP_CUDA));
  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuMemsetD2D8 ((CUdeviceptr) map.data,
              cmem->info.stride[0], 0x5A, info.width * 4, info.height)));
  fail_unless (gst_cuda_result (CuMemAlloc (&tmp_ptr, size)));
  fail_unless (gst_cuda_result (CuMemAllocHost ((void **) &host_dst, size)));
  gst_cuda_context_pop (NULL);

  /* Clear NEED_SYNC before cross-stream read, as cudaconvertscale does. */
  gst_cuda_memory_sync (cmem);
  fail_if (GST_MEMORY_FLAG_IS_SET (mem, GST_CUDA_MEMORY_TRANSFER_NEED_SYNC));

  /* Create a cached CUtexObject so free requires synchronous teardown. */
  fail_unless (gst_cuda_memory_get_texture (cmem, 0, CU_TR_FILTER_MODE_LINEAR,
          &tex));
  fail_unless (tex != 0);

  fail_unless (gst_cuda_context_push (context));
  queue_async_read_chain ((CUdeviceptr) map.data, tmp_ptr, host_dst, size,
      gst_cuda_stream_get_handle (stream_b));
  gst_cuda_context_pop (NULL);
  gst_memory_unmap (mem, &map);

  fail_unless (gst_cuda_memory_add_stream_dependency (cmem, stream_b));
  fail_unless (GST_MEMORY_FLAG_IS_SET (mem,
          GST_CUDA_MEMORY_TRANSFER_NEED_SYNC));

  /* Unreffing must sync stream_a (ordered after stream_b) before
   * CuTexObjectDestroy(). */
  gst_memory_unref (mem);
  fail_unless_equals_int (host_dst[0], 0x5A);
  fail_unless_equals_int (host_dst[size - 1], 0x5A);

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuStreamSynchronize (
              gst_cuda_stream_get_handle (stream_b))));
  fail_unless (gst_cuda_result (CuMemFree (tmp_ptr)));
  fail_unless (gst_cuda_result (CuMemFreeHost (host_dst)));
  gst_cuda_context_pop (NULL);

  gst_cuda_stream_unref (stream_b);
  gst_cuda_stream_unref (stream_a);
}

GST_END_TEST;

GST_START_TEST (test_wrapped_memory_need_sync_without_map)
{
  GstCudaStream *stream_a;
  GstVideoInfo info;
  CUdeviceptr dev_ptr = 0;
  CUdeviceptr tmp_ptr = 0;
  gsize pitch = 0;
  gsize size;
  guint8 *host_dst = NULL;
  WrappedNotifyData notify_data = { 0, };
  GstMemory *mem;

  stream_a = gst_cuda_stream_new (context);
  fail_unless (stream_a);

  gst_video_info_set_format (&info, GST_VIDEO_FORMAT_RGBA, 1024, 1024);

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuMemAllocPitch (&dev_ptr, &pitch,
              info.stride[0], info.height, 16)));
  info.stride[0] = (gint) pitch;
  info.size = pitch * info.height;
  size = info.size;

  fail_unless (gst_cuda_result (CuMemsetD2D8 (dev_ptr, pitch, 0xC3,
              info.width * 4, info.height)));
  fail_unless (gst_cuda_result (CuMemAlloc (&tmp_ptr, size)));
  fail_unless (gst_cuda_result (CuMemAllocHost ((void **) &host_dst, size)));
  gst_cuda_context_pop (NULL);

  notify_data.dev_ptr = dev_ptr;
  notify_data.host_dst = host_dst;
  notify_data.check_size = size;
  notify_data.expected_byte = 0xC3;

  mem = gst_cuda_allocator_alloc_wrapped (NULL, context, stream_a, &info,
      dev_ptr, &notify_data, wrapped_notify_cb);
  fail_unless (mem);

  /* Queue async work on stream_a and mark NEED_SYNC without gst_memory_map(),
   * matching gst_nv_decoder_output_picture() zero-copy export. */
  fail_unless (gst_cuda_context_push (context));
  queue_async_read_chain (dev_ptr, tmp_ptr, host_dst, size,
      gst_cuda_stream_get_handle (stream_a));
  gst_cuda_context_pop (NULL);

  GST_MINI_OBJECT_FLAG_SET (mem, GST_CUDA_MEMORY_TRANSFER_NEED_SYNC);

  gst_memory_unref (mem);
  fail_unless (notify_data.called);
  fail_unless (notify_data.bytes_ready);

  fail_unless (gst_cuda_context_push (context));
  fail_unless (gst_cuda_result (CuStreamSynchronize (
              gst_cuda_stream_get_handle (stream_a))));
  fail_unless (gst_cuda_result (CuMemFree (tmp_ptr)));
  fail_unless (gst_cuda_result (CuMemFreeHost (host_dst)));
  gst_cuda_context_pop (NULL);

  gst_cuda_stream_unref (stream_a);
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
cudamemory_suite (void)
{
  Suite *s;
  TCase *tc_chain;

  s = suite_create ("cudamemory");
  tc_chain = tcase_create ("general");

  suite_add_tcase (s, tc_chain);
  tcase_add_checked_fixture (tc_chain, setup_func, teardown_func);

  if (!check_cuda_device ())
    return s;

  tcase_add_test (tc_chain, test_free_active_allocator);
  tcase_add_test (tc_chain, test_free_buffer_after_deactivate);
  tcase_add_test (tc_chain, test_stream_ordered_pool_no_idle_retention);
  tcase_add_test (tc_chain, test_context_shared_memory_pool);
  tcase_add_test (tc_chain, test_stream_dependency);
  tcase_add_test (tc_chain, test_stream_dependency_syncs_wrapped_notify);
  tcase_add_test (tc_chain, test_stream_dependency_same_and_default_stream);
  tcase_add_test (tc_chain, test_stream_dependency_stream_ordered_with_texture);
  tcase_add_test (tc_chain, test_wrapped_memory_need_sync_without_map);

  return s;
}

GST_CHECK_MAIN_NOFORK (cudamemory);
