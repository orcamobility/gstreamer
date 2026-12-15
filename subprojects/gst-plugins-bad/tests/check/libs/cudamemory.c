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

  return s;
}

GST_CHECK_MAIN_NOFORK (cudamemory);
