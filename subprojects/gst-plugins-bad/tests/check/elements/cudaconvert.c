/* GStreamer
 * Copyright (C) 2019 Seungha Yang <seungha.yang@navercorp.com>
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

#include <gst/check/gstcheck.h>
#include <gst/check/gstharness.h>
#include <gst/video/video.h>
#include <string.h>

static const gchar *run_visual_test = NULL;

static const gchar *YUV_FORMATS[] = {
  "I420", "YV12", "NV12", "NV21", "P010_10LE", "P016_LE", "I420_10LE", "Y444",
  "Y444_16LE", "Y42B", "I422_10LE", "I422_12LE",
};

static const gchar *RGB_FORMATS[] = {
  "BGRA", "RGBA", "RGBx", "BGRx", "ARGB", "ABGR", "RGB", "BGR", "BGR10A2_LE",
  "RGB10A2_LE", "RGBP", "BGRP", "GBR", "GBRA",
};

static gboolean
bus_cb (GstBus * bus, GstMessage * message, gpointer data)
{
  GMainLoop *loop = (GMainLoop *) data;
  switch (GST_MESSAGE_TYPE (message)) {
    case GST_MESSAGE_ERROR:{
      GError *err = NULL;
      gchar *debug = NULL;

      gst_message_parse_error (message, &err, &debug);

      GST_ERROR ("Error: %s : %s", err->message, debug);
      g_error_free (err);
      g_free (debug);

      fail_if (TRUE, "failed");
      g_main_loop_quit (loop);
    }
      break;
    case GST_MESSAGE_EOS:
      g_main_loop_quit (loop);
      break;
    default:
      break;
  }
  return TRUE;
}

static void
run_convert_pipelne (const gchar * in_format, const gchar * out_format)
{
  GstBus *bus;
  GMainLoop *loop = g_main_loop_new (NULL, FALSE);
  gchar *pipeline_str =
      g_strdup_printf ("videotestsrc num-buffers=1 is-live=true ! "
      "video/x-raw,format=%s,width=128,height=64,framerate=3/1,"
      "pixel-aspect-ratio=1/1 ! cudaupload ! "
      "cudaconvertscale ! cudadownload ! "
      "video/x-raw,format=%s,width=320,height=240,pixel-aspect-ratio=1/1 ! "
      "videoconvert ! %s", in_format, out_format,
      run_visual_test ? "autovideosink" : "fakesink");
  GstElement *pipeline;

  pipeline = gst_parse_launch (pipeline_str, NULL);
  fail_unless (pipeline != NULL);
  g_free (pipeline_str);

  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  gst_bus_add_watch (bus, (GstBusFunc) bus_cb, loop);

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  g_main_loop_run (loop);
  gst_element_set_state (pipeline, GST_STATE_NULL);

  gst_bus_remove_watch (bus);
  gst_object_unref (bus);
  gst_object_unref (pipeline);
  g_main_loop_unref (loop);
}

GST_START_TEST (test_convert_yuv_yuv)
{
  gint i, j;

  for (i = 0; i < G_N_ELEMENTS (YUV_FORMATS); i++) {
    for (j = 0; j < G_N_ELEMENTS (YUV_FORMATS); j++) {
      gst_println ("run conversion %s to %s", YUV_FORMATS[i], YUV_FORMATS[j]);
      run_convert_pipelne (YUV_FORMATS[i], YUV_FORMATS[j]);
    }
  }
}

GST_END_TEST;

GST_START_TEST (test_convert_yuv_rgb)
{
  gint i, j;

  for (i = 0; i < G_N_ELEMENTS (YUV_FORMATS); i++) {
    for (j = 0; j < G_N_ELEMENTS (RGB_FORMATS); j++) {
      gst_println ("run conversion %s to %s", YUV_FORMATS[i], RGB_FORMATS[j]);
      run_convert_pipelne (YUV_FORMATS[i], RGB_FORMATS[j]);
    }
  }
}

GST_END_TEST;

GST_START_TEST (test_convert_rgb_yuv)
{
  gint i, j;

  for (i = 0; i < G_N_ELEMENTS (RGB_FORMATS); i++) {
    for (j = 0; j < G_N_ELEMENTS (YUV_FORMATS); j++) {
      gst_println ("run conversion %s to %s", RGB_FORMATS[i], YUV_FORMATS[j]);
      run_convert_pipelne (RGB_FORMATS[i], YUV_FORMATS[j]);
    }
  }
}

GST_END_TEST;

GST_START_TEST (test_convert_rgb_rgb)
{
  gint i, j;

  for (i = 0; i < G_N_ELEMENTS (RGB_FORMATS); i++) {
    for (j = 0; j < G_N_ELEMENTS (RGB_FORMATS); j++) {
      gst_println ("run conversion %s to %s", RGB_FORMATS[i], RGB_FORMATS[j]);
      run_convert_pipelne (RGB_FORMATS[i], RGB_FORMATS[j]);
    }
  }
}

GST_END_TEST;


static GstBuffer *
run_scale_method_frame (const gchar * elem, const gchar * props,
    const gchar * in_caps_str, const gchar * out_caps_str)
{
  gchar *desc = g_strdup_printf ("cudaupload ! %s %s ! "
      "capsfilter caps=\"%s\" ! cudadownload", elem, props, out_caps_str);
  GstHarness *h = gst_harness_new_parse (desc);
  GstVideoInfo in_info;
  GstVideoFrame map;
  GstCaps *in_caps;
  GstBuffer *in_buf, *out_buf;

  g_free (desc);
  fail_unless (h != NULL);

  in_caps = gst_caps_from_string (in_caps_str);
  fail_unless (gst_video_info_from_caps (&in_info, in_caps));
  gst_harness_set_src_caps (h, in_caps);

  in_buf = gst_buffer_new_allocate (NULL, in_info.size, NULL);
  fail_unless (gst_video_frame_map (&map, &in_info, in_buf, GST_MAP_WRITE));
  for (guint p = 0; p < GST_VIDEO_FRAME_N_PLANES (&map); p++) {
    guint8 *d = GST_VIDEO_FRAME_PLANE_DATA (&map, p);
    gint s = GST_VIDEO_FRAME_PLANE_STRIDE (&map, p);
    gint wb = GST_VIDEO_FRAME_COMP_WIDTH (&map, p) *
        GST_VIDEO_FRAME_COMP_PSTRIDE (&map, p);
    gint hh = GST_VIDEO_FRAME_COMP_HEIGHT (&map, p);
    for (gint y = 0; y < hh; y++)
      for (gint x = 0; x < wb; x++)
        d[y * s + x] = (guint8) ((x * 29 + y * 43 + p * 71) % 256);
  }
  gst_video_frame_unmap (&map);

  out_buf = gst_harness_push_and_pull (h, in_buf);
  fail_unless (out_buf != NULL);
  gst_harness_teardown (h);
  return out_buf;
}

GST_START_TEST (test_scale_method_lanczos)
{
  const gchar *in_caps =
      "video/x-raw,format=NV12,width=128,height=72,pixel-aspect-ratio=1/1";
  const gchar *out_caps =
      "video/x-raw(memory:CUDAMemory),format=NV12,width=48,height=28,pixel-aspect-ratio=1/1";
  GstBuffer *b_bilin, *b_near, *b_lanczos_cs, *b_lanczos_s;
  GstMapInfo m_bilin, m_near, m_lcs, m_ls;

  b_bilin = run_scale_method_frame ("cudaconvertscale",
      "method=bilinear add-borders=false", in_caps, out_caps);
  b_near = run_scale_method_frame ("cudaconvertscale",
      "method=nearest-neighbour add-borders=false", in_caps, out_caps);
  b_lanczos_cs = run_scale_method_frame ("cudaconvertscale",
      "method=lanczos add-borders=false", in_caps, out_caps);
  b_lanczos_s = run_scale_method_frame ("cudascale",
      "method=lanczos add-borders=false", in_caps, out_caps);

  fail_unless (gst_buffer_map (b_bilin, &m_bilin, GST_MAP_READ));
  fail_unless (gst_buffer_map (b_near, &m_near, GST_MAP_READ));
  fail_unless (gst_buffer_map (b_lanczos_cs, &m_lcs, GST_MAP_READ));
  fail_unless (gst_buffer_map (b_lanczos_s, &m_ls, GST_MAP_READ));

  fail_unless_equals_int (m_lcs.size, m_ls.size);
  fail_unless (memcmp (m_lcs.data, m_ls.data, m_lcs.size) == 0);
  fail_unless (memcmp (m_lcs.data, m_bilin.data, m_lcs.size) != 0);
  fail_unless (memcmp (m_near.data, m_bilin.data, m_near.size) != 0);

  gst_buffer_unmap (b_lanczos_s, &m_ls);
  gst_buffer_unmap (b_lanczos_cs, &m_lcs);
  gst_buffer_unmap (b_near, &m_near);
  gst_buffer_unmap (b_bilin, &m_bilin);
  gst_buffer_unref (b_lanczos_s);
  gst_buffer_unref (b_lanczos_cs);
  gst_buffer_unref (b_near);
  gst_buffer_unref (b_bilin);
}

GST_END_TEST;

GST_START_TEST (test_lanczos_par_borders_and_rotation)
{
  /* 16:9 PAR=4/3 -> 16:9 PAR=1/1 with add-borders=true produces letterbox */
  GstBuffer *buf = run_scale_method_frame ("cudaconvertscale",
      "method=lanczos add-borders=true",
      "video/x-raw,format=NV12,width=128,height=72,pixel-aspect-ratio=4/3",
      "video/x-raw(memory:CUDAMemory),format=NV12,width=64,height=36,pixel-aspect-ratio=1/1");
  GstVideoInfo out_info;
  GstVideoFrame map;

  gst_video_info_set_format (&out_info, GST_VIDEO_FORMAT_NV12, 64, 36);
  fail_unless (gst_video_frame_map (&map, &out_info, buf, GST_MAP_READ));
  /* Top border row must be studio black (Y=16) */
  const guint8 *y_row0 = GST_VIDEO_FRAME_PLANE_DATA (&map, 0);
  for (gint x = 0; x < 64; x++)
    fail_unless_equals_int (y_row0[x], 16);
  gst_video_frame_unmap (&map);
  gst_buffer_unref (buf);

  /* Rotation 90r + Lanczos */
  buf = run_scale_method_frame ("cudaconvertscale",
      "method=lanczos add-borders=false video-direction=90r",
      "video/x-raw,format=NV12,width=128,height=72,pixel-aspect-ratio=1/1",
      "video/x-raw(memory:CUDAMemory),format=NV12,width=36,height=64,pixel-aspect-ratio=1/1");
  gst_buffer_unref (buf);
}

GST_END_TEST;


GST_START_TEST (test_scale_method_dynamic_playing)
{
  GstHarness *h = gst_harness_new_parse (
      "cudaupload ! cudaconvertscale name=cs method=bilinear add-borders=false ! "
      "capsfilter caps=\"video/x-raw(memory:CUDAMemory),format=NV12,width=48,height=28,pixel-aspect-ratio=1/1\" ! "
      "cudadownload");
  GstElement *cs;
  GstCaps *in_caps;
  GstVideoInfo in_info;
  GstBuffer *in_buf, *b1, *b2, *b3;
  GstMapInfo m1, m2, m3;
  GstVideoFrame map;

  fail_unless (h != NULL);
  cs = gst_bin_get_by_name (GST_BIN (h->element), "cs");
  fail_unless (cs != NULL);

  in_caps = gst_caps_from_string (
      "video/x-raw,format=NV12,width=128,height=72,pixel-aspect-ratio=1/1");
  fail_unless (gst_video_info_from_caps (&in_info, in_caps));
  gst_harness_set_src_caps (h, in_caps);

  in_buf = gst_buffer_new_allocate (NULL, in_info.size, NULL);
  fail_unless (gst_video_frame_map (&map, &in_info, in_buf, GST_MAP_WRITE));
  for (guint p = 0; p < GST_VIDEO_FRAME_N_PLANES (&map); p++) {
    guint8 *d = GST_VIDEO_FRAME_PLANE_DATA (&map, p);
    gint s = GST_VIDEO_FRAME_PLANE_STRIDE (&map, p);
    gint wb = GST_VIDEO_FRAME_COMP_WIDTH (&map, p) *
        GST_VIDEO_FRAME_COMP_PSTRIDE (&map, p);
    gint hh = GST_VIDEO_FRAME_COMP_HEIGHT (&map, p);
    for (gint y = 0; y < hh; y++)
      for (gint x = 0; x < wb; x++)
        d[y * s + x] = (guint8) ((x * 29 + y * 43 + p * 71) % 256);
  }
  gst_video_frame_unmap (&map);

  /* Frame 1: bilinear */
  b1 = gst_harness_push_and_pull (h, gst_buffer_ref (in_buf));
  fail_unless (b1 != NULL);

  /* Switch to lanczos in PLAYING */
  g_object_set (cs, "method", 2, NULL);
  b2 = gst_harness_push_and_pull (h, gst_buffer_ref (in_buf));
  fail_unless (b2 != NULL);

  /* Switch to nearest in PLAYING */
  g_object_set (cs, "method", 0, NULL);
  b3 = gst_harness_push_and_pull (h, in_buf);
  fail_unless (b3 != NULL);

  fail_unless (gst_buffer_map (b1, &m1, GST_MAP_READ));
  fail_unless (gst_buffer_map (b2, &m2, GST_MAP_READ));
  fail_unless (gst_buffer_map (b3, &m3, GST_MAP_READ));

  fail_unless (memcmp (m1.data, m2.data, m1.size) != 0);
  fail_unless (memcmp (m2.data, m3.data, m2.size) != 0);
  fail_unless (memcmp (m1.data, m3.data, m1.size) != 0);

  gst_buffer_unmap (b3, &m3);
  gst_buffer_unmap (b2, &m2);
  gst_buffer_unmap (b1, &m1);
  gst_buffer_unref (b3);
  gst_buffer_unref (b2);
  gst_buffer_unref (b1);
  gst_object_unref (cs);
  gst_harness_teardown (h);
}

GST_END_TEST;

static gboolean
check_cuda_convert_available (void)
{
  gboolean ret = TRUE;
  GstElement *upload;

  upload = gst_element_factory_make ("cudaconvertscale", NULL);
  if (!upload) {
    GST_WARNING ("cudaconvertscale is not available");
    return FALSE;
  }

  gst_object_unref (upload);

  return ret;
}

static Suite *
cudaconvertscale_suite (void)
{
  Suite *s;
  TCase *tc_chain;

  run_visual_test = g_getenv ("ENABLE_CUDA_VISUAL_TEST");

  s = suite_create ("cudaconvertscale");
  tc_chain = tcase_create ("general");

  suite_add_tcase (s, tc_chain);

  if (!check_cuda_convert_available ()) {
    gst_println ("Skip convertscale test since cannot open device");
    goto end;
  }

  tcase_add_test (tc_chain, test_scale_method_lanczos);
  tcase_add_test (tc_chain, test_lanczos_par_borders_and_rotation);
  tcase_add_test (tc_chain, test_scale_method_dynamic_playing);

  /* Only run test if explicitly enabled */
  if (g_getenv ("ENABLE_CUDA_CONVERSION_TEST")) {
    tcase_add_test (tc_chain, test_convert_yuv_yuv);
    tcase_add_test (tc_chain, test_convert_yuv_rgb);
    tcase_add_test (tc_chain, test_convert_rgb_yuv);
    tcase_add_test (tc_chain, test_convert_rgb_rgb);
  }

end:
  return s;
}

GST_CHECK_MAIN_NOFORK (cudaconvertscale);
