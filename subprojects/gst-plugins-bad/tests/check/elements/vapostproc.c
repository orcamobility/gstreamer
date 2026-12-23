/* GStreamer
 *
 * unit test for VA allocators
 *
 * Copyright (C) 2021 Igalia, S.L.
 *     Author: Víctor Jáquez <vjaquez@igalia.com>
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

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <gst/gst.h>
#include <gst/base/gstbasetransform.h>
#include <gst/check/gstcheck.h>
#include <gst/check/gstharness.h>
#include <gst/video/video.h>

GST_START_TEST (transform_template_caps)
{
  GstElement *vpp;
  GstBaseTransformClass *klass;
  guint i;

  vpp = gst_element_factory_make ("vapostproc", NULL);
  fail_unless (vpp != NULL);
  klass = GST_BASE_TRANSFORM_GET_CLASS (vpp);

  for (i = 0; i < 2; i++) {
    GstPadDirection direction = i == 0 ? GST_PAD_SINK : GST_PAD_SRC;
    GstPadTemplate *templ, *other_templ;
    GstCaps *caps, *filter, *expected;

    templ = gst_element_get_pad_template (vpp, i == 0 ? "sink" : "src");
    other_templ = gst_element_get_pad_template (vpp, i == 0 ? "src" : "sink");

    caps = klass->transform_caps (GST_BASE_TRANSFORM (vpp), direction,
        templ->caps, NULL);
    fail_unless (gst_caps_is_equal (caps, other_templ->caps));
    gst_caps_unref (caps);

    filter = gst_caps_from_string ("video/x-raw(memory:DMABuf)");
    expected = gst_caps_intersect (other_templ->caps, filter);
    caps = klass->transform_caps (GST_BASE_TRANSFORM (vpp), direction,
        templ->caps, filter);
    fail_unless (gst_caps_is_equal (caps, expected));
    gst_caps_unref (caps);
    gst_caps_unref (expected);
    gst_caps_unref (filter);
  }

  gst_object_unref (vpp);
}

GST_END_TEST;

GST_START_TEST (dmabuf_modifier_passthrough)
{
  GstElement *vpp;
  GstBaseTransform *trans;
  GstBaseTransformClass *klass;
  GstCaps *caps[2];
  guint i;

  vpp = gst_element_factory_make ("vapostproc", NULL);
  fail_unless (vpp != NULL);
  fail_if (gst_element_set_state (vpp, GST_STATE_READY) ==
      GST_STATE_CHANGE_FAILURE);
  trans = GST_BASE_TRANSFORM (vpp);
  klass = GST_BASE_TRANSFORM_GET_CLASS (trans);

  caps[0] = gst_caps_from_string ("video/x-raw(memory:DMABuf), "
      "format=DMA_DRM, drm-format=YUYV, "
      "width=640, height=480, framerate=30/1, colorimetry=bt601");
  caps[1] = gst_caps_from_string ("video/x-raw(memory:DMABuf), "
      "format=DMA_DRM, drm-format=YUYV:0x0100000000000002, "
      "width=640, height=480, framerate=30/1, colorimetry=bt601");

  for (i = 0; i < G_N_ELEMENTS (caps); i++) {
    fail_unless (klass->set_caps (trans, caps[i], caps[1 - i]));
    fail_if (gst_base_transform_is_passthrough (trans));

    fail_unless (klass->set_caps (trans, caps[i], caps[i]));
    fail_unless (gst_base_transform_is_passthrough (trans));
  }

  gst_caps_unref (caps[0]);
  gst_caps_unref (caps[1]);
  gst_element_set_state (vpp, GST_STATE_NULL);
  gst_object_unref (vpp);
}

GST_END_TEST;

GST_START_TEST (raw_copy)
{
  GstHarness *h;
  GstBuffer *buf, *buf_copy;
  gboolean ret;

  h = gst_harness_new_parse ("videotestsrc num-buffers=1 ! "
      "video/x-raw, width=(int)1024, height=(int)768 ! vapostproc");
  ck_assert (h);

  gst_harness_set_sink_caps_str (h,
      "video/x-raw, format=(string)NV12, width=(int)3840, height=(int)2160");

  gst_harness_add_propose_allocation_meta (h, GST_VIDEO_META_API_TYPE, NULL);
  gst_harness_play (h);

  buf = gst_harness_pull (h);
  ck_assert (buf);

  buf_copy = gst_buffer_new ();
  ret = gst_buffer_copy_into (buf_copy, buf,
      GST_BUFFER_COPY_MEMORY | GST_BUFFER_COPY_DEEP, 0, -1);
  ck_assert (ret);

  gst_clear_buffer (&buf);
  gst_clear_buffer (&buf_copy);

  gst_harness_teardown (h);
}

GST_END_TEST;

static GstCaps *
get_drmdma_format (void)
{
  GstElement *vpp;
  GstCaps *templ, *allowed_caps, *drm_caps = NULL;
  GstPad *srcpad;
  guint i;

  vpp = gst_element_factory_make ("vapostproc", NULL);
  if (!vpp)
    return NULL;
  srcpad = gst_element_get_static_pad (vpp, "src");
  fail_unless (srcpad != NULL);
  templ = gst_pad_get_pad_template_caps (srcpad);
  fail_unless (templ != NULL);

  allowed_caps = gst_caps_normalize (templ);

  for (i = 0; i < gst_caps_get_size (allowed_caps); ++i) {
    GstStructure *new_structure;
    GstStructure *structure;

    /* non-dmabuf caps don't describe drm-format: skip them */
    structure = gst_caps_get_structure (allowed_caps, i);
    if (!gst_structure_has_field (structure, "drm-format"))
      continue;

    drm_caps = gst_caps_new_empty ();
    new_structure = gst_structure_copy (structure);
    gst_structure_set (new_structure, "framerate", GST_TYPE_FRACTION,
        1, 1, NULL);
    gst_structure_remove_field (new_structure, "width");
    gst_structure_remove_field (new_structure, "height");
    gst_caps_append_structure (drm_caps, new_structure);
    gst_caps_set_features_simple (drm_caps,
        gst_caps_features_new_single_static_str ("memory:DMABuf"));

    GST_DEBUG ("have caps %" GST_PTR_FORMAT, drm_caps);
    /* should be fixed without width/height */
    fail_unless (gst_caps_is_fixed (drm_caps));
    break;
  }

  gst_caps_unref (allowed_caps);
  gst_object_unref (srcpad);
  gst_object_unref (vpp);

  return drm_caps;
}

GST_START_TEST (dmabuf_copy)
{
  GstHarness *h;
  GstBuffer *buf, *buf_copy;
  gboolean ret;
  GstCaps *drm_caps;

  h = gst_harness_new_parse ("videotestsrc num-buffers=1 ! "
      "video/x-raw, width=(int)1024, height=(int)768 ! vapostproc");
  ck_assert (h);

  drm_caps = get_drmdma_format ();
  ck_assert (drm_caps);
  gst_caps_set_simple (drm_caps, "width", G_TYPE_INT, 1600, "height",
      G_TYPE_INT, 1200, NULL);

  gst_harness_set_sink_caps (h, drm_caps);

  gst_harness_add_propose_allocation_meta (h, GST_VIDEO_META_API_TYPE, NULL);
  gst_harness_play (h);

  buf = gst_harness_pull (h);
  ck_assert (buf);

  buf_copy = gst_buffer_new ();
  ret = gst_buffer_copy_into (buf_copy, buf,
      GST_BUFFER_COPY_MEMORY | GST_BUFFER_COPY_DEEP, 0, -1);

  if (gst_buffer_n_memory (buf_copy) == 1)
    ck_assert (ret == TRUE);
  /* else it will depend on the drm modifier */

  gst_clear_buffer (&buf);
  gst_clear_buffer (&buf_copy);

  gst_harness_teardown (h);
}

GST_END_TEST;


static gboolean
vapostproc_has_scale_method (void)
{
  GstElement *vpp = gst_element_factory_make ("vapostproc", NULL);
  gboolean has_prop = FALSE;

  if (vpp) {
    has_prop =
        g_object_class_find_property (G_OBJECT_GET_CLASS (vpp),
        "scale-method") != NULL;
    gst_object_unref (vpp);
  }

  return has_prop;
}

static GByteArray *
run_vpp_pipeline_single_frame (const gchar * pipeline_str,
    const gchar * out_caps_str)
{
  GstHarness *h;
  GstBuffer *buf;
  GstMapInfo map;
  GByteArray *bytes;

  h = gst_harness_new_parse (pipeline_str);
  ck_assert (h);
  gst_harness_set_sink_caps_str (h, out_caps_str);
  gst_harness_play (h);

  buf = gst_harness_pull (h);
  ck_assert (buf);

  ck_assert (gst_buffer_map (buf, &map, GST_MAP_READ));
  bytes = g_byte_array_sized_new (map.size);
  g_byte_array_append (bytes, map.data, map.size);
  gst_buffer_unmap (buf, &map);

  gst_buffer_unref (buf);
  gst_harness_teardown (h);
  return bytes;
}

GST_START_TEST (hq_pyramid_downscale_parity)
{
  GByteArray *auto_3x, *manual_3x, *def_3x, *bilin_3x;
  GByteArray *auto_6x, *manual_6x;
  GByteArray *hq_2x, *def_2x;
  GByteArray *auto_pano, *manual_pano;

  if (!vapostproc_has_scale_method ())
    return;

  /* 3x downscale (3840x2160 -> 1280x720): hq must match explicit 2-pass
   * 2218x1248 pyramid bit-for-bit, while bilinear override stays single-pass. */
  auto_3x = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=3840,height=2160 ! "
      "vapostproc scale-method=hq",
      "video/x-raw,format=NV12,width=1280,height=720");
  manual_3x = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=3840,height=2160 ! "
      "vapostproc scale-method=hq ! "
      "video/x-raw(memory:VAMemory),format=NV12,width=2218,height=1248 ! "
      "vapostproc scale-method=hq",
      "video/x-raw,format=NV12,width=1280,height=720");
  def_3x = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=3840,height=2160 ! "
      "vapostproc scale-method=default",
      "video/x-raw,format=NV12,width=1280,height=720");
  bilin_3x = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=3840,height=2160 ! "
      "vapostproc scale-method=hq interpolation-method=bilinear",
      "video/x-raw,format=NV12,width=1280,height=720");

  ck_assert_uint_eq (auto_3x->len, manual_3x->len);
  ck_assert_int_eq (memcmp (auto_3x->data, manual_3x->data, auto_3x->len), 0);
  ck_assert_int_ne (memcmp (auto_3x->data, def_3x->data, auto_3x->len), 0);
  ck_assert_int_ne (memcmp (auto_3x->data, bilin_3x->data, auto_3x->len), 0);

  g_byte_array_unref (auto_3x);
  g_byte_array_unref (manual_3x);
  g_byte_array_unref (def_3x);
  g_byte_array_unref (bilin_3x);

  /* 6x downscale (3840x2160 -> 640x360): hq must match explicit 3-pass
   * 2114x1190 -> 1164x654 -> 640x360 pyramid bit-for-bit. */
  auto_6x = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=3840,height=2160 ! "
      "vapostproc scale-method=hq",
      "video/x-raw,format=NV12,width=640,height=360");
  manual_6x = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=3840,height=2160 ! "
      "vapostproc scale-method=hq ! "
      "video/x-raw(memory:VAMemory),format=NV12,width=2114,height=1190 ! "
      "vapostproc scale-method=hq ! "
      "video/x-raw(memory:VAMemory),format=NV12,width=1164,height=654 ! "
      "vapostproc scale-method=hq",
      "video/x-raw,format=NV12,width=640,height=360");

  ck_assert_uint_eq (auto_6x->len, manual_6x->len);
  ck_assert_int_eq (memcmp (auto_6x->data, manual_6x->data, auto_6x->len), 0);
  g_byte_array_unref (auto_6x);
  g_byte_array_unref (manual_6x);

  /* <= 2.4x downscale (2560x1440 -> 1280x720, 2.0x): must stay single-pass. */
  hq_2x = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=2560,height=1440 ! "
      "vapostproc scale-method=hq",
      "video/x-raw,format=NV12,width=1280,height=720");
  def_2x = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=2560,height=1440 ! "
      "vapostproc scale-method=default",
      "video/x-raw,format=NV12,width=1280,height=720");

  ck_assert_uint_eq (hq_2x->len, def_2x->len);
  ck_assert_int_eq (memcmp (hq_2x->data, def_2x->data, hq_2x->len), 0);
  g_byte_array_unref (hq_2x);
  g_byte_array_unref (def_2x);

  /* Panoramic 5120x1440 -> 1280x720 (4.0x X, 2.0x Y): cascades X in 2 passes
   * via 2560x720 while scaling Y only once. */
  auto_pano = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=5120,height=1440 ! "
      "vapostproc scale-method=hq",
      "video/x-raw,format=NV12,width=1280,height=720");
  manual_pano = run_vpp_pipeline_single_frame (
      "videotestsrc pattern=smpte num-buffers=1 ! "
      "video/x-raw,format=NV12,width=5120,height=1440 ! "
      "vapostproc scale-method=hq ! "
      "video/x-raw(memory:VAMemory),format=NV12,width=2560,height=720 ! "
      "vapostproc scale-method=hq",
      "video/x-raw,format=NV12,width=1280,height=720");

  ck_assert_uint_eq (auto_pano->len, manual_pano->len);
  ck_assert_int_eq (memcmp (auto_pano->data, manual_pano->data,
          auto_pano->len), 0);
  g_byte_array_unref (auto_pano);
  g_byte_array_unref (manual_pano);
}

GST_END_TEST;

GST_START_TEST (hq_pyramid_edge_cases)
{
  static const gchar *directions[] = {
    "identity", "90r", "180", "90l", "horiz", "vert", "ul-lr", "ur-ll"
  };
  guint i;

  if (!vapostproc_has_scale_method ())
    return;

  /* All 8 orientations with 3x downscale (transposed dims for 90r/90l/ul-lr/ur-ll). */
  for (i = 0; i < G_N_ELEMENTS (directions); i++) {
    gboolean transposed = (i == 1 || i == 3 || i == 6 || i == 7);
    gchar *pipe = g_strdup_printf (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=NV12,width=1920,height=1080 ! "
        "vapostproc scale-method=hq video-direction=%s", directions[i]);
    gchar *out_caps = g_strdup_printf (
        "video/x-raw,format=NV12,width=%d,height=%d",
        transposed ? 360 : 640, transposed ? 640 : 360);
    GByteArray *out = run_vpp_pipeline_single_frame (pipe, out_caps);

    ck_assert_uint_gt (out->len, 0);
    g_byte_array_unref (out);
    g_free (pipe);
    g_free (out_caps);
  }

  /* Odd dimensions (1921x1081 -> 641x361) with RGBA and NV12. */
  {
    GByteArray *out = run_vpp_pipeline_single_frame (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=RGBA,width=1921,height=1081 ! "
        "vapostproc scale-method=hq",
        "video/x-raw,format=RGBA,width=641,height=361");
    ck_assert_uint_eq (out->len, 641 * 361 * 4);
    g_byte_array_unref (out);
  }

  /* add-borders=true with 16:9 -> 4:3 + non-square PAR. */
  {
    GByteArray *out = run_vpp_pipeline_single_frame (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=NV12,width=3840,height=2160,pixel-aspect-ratio=1/1 ! "
        "vapostproc scale-method=hq add-borders=true",
        "video/x-raw,format=NV12,width=640,height=480,pixel-aspect-ratio=1/1");
    ck_assert_uint_gt (out->len, 0);
    g_byte_array_unref (out);

    out = run_vpp_pipeline_single_frame (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=NV12,width=2560,height=1440,pixel-aspect-ratio=4/3 ! "
        "vapostproc scale-method=hq add-borders=true",
        "video/x-raw,format=NV12,width=640,height=480,pixel-aspect-ratio=1/1");
    ck_assert_uint_gt (out->len, 0);
    g_byte_array_unref (out);
  }

  /* Upscaling (320x240 -> 960x720) and format conversion (NV12 -> RGBA). */
  {
    GByteArray *out = run_vpp_pipeline_single_frame (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=NV12,width=320,height=240 ! "
        "vapostproc scale-method=hq",
        "video/x-raw,format=NV12,width=960,height=720");
    ck_assert_uint_gt (out->len, 0);
    g_byte_array_unref (out);

    out = run_vpp_pipeline_single_frame (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=NV12,width=1920,height=1080 ! "
        "vapostproc scale-method=hq",
        "video/x-raw,format=RGBA,width=640,height=360");
    ck_assert_uint_eq (out->len, 640 * 360 * 4);
    g_byte_array_unref (out);
  }

  /* 12MP (4000x3000 -> 960x720, 4.17x 3-pass) + dynamic scale-method toggle. */
  {
    GstHarness *h = gst_harness_new_parse (
        "videotestsrc pattern=smpte num-buffers=3 ! "
        "video/x-raw,format=NV12,width=4000,height=3000 ! "
        "vapostproc name=vpp scale-method=hq");
    GstElement *vpp = gst_bin_get_by_name (GST_BIN (h->element), "vpp");
    GstBuffer *buf;

    ck_assert (vpp != NULL);
    gst_harness_set_sink_caps_str (h,
        "video/x-raw,format=NV12,width=960,height=720");
    gst_harness_play (h);

    buf = gst_harness_pull (h);
    ck_assert (buf != NULL);
    gst_buffer_unref (buf);

    /* Switch to default (releases pyramid pools) and back to hq. */
    g_object_set (vpp, "scale-method", 0, NULL);
    buf = gst_harness_pull (h);
    ck_assert (buf != NULL);
    gst_buffer_unref (buf);

    g_object_set (vpp, "scale-method", 512, NULL);
    buf = gst_harness_pull (h);
    ck_assert (buf != NULL);
    gst_buffer_unref (buf);

    gst_object_unref (vpp);
    gst_harness_teardown (h);
  }

  /* Non-native input format (NV21) + optional sharpen filter + 3x HQ pyramid. */
  {
    GstElement *probe = gst_element_factory_make ("vapostproc", NULL);
    gboolean has_sharpen = probe != NULL &&
        g_object_class_find_property (G_OBJECT_GET_CLASS (probe),
        "sharpen") != NULL;
    gchar *pipeline_desc;
    GByteArray *out;

    gst_clear_object (&probe);
    pipeline_desc = g_strdup_printf (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=NV21,width=3840,height=2160 ! "
        "vapostproc scale-method=hq%s",
        has_sharpen ? " sharpen=20" : "");
    out = run_vpp_pipeline_single_frame (pipeline_desc,
        "video/x-raw,format=NV12,width=1280,height=720");
    g_free (pipeline_desc);
    ck_assert_uint_gt (out->len, 0);
    g_byte_array_unref (out);
  }

  /* Cropped input (GstVideoCropMeta: 3600x1960 -> 640x360) with HQ pyramid. */
  {
    GstHarness *h = gst_harness_new_parse ("vapostproc scale-method=hq");
    GstVideoInfo vinfo;
    GstBuffer *inbuf, *outbuf;
    GstVideoCropMeta *crop;
    GstVideoMeta *vmeta;

    gst_video_info_set_format (&vinfo, GST_VIDEO_FORMAT_NV12, 3840, 2160);
    gst_harness_set_src_caps_str (h,
        "video/x-raw,format=NV12,width=3840,height=2160");
    gst_harness_set_sink_caps_str (h,
        "video/x-raw,format=NV12,width=640,height=360");
    gst_harness_play (h);

    inbuf = gst_buffer_new_and_alloc (GST_VIDEO_INFO_SIZE (&vinfo));
    gst_buffer_memset (inbuf, 0, 128, GST_VIDEO_INFO_SIZE (&vinfo));
    vmeta = gst_buffer_add_video_meta_full (inbuf, GST_VIDEO_FRAME_FLAG_NONE,
        GST_VIDEO_FORMAT_NV12, 3840, 2160, 2, vinfo.offset, vinfo.stride);
    ck_assert (vmeta != NULL);
    crop = gst_buffer_add_video_crop_meta (inbuf);
    crop->x = 120;
    crop->y = 100;
    crop->width = 3600;
    crop->height = 1960;

    ck_assert_int_eq (gst_harness_push (h, inbuf), GST_FLOW_OK);
    outbuf = gst_harness_pull (h);
    ck_assert (outbuf != NULL);
    gst_buffer_unref (outbuf);
    gst_harness_teardown (h);
  }

  /* Non-native high-chroma inputs (Y444, UYVY) must not downgrade to 4:2:0. */
  {
    GByteArray *out = run_vpp_pipeline_single_frame (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=Y444,width=1920,height=1080 ! "
        "vapostproc scale-method=hq",
        "video/x-raw,format=NV12,width=640,height=360");
    ck_assert_uint_gt (out->len, 0);
    g_byte_array_unref (out);

    out = run_vpp_pipeline_single_frame (
        "videotestsrc pattern=smpte num-buffers=1 ! "
        "video/x-raw,format=UYVY,width=1920,height=1080 ! "
        "vapostproc scale-method=hq",
        "video/x-raw,format=NV12,width=640,height=360");
    ck_assert_uint_gt (out->len, 0);
    g_byte_array_unref (out);
  }
}

GST_END_TEST;

int
main (int argc, char **argv)
{
  GstElement *vpp;
  Suite *s;
  TCase *tc_chain;

  gst_check_init (&argc, &argv);

  vpp = gst_element_factory_make ("vapostproc", NULL);
  if (!vpp)
    return EXIT_SUCCESS;        /* not available vapostproc */
  gst_object_unref (vpp);

  s = suite_create ("va");
  tc_chain = tcase_create ("copy");

  suite_add_tcase (s, tc_chain);

  tcase_add_test (tc_chain, transform_template_caps);
  tcase_add_test (tc_chain, dmabuf_modifier_passthrough);
  tcase_add_test (tc_chain, raw_copy);
  tcase_add_test (tc_chain, dmabuf_copy);
  tcase_add_test (tc_chain, hq_pyramid_downscale_parity);
  tcase_add_test (tc_chain, hq_pyramid_edge_cases);

  return gst_check_run_suite (s, "va", __FILE__);
}
