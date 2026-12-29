/* GStreamer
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

#include <gst/check/gstcheck.h>
#include <gst/check/gstharness.h>
#include <gst/codecparsers/gsth264bitwriter.h>
#include <gst/codecs/gsth264decoder.h>

typedef struct _TestH264Decoder
{
  GstH264Decoder parent;

  guint new_sequence_count;
  gint last_width;
  gint last_height;
  gint last_max_dpb_size;
} TestH264Decoder;

typedef struct _TestH264DecoderClass
{
  GstH264DecoderClass parent_class;
} TestH264DecoderClass;

static GType test_h264_decoder_get_type (void);
G_DEFINE_TYPE (TestH264Decoder, test_h264_decoder, GST_TYPE_H264_DECODER);

static GstStaticPadTemplate sink_template = GST_STATIC_PAD_TEMPLATE ("sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS ("video/x-h264, stream-format=byte-stream, alignment=au"));

static GstStaticPadTemplate src_template = GST_STATIC_PAD_TEMPLATE ("src",
    GST_PAD_SRC,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS ("video/x-raw"));

static GstFlowReturn
test_h264_decoder_new_sequence (GstH264Decoder * decoder,
    const GstH264SPS * sps, gint max_dpb_size)
{
  TestH264Decoder *self = (TestH264Decoder *) decoder;

  self->new_sequence_count++;
  self->last_width = sps->width;
  self->last_height = sps->height;
  self->last_max_dpb_size = max_dpb_size;

  return GST_FLOW_OK;
}

static GstFlowReturn
test_h264_decoder_decode_slice (GstH264Decoder * decoder,
    GstH264Picture * picture, GstH264Slice * slice, GArray * ref_pic_list0,
    GArray * ref_pic_list1)
{
  return GST_FLOW_OK;
}

static GstFlowReturn
test_h264_decoder_output_picture (GstH264Decoder * decoder,
    GstVideoCodecFrame * frame, GstH264Picture * picture)
{
  gst_h264_picture_unref (picture);
  return gst_video_decoder_drop_frame (GST_VIDEO_DECODER (decoder), frame);
}

static void
test_h264_decoder_class_init (TestH264DecoderClass * klass)
{
  GstElementClass *element_class = GST_ELEMENT_CLASS (klass);
  GstH264DecoderClass *h264decoder_class = GST_H264_DECODER_CLASS (klass);

  gst_element_class_add_static_pad_template (element_class, &sink_template);
  gst_element_class_add_static_pad_template (element_class, &src_template);

  h264decoder_class->new_sequence = test_h264_decoder_new_sequence;
  h264decoder_class->decode_slice = test_h264_decoder_decode_slice;
  h264decoder_class->output_picture = test_h264_decoder_output_picture;
}

static void
test_h264_decoder_init (TestH264Decoder * self)
{
}

static GstBuffer *
create_sps_buffer (const GstH264SPS * sps)
{
  guint8 data[128];
  guint size = sizeof (data);
  GstBuffer *buf;

  assert_equals_int (gst_h264_bit_writer_sps (sps, TRUE, data, &size),
      GST_H264_BIT_WRITER_OK);

  buf = gst_buffer_new_memdup (data, size);
  GST_BUFFER_PTS (buf) = 0;
  GST_BUFFER_DURATION (buf) = GST_SECOND / 30;
  return buf;
}

GST_START_TEST (test_h264_decoder_sps_dpb_and_dimensions)
{
  GstElement *element;
  TestH264Decoder *dec;
  GstHarness *h;
  GstH264SPS sps;
  GstFlowReturn ret;

  element = g_object_new (test_h264_decoder_get_type (), NULL);
  dec = (TestH264Decoder *) element;
  h = gst_harness_new_with_element (element, "sink", "src");
  gst_object_unref (element);

  gst_harness_set_src_caps_str (h,
      "video/x-h264, stream-format=byte-stream, alignment=au");

  /* Oversized SPS (40960x40960): rejected by parser, handled as a recoverable
   * stream error without invoking subclass new_sequence(). */
  memset (&sps, 0, sizeof (sps));
  sps.profile_idc = 66;
  sps.level_idc = 62;
  sps.chroma_format_idc = 1;
  sps.pic_width_in_mbs_minus1 = 2559;
  sps.pic_height_in_map_units_minus1 = 2559;
  sps.frame_mbs_only_flag = 1;
  ret = gst_harness_push (h, create_sps_buffer (&sps));
  assert_equals_int (ret, GST_FLOW_OK);
  assert_equals_int (dec->new_sequence_count, 0);

  /* 1920x1088 with level 3.0 (max_dpb_mbs = 8100 < 120 * 68 = 8160) and
   * num_ref_frames = 0: max_dpb_size must be clamped to at least 1, never 0. */
  sps.level_idc = 30;
  sps.pic_width_in_mbs_minus1 = 119;
  sps.pic_height_in_map_units_minus1 = 67;
  sps.num_ref_frames = 0;
  ret = gst_harness_push (h, create_sps_buffer (&sps));
  assert_equals_int (ret, GST_FLOW_OK);
  assert_equals_int (dec->new_sequence_count, 1);
  assert_equals_int (dec->last_width, 1920);
  assert_equals_int (dec->last_height, 1088);
  assert_equals_int (dec->last_max_dpb_size, 1);

  /* Huge num_ref_frames (0x80000000) must clamp to GST_H264_DPB_MAX_SIZE
   * rather than wrapping negative in signed gint arithmetic. */
  sps.level_idc = 40;
  sps.pic_width_in_mbs_minus1 = 3;
  sps.pic_height_in_map_units_minus1 = 3;
  sps.num_ref_frames = 0x80000000U;
  ret = gst_harness_push (h, create_sps_buffer (&sps));
  assert_equals_int (ret, GST_FLOW_OK);
  assert_equals_int (dec->new_sequence_count, 2);
  assert_equals_int (dec->last_max_dpb_size, GST_H264_DPB_MAX_SIZE);

  /* Huge VUI max_dec_frame_buffering (0x80000000) must likewise clamp to
   * GST_H264_DPB_MAX_SIZE rather than wrapping negative. */
  sps.pic_width_in_mbs_minus1 = 7;
  sps.pic_height_in_map_units_minus1 = 7;
  sps.num_ref_frames = 0;
  sps.vui_parameters_present_flag = 1;
  sps.vui_parameters.bitstream_restriction_flag = 1;
  sps.vui_parameters.max_dec_frame_buffering = 0x80000000U;
  ret = gst_harness_push (h, create_sps_buffer (&sps));
  assert_equals_int (ret, GST_FLOW_OK);
  assert_equals_int (dec->new_sequence_count, 3);
  assert_equals_int (dec->last_max_dpb_size, GST_H264_DPB_MAX_SIZE);

  gst_harness_teardown (h);
}

GST_END_TEST;

static Suite *
h264decoder_suite (void)
{
  Suite *s = suite_create ("H264 Decoder library");
  TCase *tc_chain = tcase_create ("general");

  suite_add_tcase (s, tc_chain);
  tcase_add_test (tc_chain, test_h264_decoder_sps_dpb_and_dimensions);

  return s;
}

GST_CHECK_MAIN (h264decoder);
