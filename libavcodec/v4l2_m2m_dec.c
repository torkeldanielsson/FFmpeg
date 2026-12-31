/*
 * V4L2 mem2mem decoders
 *
 * Copyright (C) 2017 Alexis Ballier <aballier@gentoo.org>
 * Copyright (C) 2017 Jorge Ramirez <jorge.ramirez-ortiz@linaro.org>
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include "libavutil/intreadwrite.h"
#include "libavutil/pixfmt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/opt.h"
#include "libavcodec/avcodec.h"
#include "codec_internal.h"
#include "libavcodec/decode.h"

#include "v4l2_context.h"
#include "v4l2_m2m.h"
#include "v4l2_fmt.h"

static int v4l2_try_start(AVCodecContext *avctx)
{
    V4L2m2mContext *s = ((V4L2m2mPriv*)avctx->priv_data)->context;
    V4L2Context *const capture = &s->capture;
    V4L2Context *const output = &s->output;
    struct v4l2_selection selection = { 0 };
    int ret;

    /* 1. start the output process */
    if (!output->streamon) {
        ret = ff_v4l2_context_set_status(output, VIDIOC_STREAMON);
        if (ret < 0) {
            av_log(avctx, AV_LOG_DEBUG, "VIDIOC_STREAMON on output context\n");
            return ret;
        }
    }

    if (capture->streamon)
        return 0;

    /* 2. get the capture format */
    capture->format.type = capture->type;
    ret = ioctl(s->fd, VIDIOC_G_FMT, &capture->format);
    if (ret) {
        av_log(avctx, AV_LOG_WARNING, "VIDIOC_G_FMT ioctl\n");
        return ret;
    }

    /* 2.1 update the AVCodecContext */
    avctx->pix_fmt = ff_v4l2_format_v4l2_to_avfmt(capture->format.fmt.pix_mp.pixelformat, AV_CODEC_ID_RAWVIDEO);
    capture->av_pix_fmt = avctx->pix_fmt;

    /* 3. set the crop parameters */
    selection.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    selection.r.height = avctx->coded_height;
    selection.r.width = avctx->coded_width;
    ret = ioctl(s->fd, VIDIOC_S_SELECTION, &selection);
    if (!ret) {
        ret = ioctl(s->fd, VIDIOC_G_SELECTION, &selection);
        if (ret) {
            av_log(avctx, AV_LOG_WARNING, "VIDIOC_G_SELECTION ioctl\n");
        } else {
            av_log(avctx, AV_LOG_DEBUG, "crop output %dx%d\n", selection.r.width, selection.r.height);
            /* update the size of the resulting frame */
            capture->height = selection.r.height;
            capture->width  = selection.r.width;
        }
    } else if (avctx->codec_id == AV_CODEC_ID_MJPEG) {
        /* The image size is in the packet: ask for it, not for the padded size. */
        selection.target = V4L2_SEL_TGT_COMPOSE;
        if (!ioctl(s->fd, VIDIOC_G_SELECTION, &selection)) {
            capture->height = selection.r.height;
            capture->width  = selection.r.width;
        }
    }

    /* 4. init the capture context now that we have the capture format */
    if (!capture->buffers) {
        ret = ff_v4l2_context_init(capture);
        if (ret) {
            av_log(avctx, AV_LOG_ERROR, "can't request capture buffers\n");
            return AVERROR(ENOMEM);
        }
    }

    /* 5. start the capture process */
    ret = ff_v4l2_context_set_status(capture, VIDIOC_STREAMON);
    if (ret) {
        av_log(avctx, AV_LOG_DEBUG, "VIDIOC_STREAMON, on capture context\n");
        return ret;
    }

    return 0;
}

static int v4l2_prepare_decoder(V4L2m2mContext *s)
{
    struct v4l2_event_subscription sub;
    V4L2Context *output = &s->output;
    int ret;

    /**
     * requirements
     */
    memset(&sub, 0, sizeof(sub));
    sub.type = V4L2_EVENT_SOURCE_CHANGE;
    ret = ioctl(s->fd, VIDIOC_SUBSCRIBE_EVENT, &sub);
    if ( ret < 0) {
        if (output->height == 0 || output->width == 0) {
            av_log(s->avctx, AV_LOG_ERROR,
                "the v4l2 driver does not support VIDIOC_SUBSCRIBE_EVENT\n"
                "you must provide codec_height and codec_width on input\n");
            return ret;
        }
    }

    /*
     * JPEG drivers mark the last buffer. The event can arrive just before it,
     * and would then end the stream one image early.
     */
    if (s->avctx->codec_id == AV_CODEC_ID_MJPEG)
        return 0;

    memset(&sub, 0, sizeof(sub));
    sub.type = V4L2_EVENT_EOS;
    ret = ioctl(s->fd, VIDIOC_SUBSCRIBE_EVENT, &sub);
    if (ret < 0)
        av_log(s->avctx, AV_LOG_WARNING,
               "the v4l2 driver does not support end of stream VIDIOC_SUBSCRIBE_EVENT\n");

    return 0;
}

/* Wait for a frame; before the end, report the images the driver refused. */
static int v4l2_wait_frame(V4L2m2mContext *s, AVFrame *frame)
{
    int ret = ff_v4l2_context_dequeue_frame(&s->capture, frame, -1);

    if (ret == AVERROR_EOF && s->refused) {
        s->refused--;
        return AVERROR_INVALIDDATA;
    }

    return ret;
}

/* Read the size, components and sampling factors of a JPEG image. */
static int v4l2_mjpeg_read_sof(const AVPacket *pkt, uint8_t sof[15])
{
    const uint8_t *p, *end;

    if (!pkt->data || pkt->size < 4 || pkt->data[0] != 0xff || pkt->data[1] != 0xd8)
        return 0;

    p = pkt->data + 2;
    end = pkt->data + pkt->size;

    while (p < end && *p == 0xff) {
        uint8_t marker;
        int len;

        while (p < end && *p == 0xff)
            p++;
        if (p >= end)
            break;
        marker = *p++;
        if ((marker >= 0xd0 && marker <= 0xd8) || marker == 0x01)
            continue;
        if (marker == 0x00 || marker == 0xd9 || marker == 0xda)
            break;
        if (end - p < 2)
            break;
        len = AV_RB16(p);
        if (len < 2 || len > end - p)
            break;
        if (marker >= 0xc0 && marker <= 0xcf &&
            marker != 0xc4 && marker != 0xc8 && marker != 0xcc) {
            if (len < 8)
                break;
            memset(sof, 0, 15);
            memcpy(sof, p + 2, FFMIN(len - 2, 15));
            return 1;
        }
        p += len;
    }

    return 0;
}

static av_cold int v4l2_decode_init(AVCodecContext *avctx);

/*
 * JPEG images are independent, and each can have another size. The driver
 * needs new buffers for that. Open a new context instead of replacing the
 * buffers in this one: frames that are still in use keep the old one.
 */
static int v4l2_mjpeg_restart(AVCodecContext *avctx, const uint8_t sof[15])
{
    V4L2m2mPriv *priv = avctx->priv_data;
    AVPacket pkt;
    int ret;

    av_packet_move_ref(&pkt, &priv->context->buf_pkt);
    ff_v4l2_m2m_codec_end(priv);

    /* only a hint for the buffer size: the driver refuses what it can't decode */
    ff_set_dimensions(avctx, AV_RB16(sof + 3), AV_RB16(sof + 1));
    ret = v4l2_decode_init(avctx);
    if (ret < 0) {
        av_packet_unref(&pkt);
        ff_v4l2_m2m_codec_end(priv);
        return ret;
    }

    av_packet_move_ref(&priv->context->buf_pkt, &pkt);
    return 0;
}

static int v4l2_receive_frame(AVCodecContext *avctx, AVFrame *frame)
{
    V4L2m2mContext *s = ((V4L2m2mPriv*)avctx->priv_data)->context;
    V4L2Context *capture;
    V4L2Context *output;
    int ret;

    /* a restart failed */
    if (!s || s->fd < 0)
        return AVERROR_EXTERNAL;

    capture = &s->capture;
    output = &s->output;

    if (s->refused) {
        s->refused--;
        return AVERROR_INVALIDDATA;
    }

    if (!s->buf_pkt.size) {
        ret = ff_decode_get_packet(avctx, &s->buf_pkt);
        if (ret < 0) {
            if (ret == AVERROR(EAGAIN))
                return ff_v4l2_context_dequeue_frame(capture, frame, 0);
            else if (ret != AVERROR_EOF)
                return ret;
        }
    }

    if (avctx->codec_id == AV_CODEC_ID_MJPEG && s->buf_pkt.size) {
        uint8_t sof[15];

        if (v4l2_mjpeg_read_sof(&s->buf_pkt, sof) && memcmp(sof, s->jpeg_sof, sizeof(sof))) {
            if (output->streamon) {
                if (capture->streamon) {
                    AVPacket stop = { 0 };

                    /* hand out the images before this one first */
                    if (!s->draining)
                        ff_v4l2_context_enqueue_packet(output, &stop);
                    ret = v4l2_wait_frame(s, frame);
                    if (ret == AVERROR(EAGAIN) && capture->streamon)
                        ret = v4l2_wait_frame(s, frame);
                    if (ret != AVERROR_EOF && ret != AVERROR(EAGAIN))
                        return ret;
                }
                ret = v4l2_mjpeg_restart(avctx, sof);
                if (ret < 0)
                    return ret;
                return v4l2_receive_frame(avctx, frame);
            }
            memcpy(s->jpeg_sof, sof, sizeof(sof));
        }
    }

    if (s->draining)
        goto dequeue;

    ret = ff_v4l2_context_enqueue_packet(output, &s->buf_pkt);
    if (ret < 0 && ret != AVERROR(EAGAIN))
        goto fail;

    /* if EAGAIN don't unref packet and try to enqueue in the next iteration */
    if (ret != AVERROR(EAGAIN))
        av_packet_unref(&s->buf_pkt);

    if (!s->draining) {
        ret = v4l2_try_start(avctx);
        if (ret) {
            /* can't recover */
            if (ret != AVERROR(ENOMEM))
                ret = 0;
            goto fail;
        }
    }

dequeue:
    return v4l2_wait_frame(s, frame);
fail:
    av_packet_unref(&s->buf_pkt);
    return ret;
}

/*
 * ProRes carries 10-bit 4:2:2 or 12-bit 4:4:4 samples. Ask for a 16-bit
 * capture format with the stream's chroma layout so no precision is lost; the
 * demuxer's pixel format (or the first frame) tells the layout.
 */
static enum AVPixelFormat v4l2_prores_capture_format(enum AVPixelFormat stream_fmt)
{
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(stream_fmt);

    if (desc && !desc->log2_chroma_w && !desc->log2_chroma_h)
        return AV_PIX_FMT_P416LE;
    return AV_PIX_FMT_P216LE;
}

static av_cold int v4l2_decode_init(AVCodecContext *avctx)
{
    V4L2Context *capture, *output;
    V4L2m2mContext *s;
    V4L2m2mPriv *priv = avctx->priv_data;
    int ret;

    ret = ff_v4l2_m2m_create_context(priv, &s);
    if (ret < 0)
        return ret;

    capture = &s->capture;
    output = &s->output;

    /* if these dimensions are invalid (ie, 0 or too small) an event will be raised
     * by the v4l2 driver; this event will trigger a full pipeline reconfig and
     * the proper values will be retrieved from the kernel driver.
     */
    output->height = capture->height = avctx->coded_height;
    output->width = capture->width = avctx->coded_width;

    output->av_codec_id = avctx->codec_id;
    output->av_pix_fmt  = AV_PIX_FMT_NONE;

    capture->av_codec_id = AV_CODEC_ID_RAWVIDEO;
    capture->av_pix_fmt = avctx->pix_fmt;
    if (avctx->codec_id == AV_CODEC_ID_PRORES)
        capture->av_pix_fmt = v4l2_prores_capture_format(avctx->pix_fmt);

    s->avctx = avctx;
    ret = ff_v4l2_m2m_codec_init(priv);
    if (ret) {
        av_log(avctx, AV_LOG_ERROR, "can't configure decoder\n");
        return ret;
    }

    return v4l2_prepare_decoder(s);
}

static av_cold int v4l2_decode_close(AVCodecContext *avctx)
{
    return ff_v4l2_m2m_codec_end(avctx->priv_data);
}

#define OFFSET(x) offsetof(V4L2m2mPriv, x)
#define FLAGS AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM

static const AVOption options[] = {
    V4L_M2M_DEFAULT_OPTS,
    { "num_capture_buffers", "Number of buffers in the capture context",
        OFFSET(num_capture_buffers), AV_OPT_TYPE_INT, {.i64 = 20}, 2, INT_MAX, FLAGS },
    { NULL},
};

#define M2MDEC_CLASS(NAME) \
    static const AVClass v4l2_m2m_ ## NAME ## _dec_class = { \
        .class_name = #NAME "_v4l2m2m_decoder", \
        .item_name  = av_default_item_name, \
        .option     = options, \
        .version    = LIBAVUTIL_VERSION_INT, \
    };

#define M2MDEC(NAME, LONGNAME, CODEC, bsf_name) \
    M2MDEC_CLASS(NAME) \
    const FFCodec ff_ ## NAME ## _v4l2m2m_decoder = { \
        .p.name         = #NAME "_v4l2m2m" , \
        CODEC_LONG_NAME("V4L2 mem2mem " LONGNAME " decoder wrapper"), \
        .p.type         = AVMEDIA_TYPE_VIDEO, \
        .p.id           = CODEC , \
        .priv_data_size = sizeof(V4L2m2mPriv), \
        .p.priv_class   = &v4l2_m2m_ ## NAME ## _dec_class, \
        .init           = v4l2_decode_init, \
        FF_CODEC_RECEIVE_FRAME_CB(v4l2_receive_frame), \
        .close          = v4l2_decode_close, \
        .bsfs           = bsf_name, \
        .p.capabilities = AV_CODEC_CAP_HARDWARE | AV_CODEC_CAP_DELAY | AV_CODEC_CAP_AVOID_PROBING, \
        .caps_internal  = FF_CODEC_CAP_NOT_INIT_THREADSAFE | \
                          FF_CODEC_CAP_INIT_CLEANUP, \
        .p.wrapper_name = "v4l2m2m", \
    }

M2MDEC(h264,  "H.264", AV_CODEC_ID_H264,       "h264_mp4toannexb");
M2MDEC(hevc,  "HEVC",  AV_CODEC_ID_HEVC,       "hevc_mp4toannexb");
M2MDEC(mpeg1, "MPEG1", AV_CODEC_ID_MPEG1VIDEO, NULL);
M2MDEC(mpeg2, "MPEG2", AV_CODEC_ID_MPEG2VIDEO, NULL);
M2MDEC(mpeg4, "MPEG4", AV_CODEC_ID_MPEG4,      NULL);
M2MDEC(h263,  "H.263", AV_CODEC_ID_H263,       NULL);
M2MDEC(vc1 ,  "VC1",   AV_CODEC_ID_VC1,        NULL);
M2MDEC(vp8,   "VP8",   AV_CODEC_ID_VP8,        NULL);
M2MDEC(vp9,   "VP9",   AV_CODEC_ID_VP9,        NULL);
M2MDEC(mjpeg, "MJPEG", AV_CODEC_ID_MJPEG,      NULL);
M2MDEC(prores, "ProRes", AV_CODEC_ID_PRORES,    NULL);
