/*
 * V4L mem2mem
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
#include <sys/mman.h>
#include <unistd.h>
#include <dirent.h>
#include <fcntl.h>
#include "libavcodec/avcodec.h"
#include "libavutil/mem.h"
#include "libavutil/pixdesc.h"
#include "libavutil/imgutils.h"
#include "libavutil/pixfmt.h"
#include "libavutil/refstruct.h"
#include "v4l2_context.h"
#include "v4l2_fmt.h"
#include "v4l2_m2m.h"

static inline int v4l2_splane_video(struct v4l2_capability *cap)
{
    if (cap->capabilities & (V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_OUTPUT) &&
        cap->capabilities & V4L2_CAP_STREAMING)
        return 1;

    if (cap->capabilities & V4L2_CAP_VIDEO_M2M)
        return 1;

    return 0;
}

static inline int v4l2_mplane_video(struct v4l2_capability *cap)
{
    if (cap->capabilities & (V4L2_CAP_VIDEO_CAPTURE_MPLANE | V4L2_CAP_VIDEO_OUTPUT_MPLANE) &&
        cap->capabilities & V4L2_CAP_STREAMING)
        return 1;

    if (cap->capabilities & V4L2_CAP_VIDEO_M2M_MPLANE)
        return 1;

    return 0;
}

static int v4l2_prepare_contexts(V4L2m2mContext *s, int probe, uint32_t *device_caps)
{
    struct v4l2_capability cap;
    void *log_ctx = s->avctx;
    int ret;

    s->capture.done = s->output.done = 0;
    s->capture.name = "capture";
    s->output.name = "output";
    atomic_init(&s->refcount, 0);
    sem_init(&s->refsync, 0, 0);

    memset(&cap, 0, sizeof(cap));
    ret = ioctl(s->fd, VIDIOC_QUERYCAP, &cap);
    if (ret < 0)
        return ret;

    if (device_caps)
        *device_caps = cap.capabilities & V4L2_CAP_DEVICE_CAPS ?
                       cap.device_caps : cap.capabilities;

    av_log(log_ctx, probe ? AV_LOG_DEBUG : AV_LOG_INFO,
                     "driver '%s' on card '%s' in %s mode\n", cap.driver, cap.card,
                     v4l2_mplane_video(&cap) ? "mplane" :
                     v4l2_splane_video(&cap) ? "splane" : "unknown");

    if (v4l2_mplane_video(&cap)) {
        s->capture.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        s->output.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
        return 0;
    }

    if (v4l2_splane_video(&cap)) {
        s->capture.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        s->output.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
        return 0;
    }

    return AVERROR(EINVAL);
}

static int v4l2_probe_driver(V4L2m2mContext *s)
{
    void *log_ctx = s->avctx;
    int ret;

    s->fd = open(s->devname, O_RDWR | O_NONBLOCK, 0);
    if (s->fd < 0)
        return AVERROR(errno);

    ret = v4l2_prepare_contexts(s, 1, NULL);
    if (ret < 0)
        goto done;

    ret = ff_v4l2_context_get_format(&s->output, 1);
    if (ret) {
        av_log(log_ctx, AV_LOG_DEBUG, "v4l2 output format not supported\n");
        goto done;
    }

    ret = ff_v4l2_context_get_format(&s->capture, 1);
    if (ret) {
        av_log(log_ctx, AV_LOG_DEBUG, "v4l2 capture format not supported\n");
        goto done;
    }

done:
    if (close(s->fd) < 0) {
        ret = AVERROR(errno);
        av_log(log_ctx, AV_LOG_ERROR, "failure closing %s (%s)\n", s->devname, av_err2str(AVERROR(errno)));
    }

    s->fd = -1;

    return ret;
}

static void v4l2_set_encoder_output_color(V4L2m2mContext *s, uint32_t device_caps)
{
    const AVCodecContext *avctx = s->avctx;
    struct v4l2_format *format = &s->output.format;
    enum v4l2_colorspace colorspace = V4L2_COLORSPACE_DEFAULT;
    enum v4l2_ycbcr_encoding ycbcr = V4L2_YCBCR_ENC_DEFAULT;
    enum v4l2_xfer_func xfer = V4L2_XFER_FUNC_DEFAULT;
    enum v4l2_quantization quantization = V4L2_QUANTIZATION_DEFAULT;

    switch (avctx->color_primaries) {
    case AVCOL_PRI_BT709:     colorspace = V4L2_COLORSPACE_REC709; break;
    case AVCOL_PRI_BT470M:    colorspace = V4L2_COLORSPACE_470_SYSTEM_M; break;
    case AVCOL_PRI_BT470BG:   colorspace = V4L2_COLORSPACE_470_SYSTEM_BG; break;
    case AVCOL_PRI_SMPTE170M: colorspace = V4L2_COLORSPACE_SMPTE170M; break;
    case AVCOL_PRI_SMPTE240M: colorspace = V4L2_COLORSPACE_SMPTE240M; break;
    case AVCOL_PRI_BT2020:    colorspace = V4L2_COLORSPACE_BT2020; break;
    case AVCOL_PRI_SMPTE431:  colorspace = V4L2_COLORSPACE_DCI_P3; break;
    default: break;
    }

    switch (avctx->colorspace) {
    case AVCOL_SPC_BT709:     ycbcr = V4L2_YCBCR_ENC_709; break;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M: ycbcr = V4L2_YCBCR_ENC_601; break;
    case AVCOL_SPC_SMPTE240M: ycbcr = V4L2_YCBCR_ENC_SMPTE240M; break;
    case AVCOL_SPC_BT2020_NCL: ycbcr = V4L2_YCBCR_ENC_BT2020; break;
    case AVCOL_SPC_BT2020_CL:  ycbcr = V4L2_YCBCR_ENC_BT2020_CONST_LUM; break;
    default: break;
    }

    switch (avctx->color_trc) {
    case AVCOL_TRC_BT709:
    case AVCOL_TRC_SMPTE170M:
    case AVCOL_TRC_BT2020_10:
    case AVCOL_TRC_BT2020_12:  xfer = V4L2_XFER_FUNC_709; break;
    case AVCOL_TRC_IEC61966_2_1: xfer = V4L2_XFER_FUNC_SRGB; break;
    case AVCOL_TRC_SMPTE240M: xfer = V4L2_XFER_FUNC_SMPTE240M; break;
    case AVCOL_TRC_LINEAR:    xfer = V4L2_XFER_FUNC_NONE; break;
    case AVCOL_TRC_SMPTE2084: xfer = V4L2_XFER_FUNC_SMPTE2084; break;
    default: break;
    }

    if (avctx->color_range == AVCOL_RANGE_JPEG)
        quantization = V4L2_QUANTIZATION_FULL_RANGE;
    else if (avctx->color_range == AVCOL_RANGE_MPEG)
        quantization = V4L2_QUANTIZATION_LIM_RANGE;

    /* Some drivers reset all fields on COLORSPACE_DEFAULT. Keep the
     * negotiated colorspace for partial HEVC tags, but let S_FMT choose
     * defaults again for a completely untagged input. */
    if (avctx->codec_id == AV_CODEC_ID_HEVC &&
        avctx->color_primaries == AVCOL_PRI_UNSPECIFIED &&
        (quantization != V4L2_QUANTIZATION_DEFAULT ||
         ycbcr != V4L2_YCBCR_ENC_DEFAULT || xfer != V4L2_XFER_FUNC_DEFAULT))
        colorspace = V4L2_TYPE_IS_MULTIPLANAR(format->type) ?
                     format->fmt.pix_mp.colorspace : format->fmt.pix.colorspace;

    if (V4L2_TYPE_IS_MULTIPLANAR(format->type)) {
        format->fmt.pix_mp.colorspace = colorspace;
        format->fmt.pix_mp.ycbcr_enc = ycbcr;
        format->fmt.pix_mp.xfer_func = xfer;
        format->fmt.pix_mp.quantization = quantization;
    } else {
        format->fmt.pix.colorspace = colorspace;
        if (!(device_caps & V4L2_CAP_EXT_PIX_FORMAT))
            return;

        /* Single-planar extended fields require the private marker and zero padding. */
        memset(format->fmt.raw_data + sizeof(format->fmt.pix), 0,
               sizeof(format->fmt.raw_data) - sizeof(format->fmt.pix));
        if (format->fmt.pix.priv != V4L2_PIX_FMT_PRIV_MAGIC)
            format->fmt.pix.flags = 0;
        format->fmt.pix.priv = V4L2_PIX_FMT_PRIV_MAGIC;
        format->fmt.pix.ycbcr_enc = ycbcr;
        format->fmt.pix.xfer_func = xfer;
        format->fmt.pix.quantization = quantization;
    }
}

static av_cold int v4l2_configure_contexts(V4L2m2mContext *s)
{
    void *log_ctx = s->avctx;
    int ret;
    struct v4l2_format ofmt, cfmt;
    uint32_t device_caps;

    s->fd = open(s->devname, O_RDWR | O_NONBLOCK, 0);
    if (s->fd < 0)
        return AVERROR(errno);

    ret = v4l2_prepare_contexts(s, 0, &device_caps);
    if (ret < 0)
        goto error;

    if (s->avctx && av_codec_is_encoder(s->avctx->codec)) {
        /*
         * Stateful V4L2 encoders tie raw OUTPUT formats (such as 10-bit P010
         * for HEVC Main 10) to the coded CAPTURE format. Select the coded
         * format first, reset OUTPUT to the requested pixel format and
         * dimensions (clearing any stale probe-time format from earlier
         * devices or a different default codec), re-negotiate OUTPUT, and
         * restore the requested CAPTURE format for the post-OUTPUT S_FMT.
         */
        cfmt = s->capture.format;
        ret = ff_v4l2_context_set_format(&s->capture);
        if (ret) {
            av_log(log_ctx, AV_LOG_ERROR, "can't set v4l2 capture format\n");
            goto error;
        }
        s->capture.format = cfmt;

        s->output.av_pix_fmt = s->avctx->pix_fmt;
        memset(&s->output.format, 0, sizeof(s->output.format));
        s->output.format.type = s->output.type;
        if (V4L2_TYPE_IS_MULTIPLANAR(s->output.type)) {
            s->output.format.fmt.pix_mp.width  = s->output.width;
            s->output.format.fmt.pix_mp.height = s->output.height;
        } else {
            s->output.format.fmt.pix.width  = s->output.width;
            s->output.format.fmt.pix.height = s->output.height;
        }

        ret = ff_v4l2_context_get_format(&s->output, 1);
        if (ret) {
            av_log(log_ctx, AV_LOG_ERROR, "can't get v4l2 output format\n");
            goto error;
        }
    }

    ofmt = s->output.format;
    cfmt = s->capture.format;
    av_log(log_ctx, AV_LOG_INFO, "requesting formats: output=%s/%s capture=%s/%s\n",
                                 av_fourcc2str(V4L2_TYPE_IS_MULTIPLANAR(ofmt.type) ?
                                               ofmt.fmt.pix_mp.pixelformat :
                                               ofmt.fmt.pix.pixelformat),
                                 av_get_pix_fmt_name(s->output.av_pix_fmt) ?: "none",
                                 av_fourcc2str(V4L2_TYPE_IS_MULTIPLANAR(cfmt.type) ?
                                               cfmt.fmt.pix_mp.pixelformat :
                                               cfmt.fmt.pix.pixelformat),
                                 av_get_pix_fmt_name(s->capture.av_pix_fmt) ?: "none");

    if (av_codec_is_encoder(s->avctx->codec) &&
        (s->avctx->codec_id == AV_CODEC_ID_PRORES || s->avctx->codec_id == AV_CODEC_ID_HEVC))
        v4l2_set_encoder_output_color(s, device_caps);

    ret = ff_v4l2_context_set_format(&s->output);
    if (ret) {
        av_log(log_ctx, AV_LOG_ERROR, "can't set v4l2 output format\n");
        goto error;
    }

    if (av_codec_is_encoder(s->avctx->codec) && s->avctx->codec_id == AV_CODEC_ID_HEVC &&
        s->avctx->color_range == AVCOL_RANGE_JPEG) {
        const struct v4l2_format *fmt = &s->output.format;
        int full_range = V4L2_TYPE_IS_MULTIPLANAR(fmt->type) ?
                         fmt->fmt.pix_mp.quantization == V4L2_QUANTIZATION_FULL_RANGE :
                         (device_caps & V4L2_CAP_EXT_PIX_FORMAT) &&
                         fmt->fmt.pix.priv == V4L2_PIX_FMT_PRIV_MAGIC &&
                         fmt->fmt.pix.quantization == V4L2_QUANTIZATION_FULL_RANGE;
        if (!full_range) {
            av_log(log_ctx, AV_LOG_ERROR, "Driver did not accept full-range HEVC input\n");
            ret = AVERROR(EINVAL);
            goto error;
        }
    }

    ret = ff_v4l2_context_set_format(&s->capture);
    if (ret) {
        av_log(log_ctx, AV_LOG_ERROR, "can't to set v4l2 capture format\n");
        goto error;
    }

    ret = ff_v4l2_context_init(&s->output);
    if (ret) {
        av_log(log_ctx, AV_LOG_ERROR, "no v4l2 output context's buffers\n");
        goto error;
    }

    /* decoder's buffers need to be updated at a later stage */
    if (s->avctx && !av_codec_is_decoder(s->avctx->codec)) {
        ret = ff_v4l2_context_init(&s->capture);
        if (ret) {
            av_log(log_ctx, AV_LOG_ERROR, "no v4l2 capture context's buffers\n");
            goto error;
        }
    }

    return 0;

error:
    if (close(s->fd) < 0) {
        ret = AVERROR(errno);
        av_log(log_ctx, AV_LOG_ERROR, "error closing %s (%s)\n",
            s->devname, av_err2str(AVERROR(errno)));
    }
    s->fd = -1;

    return ret;
}

/******************************************************************************
 *
 *                  V4L2 M2M Interface
 *
 ******************************************************************************/
int ff_v4l2_m2m_codec_reinit(V4L2m2mContext *s)
{
    void *log_ctx = s->avctx;
    int ret;

    av_log(log_ctx, AV_LOG_DEBUG, "reinit context\n");

    /* 1. streamoff */
    ret = ff_v4l2_context_set_status(&s->capture, VIDIOC_STREAMOFF);
    if (ret)
        av_log(log_ctx, AV_LOG_ERROR, "capture VIDIOC_STREAMOFF\n");

    /* 2. unmap the capture buffers (v4l2 and ffmpeg):
     *    we must wait for all references to be released before being allowed
     *    to queue new buffers.
     */
    av_log(log_ctx, AV_LOG_DEBUG, "waiting for user to release AVBufferRefs\n");
    if (atomic_load(&s->refcount))
        while(sem_wait(&s->refsync) == -1 && errno == EINTR);

    ff_v4l2_context_release(&s->capture);

    /* 3. get the new capture format */
    ret = ff_v4l2_context_get_format(&s->capture, 0);
    if (ret) {
        av_log(log_ctx, AV_LOG_ERROR, "query the new capture format\n");
        return ret;
    }

    /* 4. set the capture format */
    ret = ff_v4l2_context_set_format(&s->capture);
    if (ret) {
        av_log(log_ctx, AV_LOG_ERROR, "setting capture format\n");
        return ret;
    }

    /* 5. complete reinit */
    s->draining = 0;
    s->reinit = 0;

    return 0;
}

static void v4l2_m2m_destroy_context(AVRefStructOpaque unused, void *context)
{
    V4L2m2mContext *s = context;

    ff_v4l2_context_release(&s->capture);
    sem_destroy(&s->refsync);

    if (s->fd >= 0)
        close(s->fd);
    av_frame_free(&s->frame);
    av_fifo_freep2(&s->sent_pts);
    av_packet_unref(&s->buf_pkt);
}

av_cold int ff_v4l2_m2m_codec_end(V4L2m2mPriv *priv)
{
    V4L2m2mContext *s = priv->context;
    int ret;

    if (!s)
        return 0;

    if (s->fd >= 0) {
        ret = ff_v4l2_context_set_status(&s->output, VIDIOC_STREAMOFF);
        if (ret)
            av_log(s->avctx, AV_LOG_ERROR, "VIDIOC_STREAMOFF %s\n", s->output.name);

        ret = ff_v4l2_context_set_status(&s->capture, VIDIOC_STREAMOFF);
        if (ret)
            av_log(s->avctx, AV_LOG_ERROR, "VIDIOC_STREAMOFF %s\n", s->capture.name);
    }

    ff_v4l2_context_release(&s->output);

    s->self_ref = NULL;
    av_refstruct_unref(&priv->context);

    return 0;
}

av_cold int ff_v4l2_m2m_codec_init(V4L2m2mPriv *priv)
{
    int ret = AVERROR(EINVAL);
    struct dirent *entry;
    DIR *dirp;

    V4L2m2mContext *s = priv->context;

    dirp = opendir("/dev");
    if (!dirp)
        return AVERROR(errno);

    for (entry = readdir(dirp); entry; entry = readdir(dirp)) {

        if (strncmp(entry->d_name, "video", 5))
            continue;

        snprintf(s->devname, sizeof(s->devname), "/dev/%s", entry->d_name);
        av_log(s->avctx, AV_LOG_DEBUG, "probing device %s\n", s->devname);
        ret = v4l2_probe_driver(s);
        if (!ret)
            break;
    }

    closedir(dirp);

    if (ret) {
        av_log(s->avctx, AV_LOG_ERROR, "Could not find a valid device\n");
        memset(s->devname, 0, sizeof(s->devname));

        return ret;
    }

    av_log(s->avctx, AV_LOG_INFO, "Using device %s\n", s->devname);

    return v4l2_configure_contexts(s);
}

int ff_v4l2_m2m_create_context(V4L2m2mPriv *priv, V4L2m2mContext **s)
{
    *s = av_refstruct_alloc_ext(sizeof(**s), 0, NULL,
                                &v4l2_m2m_destroy_context);
    if (!*s)
        return AVERROR(ENOMEM);

    /* assign the context */
    priv->context = *s;
    (*s)->priv = priv;

    /* populate it */
    priv->context->capture.num_buffers = priv->num_capture_buffers;
    priv->context->output.num_buffers  = priv->num_output_buffers;
    priv->context->self_ref = priv->context;
    priv->context->fd = -1;

    priv->context->frame = av_frame_alloc();
    if (!priv->context->frame) {
        av_refstruct_unref(&priv->context);
        *s = NULL; /* freed when unreferencing context */
        return AVERROR(ENOMEM);
    }

    return 0;
}
