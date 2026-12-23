#!/usr/bin/env python3
"""Two changes to the smart record library of nvurisrcbin (sources/libs/gst-nvdssr).

1. Every recording keeps its own user data. Stock hands the data of the latest start to the callback of the file before it when that start comes
   while the file is still being looked at, and both callbacks then free it: the process dies with `double free`.
2. With NVDSSR_CHUNKS=1 in the environment one start records until stop, as files of `duration` seconds that follow each other with no frame
   between them: the first key frame with another PTS / duration closes a file and opens the next. A file is named at its first key frame,
   <prefix>_<n>_<milliseconds since 1970>_<pid>.mp4, and reported once when it is closed. No frames for QUIET seconds close the open file; no key
   frame for LONGEST times `duration` closes it too, and the next starts at the next key frame. The callback gets a copy of the start's user data
   each time, two pointers as nvurisrcbin makes it, so the same one handler serves every file.

    python3 patch_smartrecord.py <copy of sources/libs/gst-nvdssr> [--userdata-only]     (the first change alone)
"""
import os, sys

QUIET = 3
LONGEST = 3


def patch(path, edits, mark):
    src = open(path).read()
    assert mark not in src, f"{path} is already patched"
    for old, new in edits:
        assert src.count(old) == 1, f"{path}: expected one of {old!r}, found {src.count(old)} (another DeepStream version?)"
        src = src.replace(old, new)
    open(path, "w").write(src)
    print(f"patched {os.path.basename(path)}: {len(edits)} places")


ABOUT_CALLBACK = "/**\n * Function to pass recorded file info to user through registered\n"
RECORDED = """typedef struct
{
  NvDsSRRecordingInfo info;
  gpointer uData;
} Recorded;

""" + ABOUT_CALLBACK

USERDATA = [
    (ABOUT_CALLBACK, RECORDED),
    ("  ctx->initParams.callback(info, ctx->uData);", "  ctx->initParams.callback(info, ((Recorded *) info)->uData);"),
    ("              NvDsSRRecordingInfo *info = g_new0 (NvDsSRRecordingInfo, 1);\n",
     "              NvDsSRRecordingInfo *info = (NvDsSRRecordingInfo *) g_new0 (Recorded, 1);\n\n"
     "              ((Recorded *) info)->uData = ctx->uData;\n"),
]

DECLARE = """typedef struct
{
  NvDsSRContext *ctx;
  guint chunk, watch;
  gboolean on, open, closing;
  GstClockTime began;
  gint64 heard;
} Chunks;

int nvdssr_chunked = 1;

static GHashTable *chunked;
static GMutex chunkedLock;

static Chunks *
chunks_of (NvDsSRContext *ctx)
{
  Chunks *c = NULL;

  g_mutex_lock (&chunkedLock);
  if (chunked)
    c = (Chunks *) g_hash_table_lookup (chunked, ctx);
  g_mutex_unlock (&chunkedLock);
  return c;
}

static void SetNewFileName (NvDsSRContext *ctx);

/* call without flowLock; the file is complete and reported a little later */
static void
close_chunk (NvDsSRContext *ctx)
{
  GstPad *pad = gst_element_get_static_pad (ctx->encodebin, "sink");

  gst_pad_send_event (pad, gst_event_new_eos ());
  gst_object_unref (pad);
}

/* call with flowLock held and no file open: waits for the last one to be done with */
static gboolean
open_chunk (NvDsSRContext *ctx, Chunks *c, GstClockTime pts)
{
  NvDsSRContextPriv *privData = (NvDsSRContextPriv *) ctx->privData;
  gint64 until = g_get_monotonic_time () + 2 * G_TIME_SPAN_SECOND;

  while (c->closing && !ctx->resetDone)
    if (!g_cond_wait_until (&privData->resetCond, &ctx->flowLock, until))
      return FALSE;
  c->closing = FALSE;
  if (!ctx->recordOn)
    return FALSE;
  SetNewFileName (ctx);
  ctx->resetDone = FALSE;
  c->open = TRUE;
  c->began = pts;
  return TRUE;
}

/* call with flowLock held; returns with it held */
static void
end_chunk (NvDsSRContext *ctx, Chunks *c)
{
  c->open = FALSE;
  c->closing = TRUE;
  g_mutex_unlock (&ctx->flowLock);
  close_chunk (ctx);
  g_mutex_lock (&ctx->flowLock);
}

static gboolean
watch_chunks (gpointer data)
{
  Chunks *c = (Chunks *) data;
  NvDsSRContext *ctx = c->ctx;

  g_mutex_lock (&ctx->flowLock);
  if (c->on && c->open && g_get_monotonic_time () - c->heard > QUIET * G_TIME_SPAN_SECOND)
    end_chunk (ctx, c);
  g_mutex_unlock (&ctx->flowLock);
  return TRUE;
}

/* -> whether this buffer goes into a file */
static gboolean
chunk_buffer (NvDsSRContext *ctx, Chunks *c, GstBuffer *buffer)
{
  GstClockTime pts = GST_BUFFER_PTS (buffer), length = c->chunk * GST_SECOND;
  gboolean key = !GST_BUFFER_FLAG_IS_SET (buffer, GST_BUFFER_FLAG_DELTA_UNIT);

  c->heard = g_get_monotonic_time ();
  if (c->open && ctx->resetDone)
    c->open = FALSE;
  if (c->open) {
    gboolean jumped = pts + GST_SECOND < c->began || pts > c->began + LONGEST * length;

    if (jumped || (key && (pts + 50 * GST_MSECOND) / length > (c->began + 50 * GST_MSECOND) / length))
      end_chunk (ctx, c);
  }
  if (!c->open) {
    if (!key || !open_chunk (ctx, c, pts))
      return FALSE;
    g_object_set (G_OBJECT (ctx->recordQue), "max-size-time",
        (ctx->initParams.cacheSize + 5) * GST_SECOND, NULL);
  }
  return TRUE;
}

"""

PROBE = """  privData->lastPts = GST_BUFFER_PTS(info->data);

  Chunks *c = chunks_of (ctx);
  if (c && c->on) {
    gboolean keep = chunk_buffer (ctx, c, GST_BUFFER_CAST (info->data));

    g_mutex_unlock(&ctx->flowLock);
    return keep ? GST_PAD_PROBE_OK : GST_PAD_PROBE_DROP;
  }
"""

START = """  if (g_strcmp0 (g_getenv ("NVDSSR_CHUNKS"), "1") == 0) {
    Chunks *c = chunks_of (ctx);

    if (!c) {
      c = g_new0 (Chunks, 1);
      c->ctx = ctx;
      g_mutex_lock (&chunkedLock);
      if (!chunked)
        chunked = g_hash_table_new (NULL, NULL);
      g_hash_table_insert (chunked, ctx, c);
      g_mutex_unlock (&chunkedLock);
      c->watch = g_timeout_add_seconds (1, watch_chunks, c);
    }
    c->chunk = duration ? duration : NVDSSR_DEFAULT_RECORD_DURATION;
    c->on = TRUE;
    c->open = FALSE;
    ctx->recordOn = TRUE;
    ctx->uData = userData;
    g_object_set (G_OBJECT (ctx->recordQue), "max-size-time", GST_SECOND, NULL);
    g_object_set (G_OBJECT (ctx->recordQue), "min-threshold-time", 0, NULL);
    g_mutex_unlock (&ctx->flowLock);
    *sessionId = 0;
    return NVDSSR_STATUS_OK;
  }
  SetNewFileName (ctx);"""

STOP = """  Chunks *c = chunks_of (ctx);
  gboolean nothing = FALSE;
  if (c && c->on) {
    c->on = FALSE;
    nothing = !c->open;
    c->open = FALSE;
  }
  ctx->gotKeyFrame = FALSE;
  ctx->recordOn = FALSE;"""

NAME = """  if (g_strcmp0 (g_getenv ("NVDSSR_CHUNKS"), "1") == 0)
    g_snprintf (time_data, 16, "%" G_GINT64_FORMAT, g_get_real_time () / 1000);
  else
    strftime(time_data, 16, "%Y%m%d-%H%M%S", &tm_log);
"""

CHUNKS = [
    ('#include "gst-nvdssr.h"\n', f'#include "gst-nvdssr.h"\n\n#define QUIET {QUIET}\n#define LONGEST {LONGEST}\n'),
    ("  strftime(time_data, 16, \"%Y%m%d-%H%M%S\", &tm_log);\n", NAME),
    ("} Recorded;\n\n", "} Recorded;\n\n" + DECLARE),
    ("              ((Recorded *) info)->uData = ctx->uData;\n",
     "              Chunks *c = chunks_of (ctx);\n"
     "              ((Recorded *) info)->uData = c ? g_memdup2 (ctx->uData, 2 * sizeof (gpointer)) : ctx->uData;\n"),
    ("  privData->lastPts = GST_BUFFER_PTS(info->data);\n\n", PROBE + "\n"),
    ("  SetNewFileName (ctx);\n  privData->haveInvalidPts = FALSE;", START + "\n  privData->haveInvalidPts = FALSE;"),
    ("  ctx->gotKeyFrame = FALSE;\n  ctx->recordOn = FALSE;\n", STOP + "\n"),
    ("  g_mutex_unlock (&ctx->flowLock);\n\n  if (privData->haveVideo)\n",
     "  g_mutex_unlock (&ctx->flowLock);\n\n  if (nothing)\n    return NVDSSR_STATUS_OK;\n\n  if (privData->haveVideo)\n"),
    ("  if (recordOn && isPlaying) {\n    NvDsSRStop (ctx, 0);\n\n    g_mutex_lock (&ctx->flowLock);\n    while (!ctx->resetDone) {",
     "  Chunks *c = chunks_of (ctx);\n  if (c) {\n    g_source_remove (c->watch);\n    g_mutex_lock (&ctx->flowLock);\n    if (!c->open)\n      recordOn = ctx->recordOn = c->on = FALSE;\n"
     "    g_mutex_unlock (&ctx->flowLock);\n  }\n\n"
     "  if (recordOn && isPlaying) {\n    NvDsSRStop (ctx, 0);\n\n    g_mutex_lock (&ctx->flowLock);\n    while (!ctx->resetDone) {"),
    ("  g_free (ctx->privData);\n  g_free (ctx);\n\n  return NVDSSR_STATUS_OK;",
     "  g_mutex_lock (&chunkedLock);\n  if (chunked)\n    g_hash_table_remove (chunked, ctx);\n  g_mutex_unlock (&chunkedLock);\n  g_free (c);\n"
     "  g_free (ctx->privData);\n  g_free (ctx);\n\n  return NVDSSR_STATUS_OK;"),
]

source = os.path.join(sys.argv[1], "gst-nvdssr.c")
patch(source, USERDATA, "Recorded")
if "--userdata-only" not in sys.argv:
    patch(source, CHUNKS, "nvdssr_chunked")
