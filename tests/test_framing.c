/* SPDX-License-Identifier: MIT */
/* Framing core on synthetic data only: the NV12 crop/scale maths with drawn
 * patterns, and the window follower with made-up face boxes. */
#include "../src/framing/framing.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

#define FRAME_NS 33333333ull

static uint8_t *frame(int w, int h)
{
	return calloc((size_t)w * h * 3 / 2, 1);
}

/* A window of the full frame is an exact copy. */
static void test_identity(void)
{
	const int w = 64, h = 48;
	uint8_t *in = frame(w, h), *out = frame(w, h);
	struct cdn_scaler s;
	for (int i = 0; i < w * h * 3 / 2; i++) in[i] = (uint8_t)(i * 37 + 11);
	CHECK(cdn_scaler_init(&s, w, h) == 0);
	cdn_nv12_crop_scale(&s, in, out, &(struct cdn_window){ 0, 0, w, h });
	CHECK(!memcmp(in, out, (size_t)w * h * 3 / 2));
	cdn_scaler_free(&s);
	free(in); free(out);
}

/* Bilinear scaling reproduces a linear ramp, so every output sample has a
 * known value: Y = 2x + y, U = 40 + 3x, V = 200 - 2y (chroma coordinates). */
static void test_linear(void)
{
	const int w = 64, h = 48, cw = w / 2, chh = h / 2;
	uint8_t *in = frame(w, h), *out = frame(w, h), *uv = in + w * h;
	struct cdn_scaler s;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++) in[y * w + x] = (uint8_t)(2 * x + y);
	for (int y = 0; y < chh; y++)
		for (int x = 0; x < cw; x++) {
			uv[y * w + 2 * x] = (uint8_t)(40 + 3 * x);
			uv[y * w + 2 * x + 1] = (uint8_t)(200 - 2 * y);
		}
	CHECK(cdn_scaler_init(&s, w, h) == 0);
	const struct cdn_window win = { 16, 12, 32, 24 };
	cdn_nv12_crop_scale(&s, in, out, &win);
	double worst = 0;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++) {
			double sx = win.x + (x + 0.5) * win.w / w - 0.5, sy = win.y + (y + 0.5) * win.h / h - 0.5;
			worst = fmax(worst, fabs(out[y * w + x] - (2 * sx + sy)));
		}
	for (int y = 0; y < chh; y++)
		for (int x = 0; x < cw; x++) {
			double sx = win.x / 2 + (x + 0.5) * win.w / w - 0.5, sy = win.y / 2 + (y + 0.5) * win.h / h - 0.5;
			worst = fmax(worst, fabs(out[w * h + y * w + 2 * x] - (40 + 3 * sx)));
			worst = fmax(worst, fabs(out[w * h + y * w + 2 * x + 1] - (200 - 2 * sy)));
		}
	CHECK(worst <= 1.0);
	cdn_scaler_free(&s);
	free(in); free(out);
}

/* A drawn square lands where the window maths says: centred and doubled. */
static void test_square(void)
{
	const int w = 128, h = 96;
	uint8_t *in = frame(w, h), *out = frame(w, h);
	struct cdn_scaler s;
	memset(in, 16, (size_t)w * h);
	memset(in + w * h, 128, (size_t)w * h / 2);
	for (int y = 40; y < 48; y++)
		for (int x = 60; x < 68; x++) in[y * w + x] = 235;
	/* Marker colour in chroma under the square (chroma 30..33, 20..23). */
	for (int y = 20; y < 24; y++)
		for (int x = 30; x < 34; x++) in[w * h + y * w + 2 * x] = 200;
	CHECK(cdn_scaler_init(&s, w, h) == 0);
	/* Zoom 2 centred on the square's centre (64, 44). */
	cdn_nv12_crop_scale(&s, in, out, &(struct cdn_window){ 32, 20, 64, 48 });
	double sum = 0, sx = 0, sy = 0;
	int bright = 0;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++) {
			double v = out[y * w + x] - 16.0;
			sum += v; sx += v * (x + 0.5); sy += v * (y + 0.5);
			bright += out[y * w + x] > 125;
		}
	CHECK(fabs(sx / sum - 64) < 0.25 && fabs(sy / sum - 48) < 0.25);
	CHECK(bright >= 15 * 15 && bright <= 17 * 17); /* 8x8 became ~16x16 */
	CHECK(out[48 * w + 64] == 235 && out[48 * w + 40] == 16 && out[20 * w + 64] == 16);
	CHECK(out[w * h + 24 * w + 2 * 32] == 200 && out[w * h + 24 * w + 2 * 32 + 1] == 128);
	CHECK(out[w * h + 24 * w + 2 * 20] == 128);
	/* The same square seen through a window at the top-left corner. */
	cdn_nv12_crop_scale(&s, in, out, &(struct cdn_window){ 0, 0, 64, 48 });
	CHECK(out[88 * w + 122] == 235 && out[88 * w + 116] == 16);
	/* Windows off the frame are clamped in, never read outside. */
	cdn_nv12_crop_scale(&s, in, out, &(struct cdn_window){ 100, 90, 64, 48 });
	cdn_nv12_crop_scale(&s, in, out, &(struct cdn_window){ -10, -3, 64.3, 47.9 });
	cdn_nv12_crop_scale(&s, in, out, &(struct cdn_window){ 63.7, 47.9, 64.3, 48.1 });
	cdn_scaler_free(&s);
	free(in); free(out);
}

struct run { struct cdn_framer f; uint64_t pts; struct cdn_window w; };

static void run_init(struct run *r, float zoom)
{
	cdn_framer_init(&r->f, NULL, 1920, 1080, 1.0f, 3.0f, 1.5f, zoom);
	r->pts = 1000000000ull;
	cdn_framer_step(&r->f, r->pts, &r->w);
}

/* One 30 fps frame; faces (if any) are detected on every third frame. */
static void run_frame(struct run *r, const struct cdn_face *faces, unsigned n, unsigned i)
{
	r->pts += FRAME_NS;
	if (i % 3 == 0)
		cdn_framer_faces(&r->f, faces, faces ? n : 0, r->pts);
	cdn_framer_step(&r->f, r->pts, &r->w);
}

static double cx(const struct cdn_window *w) { return w->x + w->w / 2; }
static double cy(const struct cdn_window *w) { return w->y + w->h / 2; }

static void test_default(void)
{
	struct run r;
	run_init(&r, 0);
	CHECK(fabs(r.w.w - 1280) < 1e-6 && fabs(r.w.h - 720) < 1e-6);
	CHECK(fabs(cx(&r.w) - 960) < 1e-6 && fabs(cy(&r.w) - 540) < 1e-6);
	cdn_framer_init(&r.f, NULL, 1920, 1080, 1, 1, 1, 0);
	cdn_framer_step(&r.f, 1, &r.w);
	CHECK(r.w.x == 0 && r.w.y == 0 && r.w.w == 1920 && r.w.h == 1080);
}

/* Step: a face appears to the right. The window converges on it, moving
 * monotonically, never past the goal and within the pan speed limit. */
static void test_step(void)
{
	struct run r;
	struct cdn_window goal;
	const struct cdn_face face = { 0.62f, 0.30f, 0.06f, 0.11f, 0.95f };
	run_init(&r, 0);
	double prev = cx(&r.w), prev_w = r.w.w, max_speed = 0;
	int reversals = 0;
	for (unsigned i = 0; i < 150; i++) {
		run_frame(&r, &face, 1, i);
		cdn_framer_goal(&r.f, &goal);
		double c = cx(&r.w);
		if (c < prev - 1e-9) reversals++;
		CHECK(c <= cx(&goal) + 1e-6);
		CHECK(r.w.w <= prev_w + 1e-6); /* zoom only goes in */
		max_speed = fmax(max_speed, (c - prev) / (FRAME_NS * 1e-9));
		prev = c; prev_w = r.w.w;
	}
	CHECK(!reversals);
	CHECK(max_speed <= r.f.p.pan_speed * 1920 * 1.0001);
	cdn_framer_goal(&r.f, &goal);
	CHECK(fabs(cx(&r.w) - cx(&goal)) < 0.5 && fabs(cy(&r.w) - cy(&goal)) < 0.5);
	CHECK(fabs(r.w.w - goal.w) < 0.5);
	/* Head-and-shoulders box: centred on the face horizontally, the face in
	 * the upper half, and the shoulders (3 face widths) in view. */
	double fx = (face.x + face.w / 2) * 1920;
	CHECK(fabs(cx(&r.w) - fx) < 2);
	CHECK(face.y * 1080 > r.w.y && (face.y + face.h) * 1080 < cy(&r.w));
	CHECK(r.w.w >= 3 * face.w * 1920 && r.w.w < 1280);
	CHECK(r.w.w / r.w.h > 1.7777 && r.w.w / r.w.h < 1.7778);
}

/* Detector noise inside the dead zone does not move the window at all. */
static void test_jitter(void)
{
	struct run r;
	struct cdn_face face = { 0.40f, 0.30f, 0.06f, 0.11f, 0.95f };
	run_init(&r, 0);
	for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
	struct cdn_window settled = r.w;
	double moved = 0;
	srand(7);
	for (unsigned i = 0; i < 300; i++) {
		struct cdn_face n = face;
		n.x += ((rand() % 2001) - 1000) * 1e-5f; /* +-0.01 frame */
		n.y += ((rand() % 2001) - 1000) * 1e-5f;
		n.w *= 1 + ((rand() % 2001) - 1000) * 3e-5f; /* +-3 % */
		n.score = 0.75f + (rand() % 100) * 0.002f;
		run_frame(&r, &n, 1, i);
		moved = fmax(moved, fabs(r.w.x - settled.x) + fabs(r.w.y - settled.y) + fabs(r.w.w - settled.w));
	}
	CHECK(moved == 0);
	/* A single dropped detection does not move it either. */
	for (unsigned i = 0; i < 6; i++) run_frame(&r, NULL, 0, i);
	CHECK(r.w.x == settled.x && r.w.w == settled.w);
	/* A real move past the dead zone does. */
	face.x += 0.15f;
	for (unsigned i = 0; i < 150; i++) run_frame(&r, &face, 1, i);
	CHECK(cx(&r.w) > cx(&settled) + 0.14 * 1920);
}

/* The person stops just ahead of a moving window: the window decelerates
 * and stops at the new goal instead of swinging past it. */
static void test_overshoot(void)
{
	struct run r;
	struct cdn_window goal;
	struct cdn_face face = { 0.80f, 0.30f, 0.06f, 0.11f, 0.95f };
	run_init(&r, 0);
	for (unsigned i = 0; i < 24; i++) run_frame(&r, &face, 1, i);
	double now = cx(&r.w) / 1920;
	CHECK(r.f.cx.vel > 0.1); /* still moving */
	face.x = (float)(now + 0.015 - face.w / 2);
	double prev = cx(&r.w), worst = -1;
	for (unsigned i = 0; i < 120; i++) {
		run_frame(&r, &face, 1, i);
		cdn_framer_goal(&r.f, &goal);
		if (cx(&goal) < 0.79 * 1920)
			worst = fmax(worst, cx(&r.w) - cx(&goal));
		CHECK(cx(&r.w) >= prev - 1e-9);
		prev = cx(&r.w);
	}
	CHECK(worst > -1 && worst <= 1e-6);
	CHECK(fabs(cx(&r.w) - cx(&goal)) < 0.5);
}

/* Faces gone: hold for the timeout, then ease back to the default view. */
static void test_lost(void)
{
	struct run r;
	const struct cdn_face face = { 0.15f, 0.25f, 0.05f, 0.09f, 0.9f };
	run_init(&r, 0);
	for (unsigned i = 0; i < 150; i++) run_frame(&r, &face, 1, i);
	struct cdn_window held = r.w;
	CHECK(held.w < 1280);
	for (unsigned i = 0; i < 54; i++) run_frame(&r, NULL, 0, i); /* 1.8 s */
	CHECK(r.w.x == held.x && r.w.w == held.w);
	double prev = r.w.w;
	for (unsigned i = 0; i < 180; i++) {
		run_frame(&r, NULL, 0, i);
		CHECK(r.w.w >= prev - 1e-9);
		prev = r.w.w;
	}
	CHECK(fabs(r.w.w - 1280) < 0.5 && fabs(cx(&r.w) - 960) < 0.5 && fabs(cy(&r.w) - 540) < 0.5);
}

static void test_manual_and_limits(void)
{
	struct run r;
	struct cdn_window goal;
	const struct cdn_face face = { 0.30f, 0.30f, 0.06f, 0.11f, 0.9f };
	/* Manual zoom: fixed size, still centred on the person. */
	run_init(&r, 2.0f);
	CHECK(fabs(r.w.w - 960) < 1e-6 && fabs(cx(&r.w) - 960) < 1e-6);
	for (unsigned i = 0; i < 150; i++) run_frame(&r, &face, 1, i);
	CHECK(fabs(r.w.w - 960) < 1e-6 && fabs(cx(&r.w) - 0.33 * 1920) < 2);
	/* A far away face is limited to zoom_max, a close one to zoom_min. */
	const struct cdn_face tiny = { 0.5f, 0.4f, 0.031f, 0.05f, 0.9f };
	const struct cdn_face huge = { 0.3f, 0.1f, 0.4f, 0.7f, 0.9f };
	run_init(&r, 0);
	for (unsigned i = 0; i < 150; i++) run_frame(&r, &tiny, 1, i);
	CHECK(fabs(r.w.w - 640) < 0.5);
	for (unsigned i = 0; i < 150; i++) run_frame(&r, &huge, 1, i);
	CHECK(r.w.x == 0 && r.w.w == 1920);
	/* Unconfident or too small faces are ignored. */
	const struct cdn_face weak[2] = { { 0.1f, 0.1f, 0.06f, 0.1f, 0.3f }, { 0.8f, 0.6f, 0.01f, 0.02f, 0.99f } };
	run_init(&r, 0);
	for (unsigned i = 0; i < 90; i++) run_frame(&r, weak, 2, i);
	CHECK(fabs(r.w.w - 1280) < 1e-6 && fabs(cx(&r.w) - 960) < 1e-6);
	/* Two people: the window holds both. */
	const struct cdn_face two[2] = { { 0.30f, 0.30f, 0.06f, 0.11f, 0.9f }, { 0.60f, 0.32f, 0.06f, 0.11f, 0.9f } };
	run_init(&r, 0);
	for (unsigned i = 0; i < 150; i++) run_frame(&r, two, 2, i);
	CHECK(r.w.x < 0.30 * 1920 - 0.06 * 1920 && r.w.x + r.w.w > 0.66 * 1920 + 0.06 * 1920);
	/* Reset returns to the default at once. */
	cdn_framer_reset(&r.f);
	cdn_framer_step(&r.f, r.pts, &r.w);
	cdn_framer_goal(&r.f, &goal);
	CHECK(fabs(r.w.w - 1280) < 1e-6 && fabs(cx(&r.w) - 960) < 1e-6 && goal.w == r.w.w);
	/* A long gap integrates at most max_step: no jump. */
	run_init(&r, 0);
	cdn_framer_faces(&r.f, &tiny, 1, r.pts);
	cdn_framer_faces(&r.f, &tiny, 1, r.pts);
	double before = cx(&r.w);
	r.pts += 5000000000ull;
	cdn_framer_step(&r.f, r.pts, &r.w);
	CHECK(fabs(cx(&r.w) - before) <= r.f.p.pan_speed * r.f.p.max_step * 1920 + 1e-6);
}

/* Tight manual zoom must preserve headroom above the face rather than staying
 * anchored on the head-and-shoulders midpoint below the chin, and at extreme
 * zoom must trim headroom smoothly toward the face-union centre without
 * clipping forehead or chin. */
static void test_tight_zoom_headroom(void)
{
	struct run r;
	const struct cdn_face face = { 0.40f, 0.30f, 0.14f, 0.25f, 0.95f };
	const double fy0 = face.y * 1080.0;
	const double fy1 = (face.y + face.h) * 1080.0;
	const double y0 = (face.y - face.h * 0.6) * 1080.0;

	/* 1.4x, 2.0x, 2.5x: crop height >= fy1 - y0, so full headroom y0 fits. */
	const float fit_zooms[] = { 1.4f, 2.0f, 2.5f };
	for (size_t k = 0; k < sizeof(fit_zooms) / sizeof(fit_zooms[0]); k++) {
		run_init(&r, fit_zooms[k]);
		for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
		CHECK(r.w.y <= y0 + 1.0);
		CHECK(r.w.y + r.w.h >= fy1 - 1.0);
	}

	/* 3.0x: crop height (360 px) < fy1 - y0 (432 px) but > face height (270 px);
	 * headroom shrinks smoothly while keeping both forehead and chin in view. */
	run_init(&r, 3.0f);
	for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
	CHECK(r.w.y < fy0 - 1.0);
	CHECK(r.w.y + r.w.h >= fy1 - 1.0);

	/* 5.0x: crop shorter than face height; centre on face union. */
	cdn_framer_init(&r.f, NULL, 1920, 1080, 1.0f, 5.0f, 1.5f, 5.0f);
	r.pts = 1000000000ull;
	cdn_framer_step(&r.f, r.pts, &r.w);
	for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
	CHECK(fabs(cy(&r.w) - (fy0 + fy1) / 2.0) < 1.0);

	/* Two people at different heights under tight zoom: both faces stay in view. */
	const struct cdn_face two[2] = {
		{ 0.30f, 0.22f, 0.08f, 0.14f, 0.95f },
		{ 0.55f, 0.42f, 0.08f, 0.14f, 0.95f },
	};
	run_init(&r, 2.4f);
	for (unsigned i = 0; i < 180; i++) run_frame(&r, two, 2, i);
	CHECK(r.w.y <= two[0].y * 1080.0 + 1.0);
	CHECK(r.w.y + r.w.h >= (two[1].y + two[1].h) * 1080.0 - 1.0);
}

/* A face as YuNet boxes it, 3:4 in pixels of a 1920x1080 frame. */
static struct cdn_face near_face(double x, double y, double h)
{
	return (struct cdn_face){ (float)x, (float)y, (float)(h * 0.75 * 1080 / 1920), (float)h, 0.95f };
}

/* Somebody at a desk: the shoulders no longer fit, the face with its headroom
 * does. Auto zoom keeps the default zoom, or as much of it as shows the whole
 * face, so there is room to follow. It used to open up to the full frame. */
static void test_desk_distance(void)
{
	struct run r;
	double prev = 0;
	/* Farther than a desk nothing changes: the head-and-shoulders box fits. */
	for (double h = 0.09; h < 0.165; h += 0.01) {
		const struct cdn_face face = near_face(0.45, 0.25, h);
		run_init(&r, 0);
		for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
		double box = 1 / ((1 + r.f.p.hs_above + r.f.p.hs_below) * h * r.f.p.margin);
		CHECK(fabs(log(1080 / r.w.h / box)) <= r.f.p.deadzone_zoom);
	}
	/* 40 to 49 % of the frame height is what was measured at a laptop. */
	for (double h = 0.17; h < 0.495; h += 0.01) {
		const struct cdn_face face = near_face(0.40, 0.30, h);
		run_init(&r, 0);
		for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
		CHECK(r.w.h < 1080 / 1.15 && r.w.h > 1080 / 1.5 - 1e-6);
		CHECK(r.w.y <= face.y * 1080 + 0.5 && r.w.y + r.w.h >= (face.y + face.h) * 1080 - 0.5);
		if (prev) CHECK(r.w.h >= prev - 1e-6); /* nearer never zooms in */
		prev = r.w.h;
	}
	/* The person moves sideways: the picture follows. */
	struct cdn_face face = near_face(0.25, 0.30, 0.44);
	run_init(&r, 0);
	for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
	const double left = r.w.x, size = r.w.w;
	face.x = 0.55f;
	for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
	CHECK(r.w.x > left + 0.15 * 1920 && fabs(r.w.w - size) < 1e-6);
	/* No default zoom, no floor: such a camera still shows all it can. */
	cdn_framer_init(&r.f, NULL, 1920, 1080, 1.0f, 3.0f, 1.0f, 0);
	r.pts = 1000000000ull;
	for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
	CHECK(r.w.w == 1920 && r.w.h == 1080);
	/* Two people at the two ends of a desk: the width still opens the view. */
	const struct cdn_face two[2] = { near_face(0.08, 0.35, 0.26), near_face(0.80, 0.35, 0.26) };
	run_init(&r, 0);
	for (unsigned i = 0; i < 180; i++) run_frame(&r, two, 2, i);
	CHECK(r.w.x < 0.08 * 1920 && r.w.x + r.w.w > (0.80 + two[1].w) * 1920);
}

/* Near the camera the crop ends a little below the chin. Slow moves that stay
 * inside the dead zones must not push the chin out, and noise must not shake it. */
static void test_desk_dead_zones(void)
{
	struct run r;
	for (double lean = 1.0; lean <= 1.13; lean += 0.01)
		for (double drop = 0; drop <= 0.10; drop += 0.01) {
			struct cdn_face face = near_face(0.40, 0.25, 0.42);
			run_init(&r, 0);
			for (unsigned i = 0; i < 120; i++) run_frame(&r, &face, 1, i);
			face = near_face(0.40, 0.25 + drop, 0.42 * lean);
			for (unsigned i = 0; i < 120; i++) run_frame(&r, &face, 1, i);
			CHECK(r.w.y <= face.y * 1080 + 0.5);
			CHECK(r.w.y + r.w.h >= (face.y + face.h) * 1080 - 0.5);
		}
	const struct cdn_face face = near_face(0.40, 0.25, 0.45);
	run_init(&r, 0);
	for (unsigned i = 0; i < 180; i++) run_frame(&r, &face, 1, i);
	const struct cdn_window settled = r.w;
	double moved = 0;
	srand(7);
	for (unsigned i = 0; i < 300; i++) {
		struct cdn_face n = face;
		n.x += ((rand() % 2001) - 1000) * 1e-5f; /* +-0.01 frame */
		n.y += ((rand() % 2001) - 1000) * 1e-5f;
		n.h *= 1 + ((rand() % 2001) - 1000) * 3e-5f; /* +-3 % */
		run_frame(&r, &n, 1, i);
		moved = fmax(moved, fabs(r.w.x - settled.x) + fabs(r.w.y - settled.y) + fabs(r.w.w - settled.w));
	}
	CHECK(moved == 0);
}

static void test_nonfinite_and_bounds(void)
{
	struct cdn_scaler s;
	/* Widths that would wrap uint32_t (width + 2) or become negative as int. */
	CHECK(cdn_scaler_init(&s, 0xfffffffeu, 4) != 0);
	CHECK(cdn_scaler_init(&s, 0x80000000u, 4) != 0);

	/* Non-finite window fields must never cause UB casts or OOB reads. */
	const int w = 64, h = 48;
	uint8_t *in = frame(w, h), *out = frame(w, h);
	memset(in, 42, (size_t)w * h * 3 / 2);
	CHECK(cdn_scaler_init(&s, w, h) == 0);
	const struct cdn_window bad_wins[] = {
		{ NAN, 0, 32, 24 },
		{ 0, NAN, 32, 24 },
		{ 0, 0, NAN, 24 },
		{ 0, 0, 32, NAN },
		{ INFINITY, -INFINITY, INFINITY, -INFINITY },
	};
	for (size_t i = 0; i < sizeof(bad_wins) / sizeof(bad_wins[0]); i++)
		cdn_nv12_crop_scale(&s, in, out, &bad_wins[i]);
	cdn_scaler_free(&s);
	free(in); free(out);

	/* Non-finite zoom bounds/defaults and non-finite face boxes stay finite. */
	struct run r;
	cdn_framer_init(&r.f, NULL, 1920, 1080, NAN, INFINITY, NAN, NAN);
	cdn_framer_step(&r.f, 1000000000ull, &r.w);
	CHECK(isfinite(r.w.x) && isfinite(r.w.y) && isfinite(r.w.w) && isfinite(r.w.h));
	CHECK(r.w.w == 1920 && r.w.h == 1080);

	run_init(&r, 0);
	struct cdn_window baseline = r.w;
	const struct cdn_face bad_faces[] = {
		{ NAN, 0.3f, 0.1f, 0.1f, 0.95f },
		{ 0.3f, INFINITY, 0.1f, 0.1f, 0.95f },
		{ 0.3f, 0.3f, INFINITY, 0.1f, 0.95f },
		{ 0.3f, 0.3f, 0.1f, INFINITY, 0.95f },
		{ 0.3f, 0.3f, 0.1f, 0.1f, INFINITY },
	};
	for (unsigned i = 0; i < 12; i++)
		run_frame(&r, bad_faces, (unsigned)(sizeof(bad_faces) / sizeof(bad_faces[0])), i);
	CHECK(isfinite(r.w.x) && isfinite(r.w.y) && isfinite(r.w.w) && isfinite(r.w.h));
	CHECK(fabs(r.w.x - baseline.x) < 1e-6 && fabs(r.w.w - baseline.w) < 1e-6);

	/* hits saturates at UINT32_MAX instead of wrapping back to 0. */
	run_init(&r, 0);
	const struct cdn_face ok_face = { 0.30f, 0.30f, 0.06f, 0.11f, 0.95f };
	r.f.hits = UINT32_MAX;
	r.pts += FRAME_NS;
	cdn_framer_faces(&r.f, &ok_face, 1, r.pts);
	CHECK(r.f.hits == UINT32_MAX && r.f.have_faces == 1 && r.f.last_face == r.pts);

	/* NULL and uninitialized scaler/framer arguments must not crash. */
	cdn_framer_faces(&r.f, NULL, 3, r.pts);
	CHECK(r.f.hits == 0);
	cdn_framing_params_default(NULL);
	cdn_framer_init(NULL, NULL, 1920, 1080, 1, 3, 1.5f, 0);
	cdn_framer_reset(NULL);
	cdn_framer_faces(NULL, &ok_face, 1, r.pts);
	cdn_framer_step(NULL, r.pts, &r.w);
	cdn_framer_step(&r.f, r.pts, NULL);
	cdn_framer_goal(NULL, &r.w);
	cdn_framer_goal(&r.f, NULL);
	CHECK(cdn_scaler_init(NULL, 64, 48) != 0);
	cdn_scaler_free(NULL);
	struct cdn_scaler uninit = { 0 };
	uint8_t dummy_in[64 * 48 * 3 / 2] = { 0 }, dummy_out[64 * 48 * 3 / 2] = { 0 };
	const struct cdn_window valid_win = { 0, 0, 64, 48 };
	cdn_nv12_crop_scale(&uninit, dummy_in, dummy_out, &valid_win);
	cdn_nv12_crop_scale(NULL, dummy_in, dummy_out, &valid_win);
}

int main(void)
{
	test_identity();
	test_linear();
	test_square();
	test_default();
	test_step();
	test_jitter();
	test_overshoot();
	test_lost();
	test_manual_and_limits();
	test_tight_zoom_headroom();
	test_desk_distance();
	test_desk_dead_zones();
	test_nonfinite_and_bounds();
	if (failures) fprintf(stderr, "%d failures\n", failures);
	return failures != 0;
}
