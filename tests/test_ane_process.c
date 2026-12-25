// SPDX-License-Identifier: MIT
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int fails;
#define CHECK(c) do { \
	if (!(c)) { \
		fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); \
		fails++; \
	} \
} while (0)

static int mock_ioctl(int fd, unsigned long req, void *arg);

/* A driver whose mmap() fails map_fails times with map_errno, then works. */
static int map_fails, map_errno, map_calls;
static unsigned long slept_us;

static void *mock_mmap(size_t len, int prot, int fd, off_t off)
{
	(void)fd;
	(void)off;
	map_calls++;
	if (map_fails > 0) {
		map_fails--;
		errno = map_errno;
		return MAP_FAILED;
	}
	return mmap(NULL, len, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}

static inline int mock_usleep(unsigned int us)
{
	slept_us += us;
	return 0;
}

static int mock_glob(glob_t *g)
{
	static char node[] = "/dev/null";
	static char *nodes[] = { node };

	g->gl_pathc = 1;
	g->gl_pathv = nodes;
	return 0;
}

#define ioctl mock_ioctl
#define mmap(addr, len, prot, flags, fd, off) mock_mmap(len, prot, fd, off)
#define usleep mock_usleep
#define glob(pattern, flags, err, g) mock_glob(g)
#define globfree(g) ((void)(g))
#include "../src/ane/backend_ane.c"
#undef ioctl
#undef mmap
#undef usleep
#undef glob
#undef globfree

static int mock_ioctl(int fd, unsigned long req, void *arg)
{
	(void)fd;
	if (req == ANE_IOCTL_GET_CAPS) {
		struct ane_get_caps *caps = arg;

		caps->abi_version = ANE_ABI_V3;
		caps->chip_family = ANE_CHIP_H16;
	} else if (req == ANE_IOCTL_H16_LOAD) {
		struct ane_h16_load *load = arg;

		/* a 6x4 frame: 3x2 grid, 64-byte rows */
		load->surface_count = 2;
		load->surface_size[0] = IN_PLANES * 64 * 2;
		load->surface_size[1] = OUT_PLANES * 64 * 2;
		load->surface_direction[0] = 1;
		load->surface_direction[1] = 2;
	}
	return 0;
}

/* 1 if create() runs in place on that driver, 0 if it copies, -1 on failure */
static int create_in_place(int failures, int error)
{
	struct ane *a;
	int in_place;

	map_fails = failures;
	map_errno = error;
	map_calls = 0;
	slept_us = 0;
	a = ane_create(6, 4, 0);
	if (!a)
		return -1;
	in_place = a->mapped;
	ane_destroy(a);
	return in_place;
}

static void test_map_retry(void)
{
	char root[] = "/tmp/cdn-ane-XXXXXX", dir[64], path[128];

	if (!mkdtemp(root)) {
		CHECK(!"mkdtemp");
		return;
	}
	snprintf(dir, sizeof(dir), "%s/h16g-3x2", root);
	CHECK(!mkdir(dir, 0755));
	for (int i = 0; i <= ANE_SECTIONS; i++) {
		FILE *f;

		snprintf(path, sizeof(path), "%s/%s", dir, i ? section_files[i - 1] : "model.hwx");
		f = fopen(path, "w");
		CHECK(f && fputc(1, f) == 1);
		if (f)
			fclose(f);
	}
	CHECK(!setenv("CDN_ANE_MODEL_DIR", root, 1) && !unsetenv("CDN_ANE_COPY"));

	CHECK(create_in_place(0, 0) == 1);
	CHECK(map_calls == 2 && slept_us == 0);

	/* The engine is parked or another program holds it: try again. */
	CHECK(create_in_place(6, EAGAIN) == 1);
	CHECK(map_calls == 8);

	/* It does not get free: copy, after a bounded wait. */
	CHECK(create_in_place(1000000, EAGAIN) == 0);
	CHECK(slept_us == 250000);

	/* A driver that cannot map: copy at once. */
	CHECK(create_in_place(1, EOPNOTSUPP) == 0);
	CHECK(map_calls == 1 && slept_us == 0);

	for (int i = 0; i <= ANE_SECTIONS; i++) {
		snprintf(path, sizeof(path), "%s/%s", dir, i ? section_files[i - 1] : "model.hwx");
		unlink(path);
	}
	rmdir(dir);
	rmdir(root);
}

int main(void)
{
	/* 6x4 frame -> gw = 3 (< 8), so scalar tail runs even on aarch64 NEON. */
	const int w = 6, h = 4;
	struct ane a;
	uint8_t in_y[6 * 4], in_uv[6 * 2];
	uint8_t out_y[6 * 4], out_uv[6 * 2];
	struct cdn_frame in = { in_y, in_uv, w, h, w, w };
	struct cdn_frame out = { out_y, out_uv, w, h, w, w };
	struct cdn_frame bad_out = { out_y, out_uv, w - 2, h, w, w };

	/* Oversized frame dimensions must be rejected cleanly. */
	CHECK(!ane_create(CDN_MAX_FRAME_DIM + 2, 16, 0));

	memset(&a, 0, sizeof(a));
	a.fd = -1;
	a.gw = w / 2;
	a.gh = h / 2;
	a.row = ((size_t)a.gw * 2 + 63) & ~(size_t)63;
	a.in_size = IN_PLANES * a.row * (size_t)a.gh;
	a.out_size = OUT_PLANES * a.row * (size_t)a.gh;
	a.in = calloc(1, a.in_size);
	a.out = calloc(1, a.out_size);
	CHECK(a.in && a.out);
	for (int i = 0; i < 256; i++)
		a.lut[i] = (_Float16)(i / 255.0f);

	memset(in_y, 100, sizeof(in_y));
	memset(in_uv, 128, sizeof(in_uv));

	/* Output geometry mismatch must be rejected. */
	CHECK(ane_process(&a, &in, &bad_out, NULL, 1.0f) == -EINVAL);

	/* NaN strength must clamp to 0 without float-cast-overflow UB. */
	memset(a.out, 0, a.out_size);
	memset(out_y, 0, sizeof(out_y));
	CHECK(ane_process(&a, &in, &out, NULL, NAN) == 0);
	CHECK(out_y[0] == 100 && out_y[1] == 100);

	/* FP16 NaN and +Inf residuals from the ANE surface must clamp without UB. */
	{
		_Float16 *r0 = plane(a.out, a.row, a.gh, 0);
		_Float16 *r1 = plane(a.out, a.row, a.gh, 1);

		r0[0] = (_Float16)(NAN);
		r1[0] = (_Float16)(INFINITY);
		r0[1] = (_Float16)(-INFINITY);
	}
	CHECK(ane_process(&a, &in, &out, NULL, 1.0f) == 0);
	CHECK(out_y[0] == 0);
	CHECK(out_y[1] == 255);
	CHECK(out_y[2] == 0);

	free(a.in);
	free(a.out);
	test_map_retry();
	printf(fails ? "FAIL\n" : "PASS\n");
	return fails != 0;
}
