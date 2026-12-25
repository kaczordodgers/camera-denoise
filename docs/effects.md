# Per-stream video effects

Background blur/replacement and auto-framing are user choices. Every exported
output starts with both effects off. Installing the model backend or selecting
a board never enables an effect.

For a call that needs its own controls, start a named filter instance:

```sh
aurora-camera-denoise --stream work-call
```

Select the camera named `<camera name> / work-call` in the calling application.
Its node name is `aurora_camera_denoise.work-call.<source node name>`. A second
instance, e.g. `--stream personal-call`, has separate controls and history.
Named outputs have priority zero so they do not change the default camera.
All clients attached to the **same** output see that output's choices; use
separate named outputs for different calls. The underlying camera still owns
its physical format constraints. User stream names use 1–48 letters, digits,
underscores or hyphens.

Use `--ctl` to query or toggle effects on the default camera output (or a
named `--stream NAME` output) over PipeWire:

```sh
# Query capabilities and current effect state (framing.supported, framing, zoom, background)
aurora-camera-denoise --ctl status

# Enable, disable, or toggle Center Stage auto-framing
aurora-camera-denoise --ctl framing=on
aurora-camera-denoise --ctl framing=toggle
aurora-camera-denoise --ctl framing=off

# Fixed zoom while continuing to center on detected faces, or return to auto zoom
aurora-camera-denoise --ctl framing=on,zoom=2.0
aurora-camera-denoise --ctl zoom=auto

# Background blur or replacement on a named stream
aurora-camera-denoise --stream work-call --ctl background=blur
aurora-camera-denoise --stream work-call --ctl background=replace:/path/to/background.png
aurora-camera-denoise --stream work-call --ctl background=off,framing=off
```

You can also inspect and set the same `Props` parameter directly with `pw-cli`
or `pw-dump` (standard PipeWire stream controls, not environment or kernel
tuning variables):

```sh
# Background blur only
pw-cli set-param NODE_ID Props '{ params = [ "camera.background" "blur" ] }'

# Replace with a user-owned image. The filter runs as this user.
pw-cli set-param NODE_ID Props '{ params = [ "camera.background.path" "/path/to/background.png" "camera.background" "replace" ] }'

# Automatic face-driven framing (on a supported board)
pw-cli set-param NODE_ID Props '{ params = [ "camera.framing" true "camera.zoom" 0.0 ] }'

# User-selected fixed zoom, while continuing to center on detected faces
pw-cli set-param NODE_ID Props '{ params = [ "camera.framing" true "camera.zoom" 2.0 ] }'

# Disable both. This releases the model worker and restores direct output.
pw-cli set-param NODE_ID Props '{ params = [ "camera.background" "off" "camera.framing" false ] }'

pw-cli enum-params NODE_ID Props
```

Control transactions are validated completely before applying any change.
Unknown/malformed controls, unsupported framing, out-of-range zoom, or replacement
without an image path leave the previous choices in place and log a diagnostic.
Settings last for that output's lifetime. `camera.zoom = 0.0` means automatic
zoom; framing starts at the board's default. Both effects can be combined.

The existing `boards.conf`, selected by device-tree compatible, supplies stock
framing capability and zoom bounds. The 12 MP ultra-wide front sensor
(`[sensor:imx958-uw]`, and J616s for kernels without the sensor attribute) has
`framing-supported = true`, zoom 1.0–3.0 and default 1.5, from the stream
geometry (see the comment in `boards.conf`). J700/Neo and unknown
boards have no framing capability by default. On any board the user can opt in:
`framing-supported = true` and the
`framing-zoom-min`/`-max`/`-default` keys in the `[denoise]` section of
`~/.config/aurora-camera-denoise/denoise.conf` (or `/etc/...`) enable it with
the same validation as board data. Reload an instance with SIGHUP after editing
the config; capabilities update while each stream's effects remain opt-in.
On a narrower sensor, configure the range to match the available field of view.
Node properties `camera.framing.supported` and `camera.zoom.min`,
`camera.zoom.max`, `camera.zoom.default` expose this capability to UIs. No
framing calibration was taken from private files. Denoise controls and board
thresholds continue to use their established config.

## Framing plugin (Center Stage)

The project builds its own framing plugin,
`<libdir>/aurora-camera-denoise/libaurora-camera-framing.so`, when OpenCV 4.8+
(with `dnn` and `objdetect`) is available at build time (`-Dframing=auto`, the
default; `enabled` requires it, `disabled` skips it). It installs the YuNet
face model (MIT, OpenCV model zoo, see `data/framing/README.md`) to
`<datadir>/aurora-camera-denoise/framing/`.

- Faces are detected on a 320 px wide copy of the luma, at most 10 times a
  second, on a thread of its own, so a frame never waits for the network.
- The target is the union of all confident faces widened to head and shoulders,
  with the output's aspect ratio; automatic zoom stays within the board's
  `framing-zoom-min`/`-max`. Near the camera, where head and shoulders no longer
  fit, it stays at `framing-zoom-default`, or as much of it as shows the whole
  faces with their headroom, so there is room to follow. A non-zero
  `camera.zoom` fixes the zoom and keeps the people centred (or the frame centre
  when nobody is seen).
- The window follows with a critically damped spring, speed limited and with a
  dead zone, so detector noise and small head movements do not move the
  picture and it never swings past the target. Two seconds without a face eases
  back to the default zoom at the frame centre.
- The window is cropped from the delivered wide frame and scaled back to the
  stream size (NV12). While the framing window is panning or zooming, it uses
  the 1/256-pixel CPU bilinear scaler for smooth sub-pixel motion; once the
  window settles and a V4L2 M2M multiplanar NV12 scaler with crop selection is
  present (such as `apple-scaler` on M5), it eases smoothly onto the nearest
  even-aligned hardware crop and switches to hardware polyphase scaling,
  falling back to CPU when no device is available, a crop falls outside
  hardware bounds, or `CDN_FRAMING_NO_HW_SCALER=1` is set. The kernel ISP
  cannot crop or pan a live stream, so this is digital zoom: higher zoom means
  softer pictures, though the hardware polyphase filter preserves noticeably
  more detail than CPU bilinear.
- All constants are in `struct cdn_framing_params` (`src/framing/framing.h`);
  there are no per-board tables.

It does framing only, and it is the only plugin framing is claimed for: the
companion backend's ABI cannot say whether it frames. Streams with only framing
use this plugin; streams that also ask for background blur or replacement run
the companion backend for the background and then this plugin for the framing,
and frame without the background effect when the backend is not installed.
`camera.framing.supported` is true only where the board data declares framing
and this plugin is installed. Cost on a 1080p
stream: about 3 ms per frame on one x86 core for the crop and scale, and a few
ms per detection on the detector thread.

## Desktop Quick Settings (GNOME)

`gnome-shell/center-stage@aurorasilicon.org/` provides an optional GNOME Shell
Quick Settings toggle (`-Dgnome-extension=true` to install into
`<datadir>/gnome-shell/extensions/center-stage@aurorasilicon.org/`). It queries
and toggles auto-framing through `aurora-camera-denoise --ctl`, refreshes on
enable and whenever Quick Settings opens (no background polling), and stays
hidden on Macs where `framing.supported` is `false`.

## Optional backend and frame ownership

Install `examples/camera-effects` from the `aurora-silicon/omarchy-ane` companion
change, including its audited open models, Python environment and shared libane
runtime. The filter loads `<libdir>/aurora-camera-denoise/libaurora-camera-effects.so`
only after a stream explicitly requests an effect. `src/camera_effects.h` mirrors
the companion backend's ABI v1 exactly.

Model work runs on a non-RT worker with four-slot input/output queues and owned
NV12 buffers. The PipeWire callback copies/submits and takes completed frames;
it neither allocates model state nor waits for inference. A pending output
buffer is returned to PipeWire's free pool. A slow worker drops overloaded
inputs, discards output older than 200 ms and retains original frame timestamps.
It never combines an old mask with a new image. Ordinary dropped frames preserve time-based tracking; timestamp reversals or gaps
over one second reset it.

Effects run after the existing denoiser and are independent of its gain trigger.
Disabling denoise does not disable a chosen effect. Model creation/inference
failure passes the original denoised frame and logs a diagnostic; effects are
visual conveniences, not a privacy boundary. A format change (including matrix
or range), stream restart or control change discards queued results and history.
The worker is joined on teardown; no PipeWire buffer survives a callback.

## Host verification and lead qualification

`BUILD_OUT=/fresh/output bash tools/check-buildbox.sh` builds the full daemon
with warnings as errors, runs the C tests, then uses an isolated PipeWire server
and synthetic NV12 source. The optional host test plugin is built only into that
job's temporary prefix; it injects an inference stall and is never installed by
the project. The fixture checks control round-trips, stream isolation and
unsupported-board rejection, then drives the frame pipeline through a stall.

Target camera, portal/UI selection, real lighting, multi-client negotiation and
ANE behavior remain lead-run qualification. See the companion backend's
`LEAD-TEST-PLAN.md` for acceptance criteria and rollback. No packaged effects
policy, model service preset or target deployment is included here.

## Explicit digital-crop opt-in

A named demo can use `--config /path/to/session.conf`. This replaces the system
and default user settings for that process; packaged board data is still read.
A missing explicit file is an error. CLI mode/backend still take precedence.

To opt into digital face framing on another board, put this in that file:

```ini
[denoise]
framing-supported = true
framing-zoom-min = 1
framing-zoom-max = 6
framing-zoom-default = 1.5
```

This enables a software crop, without lens calibration or a wider field of view.
It does not change packaged board data. Only processes selecting this file gain
the capability; framing itself still requires the per-output Props control.
