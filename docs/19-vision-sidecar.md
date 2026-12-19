# The vision sidecar: encoding images in a process of its own

The vision encoder runs beside the engine, not inside it. One program, `b70-visiond`, owns the vision
weights and the socket; `b70-serve` keeps none of the first and reaches the second over one Unix
socket. This document is the process model, the protocol between the two, and what each failure looks
like from the other side.

## Why a second process

Three things follow from the separation, none of them available in-process:

- **The text process never holds vision weights.** The loader skips `model.visual.*` exactly as it
  does with no vision at all; the sidecar reads them from the snapshot itself. A model's memory plan
  therefore does not grow by the tower's size, and the tower's size can change without touching the
  planner.
- **The sidecar can sit on a different card.** Level Zero enumerates devices per process, so
  `b70-visiond --device N` picks a card in its own view of the machine, independently of the text
  process's device and of its `ZE_AFFINITY_MASK`. A launcher that starts both decides each process's
  cards (and must not hand the text process's `ZE_AFFINITY_MASK` to the sidecar: the mask filters
  what the driver enumerates, so a leaked mask renumbers the sidecar's view too). The handshake
  carries the sidecar's device name, index and memory so the text process can log both placements
  side by side, and so a vision-on memory bar can read the card the *sidecar* is on.
- **A crash is a refused request, not a dead server.** If the sidecar dies, text-only serving is
  untouched - a request without images never consults it - and image requests fail with the
  sidecar's absence named, until it is back.

## Running it

```
b70-serve <model> --vision on --vision-sidecar on        # the server starts and owns the daemon
b70-visiond --socket /run/iais/vision.sock --model <release> [--device N] [--max-pixels N] [--min-pixels N] [--fake]
b70-serve <model> --vision on --vision-sidecar /run/iais/vision.sock   # or connect to a daemon someone else started
```

`--vision-sidecar on` runs the `b70-visiond` beside the `b70-serve` binary on a socket of the
server's own (under `/tmp/b70-visiond-<uid>/`, a directory only this user can enter, so even the
path is out of other users' reach), after `--vision` chose the release and before the
model loads, so a daemon that cannot seat names itself in seconds; the greeting line names the card
the daemon holds and the encoder behind it. With `--vision on` the daemon is started with that same
release as its `--model` and the same `--max-pixels`/`--min-pixels`, so both ends size the same
images. The daemon is the server's child: it takes the server's stdout/stderr and dies with it
(SIGTERM, waited for with a deadline, SIGKILL when the signal is ignored, its socket file removed).
A `--vision-sidecar PATH` daemon is nobody's child:
`b70-serve` greets it or refuses to start naming the socket, and leaves it running when the server
stops - restarting it is the launcher's job, and so are its `--model` and pixel bounds, which must
match the server's flags. `--vision-device N` passes the daemon its `--device`.

The child never inherits `ZE_AFFINITY_MASK`: the driver filters the card enumeration per process, so
an inherited mask would silently decide which card the daemon calls device 0, and `--device` could no
longer seat the sidecar on a card of its own. Every other environment the child keeps as is.
`vision_spawn_test` pins both halves: what the spawned child's environment must not contain, and
that a real spawned daemon reports a real card in the greeting.

`--device` counts the cards in the daemon's own process (default 0); an index past the visible count
is refused at startup, naming the count: `--device 5: GPU index 5 out of range (1 visible)`.
`--fake` keeps Level Zero out entirely - the handshake and encodes are answered without a card, which
is how the protocol is tested on machines that have none. The daemon prints one startup line naming
the socket, the encoder behind it and the card it holds. A daemon is never a service for other
users' processes: it sets its socket file to `0600` before it starts answering, so only the user
who started it can connect.

Two daemons on one socket path is an operator error: the first holds the path and the second
refuses at startup, naming the socket it could not take - and a refusal never unlinks a pathname
it did not bind, so the live daemon keeps every client that connects from then on. A socket file
left by a dead daemon is replaced at bind; a probe that cannot prove the path dead - a socket
whose permissions deny the asking - is refused by name, never replaced.

## The protocol

One blocking `AF_UNIX` `SOCK_STREAM` per client; the daemon serves clients one at a time, the way
`b70-serve` runs its own request loop - the tower encodes one image at a time anyway, so a queue
between two images would only move the wait. The text process matches that: `SidecarClient` holds a
lock over each round trip, so the server's concurrent HTTP threads share the one connection and
wait for the card here rather than in front of it. Every frame is a 16-byte header (magic `BV1`, kind,
flags, sequence, payload length - all little-endian) and a payload. Control payloads are JSON; body
payloads are raw bytes. A payload past 1 GiB is refused by the receiver before it allocates: bf16
feature rows for a 1080p image are about 10 MB, three orders below the cap.

| kind | direction | payload |
|---|---|---|
| `kHelloReq` | client -> | `{protocol}` |
| `kHelloRes` | <- daemon | `{protocol, device: {index, name, vram_bytes}, encoder: {name, hidden, merge, max_tokens}}` |
| `kEncodeReq` | client -> | `{min_pixels, max_pixels}`; the image bytes follow in a `kBodyReq` frame of the same sequence |
| `kBodyReq` | client -> | the encoded image (JPEG, PNG - whatever the decoder accepts) |
| `kEncodeRes` | <- daemon | `{digest, grid_t, grid_h, grid_w, tokens, hidden, cache_hit}`, or `{error}` naming why this image was refused |
| `kBodyRes` | <- daemon | bf16 feature rows `[tokens][hidden]`, little-endian |
| `kPing` / `kPong` | both ways | empty; liveness, answered with the request's sequence |
| `kBye` | client -> | hang up; the daemon keeps listening |

The handshake's `protocol` is 1 and each end refuses the other's number if it differs - the daemon
answers such a greeting with `{error}` alone and serves nothing on that connection - so a version
mismatch fails at the greeting, before a pixel travels. `hidden` and `merge` are what the text process needs to lay a prompt around an image: a
`grid_t x grid_h x grid_w` patch grid yields `grid_t*grid_h*grid_w / merge^2` feature rows of
`hidden` bf16 columns. The `digest` is what the tower saw - the grid and the bf16 patches
(`vision/image.h`) - bit for bit the value the in-process tower hands the prefix cache, so an
image's tokens replay whichever process encoded it; the stand-in, whose features are drawn from
the bytes sent, reports the sha256 of those. Each daemon keys its own feature cache separately.

A refusal (`{error}`) is per-image and keeps the connection; a protocol fault - bad magic, a
truncated frame, a kind out of range - drops only that connection, and the daemon says so on its
log and keeps serving.

## What is here today

`--vision on` with `--vision-sidecar` runs the whole vision path in the daemon: it loads that
release's tower (`model.visual.*`, `runtime/vision/vision_tower.h`) and its image preprocessor
(`vision/image.h`), and the text process loads no vision weights. An image request reaches
`cli::SidecarVisionSide`, which takes the data URL off its base64 and sends the bytes; the daemon
preprocesses, encodes and answers with the feature rows - the same code, and the same digest of
the grid and the patches, as the in-process `cli::VisionSide`, so an image's prefix-cache keys and
the disk cache's namespace are the same whichever process encoded it. A daemon whose handshake
names another width or merge side than the served model's is refused at startup, naming both. The
memory plan keeps the tower's `planned_bytes` off card 0 either way - that arithmetic comes from
the config alone and is exactly what the daemon allocates, on whatever card it sits; a daemon on
another card therefore costs card 0 a slightly smaller KV cache, never an overflow.

The stand-in encoder stays for what it is for: `--fake`, and a daemon started without `--model`,
answer with a deterministic grid (1x4x4, four rows after the 2x2 merge, 64 bf16 columns, an LRU of
eight results) - what lets `vision_sidecar_test` pin the whole round trip byte for byte on a
machine with no card and no weights. A `--vision on` server refuses such a daemon at startup: the
handshake's encoder name says which is which.

## Failure semantics

| event | text process | sidecar |
|---|---|---|
| sidecar not up at startup | `--vision-sidecar on`: it is started and greeted here; a PATH is greeted or refused - starting that daemon first is the launcher's | - |
| sidecar dies mid-run | text requests are untouched; image requests fail, naming the loss, until `reconnect()` succeeds | a new daemon replaces its socket file and answers |
| image refused (undecodable, past the pixel bounds, bounds wider than the daemon was sized for) | the request fails with the daemon's own words | the connection and the cache stay intact |
| protocol fault on one connection | that client reconnects | logged, dropped; other clients unaffected |

Testing the two-card placement (text on one card, sidecar on another) needs two cards; the handshake,
the out-of-range refusal and the per-process device view are all covered on one card, and
`vision_sidecar_test --fake` covers the rest with no card at all.
