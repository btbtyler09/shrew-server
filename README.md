<pre align="center">
 _____ _                           _____
/  ___| |                         /  ___|
\ `--.| |__  _ __ _____      __  \ `--.  ___ _ ____   _____ _ __
 `--. \ '_ \| '__/ _ \ \ /\ / /   `--. \/ _ \ '__\ \ / / _ \ '__|
/\__/ / | | | | |  __/\ V  V /   /\__/ /  __/ |   \ V /  __/ |
\____/|_| |_|_|  \___| \_/\_/    \____/ \___|_|    \_/ \___|_|
</pre>

<p align="center">
  <img src="static/Shrew.png" alt="Shrew" width="300">
</p>

<p align="center">
  <strong>Document to clean markdown using Vision Language Models</strong><br>
  PDF, images, and office docs &rarr; structured markdown + metadata + semantic chunks
</p>

Each page of a PDF, image or office document becomes an image, and a vision language model (VLM) transcribes the image. The result is clean markdown with LaTeX math, tables, figures and document structure. The text of spreadsheets, CSV, text files and mails is read directly from the file. You can also get structured JSON: metadata, a summary and semantic chunks for RAG.

Supported input: **PDF**, **images** (PNG, JPG, TIFF, BMP, WebP, GIF), **office documents** (DOCX, PPTX, DOC, PPT, ODT, ODP), **spreadsheets** (XLSX, XLSM, XLS, ODS, CSV), **text files** (TXT, MD, RTF, HTML) and **mails** (EML, MSG).

## Using with shrew-ocr-preview (recommended)

The default structured pipeline is for
[**shrew-ocr-preview**](https://huggingface.co/btbtyler09/shrew-ocr-preview) —
our per-page document-understanding model. **All of the input contract of the
model is on the server**: glyph-routed bucket preprocessing, the
`structured_extraction` sentinel request shape, the model's tested decode
recipe (two sampled attempts with a presence penalty — see "Decode recipe"), the streaming repetition guard, schema gates with coercion checks,
and multi-page assembly. You do not hand-build any of the model card's
preprocessing. Set `VLM_URL` to a vLLM server that serves the model. Then POST documents:

> **Which model version?** The default model contract is **v0.6** (`SHREW_CONTRACT=v0.6`). `v0.6` behaves exactly like `v0.5` (same
> prompts, decode settings and gates); the name follows the model release. The
> round name `r09` is accepted and means `v0.6`. To serve a v0.5 model, set
> `SHREW_CONTRACT=v0.5`. To serve a v0.4 or v0.4.1 model, set
> `SHREW_CONTRACT=v0.4`. With the wrong contract, pages fail or are empty. A banner at
> startup names the active contract, and with v0.5 and v0.6 `/health` shows it as `contract`. Benchmark scores for each model version are on the
> [model card](https://huggingface.co/btbtyler09/shrew-ocr-preview).

```bash
# 1. Serve the model (bf16 or the GPTQ-8bit variant) with vLLM per its model card
vllm serve btbtyler09/shrew-ocr-preview --revision v0.5 --trust-remote-code \
  --served-model-name shrew-ocr-preview \
  --max-model-len 32768 --limit-mm-per-prompt '{"image":1}' --no-enable-prefix-caching

# 2. Run shrew-server against it
VLM_URL=http://localhost:8000 VLM_MODEL=shrew-ocr-preview shrew serve

# 3. Convert
curl -X POST localhost:8080/v1/convert -F file=@doc.pdf -F pipeline_mode=structured

# Or get the structured markdown directly (text/markdown response)
curl -X POST localhost:8080/v1/convert -F file=@doc.pdf -F format=markdown
```

Serve the v0.5 model with `--max-model-len 32768`: each request stays inside the
30,000-token budget of the model. `/health` shows `degraded` when the served context is
below 30,000.

No vLLM? A fully self-contained stack (llama.cpp serving the
[Q8_0 GGUF](https://huggingface.co/btbtyler09/shrew-ocr-preview-GGUF) +
shrew-server) runs on a single ≥12 GB NVIDIA GPU. This stack has the **v0.5** GGUF files
(revision `v0.5`) and uses the `v0.5` contract. On this stack, no token usage is available
during streaming. A runaway answer stops at the 60,000-character limit, not at the
output-token limit:

```bash
cd docker
docker compose -f docker-compose.yml -f docker-compose.ocr.yml up -d --build
curl -X POST localhost:8080/v1/convert -F file=@doc.pdf
```

Both the bf16 and GPTQ-8bit model variants work unchanged (the server
works with each model server; use the serving flags of the model card for your
variant). The legacy multi-stage pipeline below (tuned for **Qwen 3.5**) remains
available via `pipeline_mode=vlm`.

## Architecture

The default (structured) pipeline is two pieces — this server and one model:

```mermaid
graph LR
    Client["Client"]
    Server["Shrew Server :8080<br><small>FastAPI · rasterize · buckets · gates · assembly</small>"]
    VLM["shrew-ocr-preview<br><small>vLLM / llama.cpp — you serve it</small>"]

    Client -- "document" --> Server
    Server -- "bucket-fitted page images<br>(sentinel request shape)" --> VLM
    VLM -- "structured JSON per page<br>(chunks · figures · tables · bboxes)" --> Server
    Server -- "markdown + assembled structured JSON" --> Client
```

All steps around the model are on the server: rasterization, glyph-routed
bucket preprocessing, the request contract, tuned decoding with a
schema-enforced retry tier, the streaming repetition guard, schema/coercion
gates, multi-page assembly (chunk provenance, cross-page table continuation),
and figure/table cropping from the hires renders. One model call per page.

A **legacy multi-stage pipeline** (any transcription VLM such as Qwen 3.5 +
an optional small Doc Processing model with a LoRA adapter, plus the heron-101
figure detector) remains available via `pipeline_mode=vlm` /
`pipeline_mode=conventional`; the legacy Docker variants below serve it.

## Quick start

### Bare metal

```bash
pip install .[server,figures]

# Set the address of your model server with shrew-ocr-preview (see the quickstart above)
VLM_URL=http://localhost:8000 VLM_MODEL=shrew-ocr-preview shrew serve

# Convert a document
curl -X POST localhost:8080/v1/convert -F file=@doc.pdf
```

**Install extras:**

| Extra | What it adds | Without it |
|-------|-------------|------------|
| `server` | FastAPI HTTP server (`shrew serve`) | CLI-only (`shrew convert`) |
| `figures` | Figure detection via heron-101 layout model (pulls PyTorch) — **legacy pipeline only**; the figure and table crops of the structured pipeline come from the bboxes of the model, without this extra | No figure crops in legacy mode |

With `pip install .`, you get the CLI without figure detection. `pip install .[server,figures]` is the full install.

**Minimal server install (no PyTorch).** The default structured pipeline needs
only `pip install .[server]`: 48 packages, about 240 MB. The `figures` extra
(PyTorch, transformers, the layout model) is used by the legacy
`pipeline_mode=vlm` / `conventional` only. Nothing is downloaded at run time:
the tokenizer the v0.5 token budget needs ships inside the package
(`app/data/`). `docker/requirements.lock` pins the versions the release image
was tested with (`pip install -c docker/requirements.lock .[server]`).

`VLM_MODEL` must equal the name the model server serves the model under
(vLLM `--served-model-name`); the server does not depend on the name otherwise.

System packages: **LibreOffice** (writer, calc, impress) converts office
documents and spreadsheets and is needed only for those inputs (the server
calls the `libreoffice` binary). **Fonts for each script in your documents** are
needed too: LibreOffice leaves out letters that no font has, and the text is then
lost without an error. Install Liberation, and Noto for the other scripts (Debian
and Ubuntu: `fonts-liberation fonts-noto-cjk fonts-noto-core`). `fc-list :lang=ja`
must not be empty; the same holds for `zh-cn`, `ko`, `ar`, `th` and `hi`. Copy
`docker/59-shrew-fonts.conf` to `/etc/fonts/conf.d/`: with it, the Noto fonts do not
change the pages of English documents. PDF rendering (pdfium) and OpenCV come from
the Python wheels.

**The OpenCV wheel of PyPI has parts with known vulnerabilities.** `pip install` brings
`opencv-python-headless` with its own FFmpeg (CVE-2026-135736 and CVE-2026-135743,
critical, repaired in FFmpeg 9.1) and its own OpenSSL 1.1.1, which has no support any more.
The newest wheel on 2026-12-25, 5.1.0.95, has them too. Only `core` and
`imgproc` are used, and no video is opened. Our Docker image has a small OpenCV without
these parts. To have it without Docker, make the wheel (cmake, ninja, a C++ compiler and the
header files of Python and zlib are needed) and install it before the server:

```bash
pip install -c docker/requirements.lock numpy wheel
sh docker/build_opencv.sh wheels
pip install -c docker/requirements.lock wheels/*.whl
pip install -c docker/requirements.lock .[server]
```

### Alpine / musl

Every dependency has a musl wheel or is pure Python except
`opencv-python-headless`. The recipe below builds a small OpenCV with
`docker/build_opencv.sh` (some minutes) and does not install Alpine's `py3-opencv`. An image
must have only one OpenCV: if you have your own build, or want Alpine's package, see
"Another OpenCV" below.

**1. Get the source of the release.** All commands below run in this folder.

```bash
git clone --branch v0.7.0 --depth 1 https://github.com/btbtyler09/shrew-server
cd shrew-server
```

**2. Write `Dockerfile.alpine`** (complete, with a user without rights):

```dockerfile
# OpenCV with only what the server needs, without FFmpeg.
FROM alpine:3.25 AS opencv
WORKDIR /src
COPY docker/requirements.lock docker/build_opencv.sh ./
RUN apk add --no-cache python3-dev py3-pip cmake samurai g++ linux-headers zlib-dev \
 && python3 -m venv /build && . /build/bin/activate \
 && pip install --no-cache-dir -c requirements.lock numpy wheel && sh build_opencv.sh /wheels

# The server. pip is only in this stage: the finished image does not need it.
FROM alpine:3.25 AS server
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY docker/requirements.lock docker/
COPY app/ app/
COPY --from=opencv /wheels /wheels
RUN apk add --no-cache python3 py3-pip libstdc++ && python3 -m venv /venv \
 && /venv/bin/pip install --no-cache-dir -c docker/requirements.lock /wheels/*.whl \
 && /venv/bin/pip install --no-cache-dir -c docker/requirements.lock ".[server]" \
 && /venv/bin/pip check && /venv/bin/pip uninstall -y pip

FROM alpine:3.25
COPY docker/59-shrew-fonts.conf /etc/fonts/conf.d/
# The font-noto packages: without them, text in Chinese, Japanese, Korean, Arabic, Thai
# and Hindi is lost from office files. For other scripts see `apk search font-noto`.
# `touch`, in the same RUN as `apk add`: some builders save the times of folders in whole
# seconds only. Without it, the font cache is then not valid: fc-list prints an error, and
# office files take longer.
RUN apk upgrade --no-cache \
 && apk add --no-cache python3 libstdc++ libgcc \
        libreoffice-writer libreoffice-calc libreoffice-impress ttf-liberation \
        font-noto-cjk font-noto-arabic font-noto-thai font-noto-devanagari \
 && find /usr/share/fonts -type d -exec touch -d "$(date '+%F %T')" {} + && fc-cache -f \
 && cd /usr/lib/libreoffice/program && rm -f libavmediagst.so libavmediagtk.so libavmediaqt6.so \
 && rm -rf /usr/lib/gstreamer-1.0 /usr/libexec/gstreamer-1.0
# Deleted: the media player parts of LibreOffice and the plugins of GStreamer. Shrew
# needs no media player.
COPY --from=server /venv /venv

ENV SHREW_SCRATCH_DIR=/scratch/shrew
USER 10001:10001
EXPOSE 8080
CMD ["/venv/bin/shrew", "serve"]
```

**3. Build and start.** The document folders are in RAM (`--tmpfs`). Without `/scratch`, the
start fails.

```bash
docker build -f Dockerfile.alpine -t shrew-server:0.7.0-alpine .
docker run -d --name shrew -p 8080:8080 \
  --read-only --cap-drop ALL --security-opt no-new-privileges \
  --memory 16g --memory-swap 16g \
  --tmpfs /scratch:size=4g,mode=1777 --tmpfs /tmp:size=1g,mode=1777 \
  -e VLM_URL=http://<model server>:8000 -e VLM_MODEL=<served name> \
  shrew-server:0.7.0-alpine
```

- **Docker installed as a snap:** the container may not start with
  `--security-opt no-new-privileges` ("operation not permitted"). Then leave this option out.
- **A model server with a key:** `-e VLM_API_KEY=...`.
- **A model server with a certificate of your own CA:** mount the CA file and name
  it: `-v /path/ca.pem:/ca.pem:ro -e REQUESTS_CA_BUNDLE=/ca.pem`.
- **An older model:** set `SHREW_CONTRACT` (see the note at the top).

**4. Check the image.**

```bash
curl -s localhost:8080/health          # "server_version": "0.7.0" and "status": "ok"
docker exec shrew apk info -e -v glib gstreamer  # glib-2.88.4-r1, gstreamer-1.28.9-r0 or newer: CVE-2026-58016 and CVE-2026-111183 are repaired there
docker exec shrew sh -c 'for l in ja zh-cn ko ar th hi; do echo $l $(fc-list :lang=$l | wc -l); done'   # no 0
docker exec shrew sh -c 'find / -name "libavmedia*" ! -name libavmedialo.so; find /usr -path "*/gstreamer-1.0/*.so"' 2>/dev/null   # nothing
docker exec shrew find / -name 'libavcodec*' 2>/dev/null   # nothing: no FFmpeg
grype shrew-server:0.7.0-alpine --only-fixed --fail-on critical
trivy image --severity HIGH,CRITICAL shrew-server:0.7.0-alpine     # the same with Trivy
```

The OpenCV build prepares the page for the model, so it must give the same
image as the release. This prints `B1 17.0 dd925c64e07f250d`:

```bash
docker exec -i shrew /venv/bin/python - <<'EOF'
import hashlib, numpy as np
from PIL import Image
from app.preprocess import glyph_height, prepare_image_bucketed
r, page = np.random.RandomState(7), np.full((2200, 1700), 255, np.uint8)
for y in range(100, 2100, 40):
    for x in range(100, 1600, 14):
        page[y:y + 17, x:x + 9] = np.where(r.rand(17, 9) < 0.6, 0, 255)
height = glyph_height(Image.fromarray(page))
image, bucket = prepare_image_bucketed(Image.fromarray(page), height)
print(bucket, height, hashlib.sha256(image.tobytes()).hexdigest()[:16])
EOF
```

Another value shows that the pages for the model differ from the tested pages. The
server works, but compare its results with the release image before you trust them.

**Another OpenCV.** Alpine's package saves the build, but it brings FFmpeg and more libraries
into the image. For it, or for an OpenCV of your own, change the Dockerfile in three places:

- Leave out the stage `opencv` and the line that copies `/wheels`.
- Add `py3-opencv` to the last `apk add`, or copy your `cv2` into the site-packages of the
  system Python (`/usr/lib/python3.14/site-packages`).
- Replace the `RUN` that makes `/venv` by the one below. The environment must see the OpenCV
  of the system, and pip must not look for `opencv-python-headless`:

```dockerfile
RUN apk add --no-cache python3 py3-pip libstdc++ && python3 -m venv --system-site-packages /venv \
 && /venv/bin/pip install --no-cache-dir -c docker/requirements.lock \
        requests Pillow "pypdfium2>=5.6,<6" "pypdf>=7.4.2,<8" beautifulsoup4 markdownify olefile openpyxl \
        numpy tokenizers fastapi "uvicorn[standard]" python-multipart sse-starlette \
 && /venv/bin/pip install --no-cache-dir --no-deps . && /venv/bin/pip uninstall -y pip
```

An OpenCV of your own needs only the modules `core` and `imgproc` and the
Python binding; no image formats, no GUI, no video. Build it against numpy 2, the version
line in `docker/requirements.lock`.

**What was tested** (12-2026, Python 3.14): 37 files (PDF, scan, picture, Word, PowerPoint,
Excel, OpenDocument, mail, text; slides with video and sound). With the recipe above on
Alpine 3.25 and on 3.24, and with Alpine's own OpenCV 4.13.0 on 3.25, each request to the
model is the same, byte for byte. For 35 of the files it is also the same as from the release
image. The other two are slides with a video or a sound; Alpine has another LibreOffice
version. For Alpine 3.24, write 3.24 in the
three lines with `FROM`; it has no repair for CVE-2026-111183 in GStreamer.

Document bytes (uploads, per-request work files) go only to the RAM-only
`SHREW_SCRATCH_DIR`; `shrew-concurrency/` and `shrew-telemetry/` (no document content) go to
the system temp dir or `SHREW_TELEMETRY_DIR`. See [Data handling](#data-handling).

### Docker

```bash
cd docker
cp .env.example .env
# Edit .env — set VLM_URL and VLM_MODEL

# Server only (connects to your external VLM)
docker compose -f docker-compose.yml up -d --build

# Server + Doc Processing model on NVIDIA GPU
docker compose -f docker-compose.yml -f docker-compose.cuda.yml up -d --build

# View logs
docker compose -f docker-compose.yml -f docker-compose.cuda.yml logs -f
```

Other GPU variants: replace `docker-compose.cuda.yml` with `docker-compose.rocm.yml` (AMD) or `docker-compose.vulkan.yml` (Vulkan).

## Docker deployment

### Container variants

| Variant | Dockerfile | Base image | Purpose |
|---------|-----------|------------|---------|
| **server** | `Dockerfile.server` | `ubuntu:26.04` (Python 3.14) | Shrew API + figure detection + LibreOffice |
| **ocr-cuda** | `Dockerfile.ocr-cuda` | `ghcr.io/ggml-org/llama.cpp:server-cuda` | **shrew-ocr-preview Q8_0** (structured pipeline) on NVIDIA GPU |
| **cuda** | `Dockerfile.cuda` | `ghcr.io/ggml-org/llama.cpp:server-cuda` | Legacy Doc Processing model on NVIDIA GPU |
| **rocm** | `Dockerfile.rocm` | `ghcr.io/ggml-org/llama.cpp:server-rocm` | Legacy Doc Processing model on AMD GPU |
| **vulkan** | `Dockerfile.vulkan` | `ghcr.io/ggml-org/llama.cpp:server-vulkan` | Legacy Doc Processing model on any Vulkan GPU |

The **server** container always runs. For the default structured pipeline,
pair it with **ocr-cuda** (`docker-compose.ocr.yml`, see Quick start) or an
external vLLM server with shrew-ocr-preview. The cuda/rocm/vulkan
variants belong to the legacy pipeline.

### Running with Docker Compose

```bash
# Copy environment template
cp docker/.env.example docker/.env

# Server only — no local Doc Processing model, main VLM handles everything
docker compose -f docker/docker-compose.yml up server

# NVIDIA GPU
docker compose -f docker/docker-compose.yml -f docker/docker-compose.cuda.yml up

# AMD GPU (ROCm)
docker compose -f docker/docker-compose.yml -f docker/docker-compose.rocm.yml up

# Any GPU (Vulkan — NVIDIA, AMD, Intel Arc)
docker compose -f docker/docker-compose.yml -f docker/docker-compose.vulkan.yml up
```

### What a build from source needs

- **Files:** `pyproject.toml`, `README.md`, `LICENSE`, `app/` and
  `docker/requirements.lock`. The tokenizer and the orientation detector are in
  `app/`; the Shrew model itself is not in the repository.
- **Network, during the build only:** Docker Hub (`ubuntu:26.04`),
  the Ubuntu mirrors (LibreOffice, fonts), PyPI, and huggingface.co for the
  heron-101 layout model. The legacy pipeline alone uses heron-101 and PyTorch.
  Without them: install `.[server]` in place of `.[server,figures]`, and take out
  the step that downloads the model.
- **At run time** the container needs only the model server (`VLM_URL`). The
  model server has its own requirements (see the quickstart).
- **Name the source in the image:** pass `GIT_SHA` and `VERSION`. The version of
  the server itself is in `app/__init__.py`; `/health` and each answer show it.

```bash
docker build -f docker/Dockerfile.server -t shrew-server:0.7.0 \
  --build-arg GIT_SHA=$(git rev-parse HEAD) --build-arg VERSION=0.7.0 .
```

### Running without Compose

```bash
# Build and run server only
docker build -f docker/Dockerfile.server -t shrew-server .
docker run -p 8080:8080 --read-only \
  --memory 16g --memory-swap 16g \
  --tmpfs /scratch:size=4g,mode=1777 --tmpfs /tmp:size=1g,mode=1777 \
  -e SHREW_SCRATCH_DIR=/scratch/shrew \
  -e VLM_URL=http://host.docker.internal:8000 \
  -e VLM_MODEL=shrew-ocr-preview \
  shrew-server

# Build and run Doc Processing model separately (CUDA example)
docker build -f docker/Dockerfile.cuda -t doc-processing .
docker run -p 8000:8000 --gpus all doc-processing
```

### Environment variables

Configure in `docker/.env` or pass with `-e`:

| Variable | Description | Default |
|----------|-------------|---------|
| `VLM_URL` | URL of your main VLM for page transcription | `http://localhost:8000` |
| `VLM_MODEL` | Model name at VLM_URL. If it is not set, the first model of the model server is used. If the model server does not answer when Shrew starts, Shrew asks it again. | — |
| `VLM_API_KEY` | API key for the VLM server (necessary for OpenRouter) | — |
| `VLM_CONCURRENCY` | Max in-flight VLM calls **across all uvicorn workers combined** (cross-process flock gate) | `4` |
| `PIPELINE_CONCURRENCY` | Max concurrent document pipelines **per uvicorn worker** (one gate shared by `/v1/convert` and `/v1/convert/stream`). The documents that wait get their turn in the order of arrival | `3` |
| `SHREW_SMALL_FILE_MB` | One more place **per uvicorn worker**, only for a file up to this size in MB. So a small file does not wait for minutes behind long documents. Its pages are drawn beside those of one long document. The number of model calls at once does not change. `0` = no such place | `1` |
| `SHREW_PAGE_MAX_MB` | The most memory in MB that the drawing of one PDF page may use. A page that needs more is drawn smaller, down to 72 dpi, or not at all; the other pages are converted. `processing_log.page_notes` names it. The smaller one of this value and `SHREW_RASTER_MAX_MB` counts. `0` = no limit | `2048` |
| `SHREW_PAGE_MAX_S` | The same for the processor time of one drawing, in seconds | `30` |
| `SHREW_RASTER_MAX_MB` | The most memory in MB that the drawing of one document may use, and also its conversion by LibreOffice. A document that needs more ends with an error, and the others go on. `0` = no limit | `4096` |
| `SHREW_WORKBOOK_MAX_MB` | The most memory in MB that the reading of one workbook may use. A workbook with more than 5 MB of XML is read in a process of its own. One that needs more ends with an error, and the others go on. `0` = no limit | `4096` |
| `SHREW_WORKBOOK_MAX_S` | The most processor time for it, in seconds. After twice this time on the clock, the reading ends too. `0` = no limit | `1800` |
| `IMAGE_MAX_MB` | The most memory in MB that the reading of a picture file with more than 178,956,970 points may need. A larger one is refused with its size | `1200` |
| `SHREW_MEM_LIMIT` | Docker Compose only: the memory limit of the container, with its tmpfs. For a container with `6g`, set `SHREW_RASTER_MAX_MB=2500` and `SHREW_WORKBOOK_MAX_MB=2500`: two such processes can run at the same time. When the values do not fit, the server says so in its log at the start | `16g` |
| `SHREW_VLLM_URL` | URL of Doc Processing model (set automatically by compose) | — |
| `SHREW_ASYNC_STAGE3` | Run extraction tasks in parallel (set automatically by compose) | — |
| `VLM_TIMEOUT_MARGIN` | Multiplier for adaptive timeout threshold (for example `1.5` = 50% above observed max) | `1.5` |
| `SECTION_MAX_TOKENS` | Max tokens per section for semantic chunking | `6000` (`9000` with the Docker Compose files) |
| `DOCLING_DEVICE` | Figure detection accelerator: `auto`, `cpu`, `cuda` | `auto` |
| `SHREW_HOST` | Server bind address | `0.0.0.0` |
| `SHREW_PORT` | Server bind port | `8080` |
| `SHREW_WORKERS` | Uvicorn worker count | `1` |
| `LOG_LEVEL` | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` |
| `SHREW_DOC_SUMMARY_MAX_CHARS` | Hard budget for the document `summary`, in **characters** (structured mode) | `4000` |
| `SHREW_DOC_SUMMARY_MODE` | How a multi-page document's `summary` is built (structured mode) — see below | `deterministic` |
| `SHREW_DOC_SUMMARY_BLOCK_CHARS` | `contract_sos` block size in characters (the model's trained text-page bound; larger values are clamped to the context capacity and logged) | `11000` |
| `SHREW_DOC_SUMMARY_CONCURRENCY` | `contract_sos` block calls in flight per level | `4` |
| `SHREW_DOC_SUMMARY_LONG_DOC_PAGES` | Above this many pages, `deterministic` uses abstract-labelled pages only (reference manuals label body pages "introduction") | `30` |
| `SHREW_CONTRACT` | Model contract: `v0.6`, `v0.5` or `v0.4` (the model's release line; `r09` = `v0.6`). Also a per-request form field `contract` — see "Model contracts" | `v0.6` |
| `SHREW_CONTRACT_ALIASES` | Extra names accepted for a contract, for example `old=v0.4,new=v0.5` (for older tooling) | — |
| `SHREW_FIGURE_CHECK` | v0.5: ask the model whether each figure crop is a real figure or a page artifact, and drop artifacts | `1` |
| `SHREW_MISSING_TEXT` | Compare each page with the file's own text: `add` puts a missing line at the end of its page, `report` only names it, `0` = no check | `add` |
| `SHREW_HEADING_FIX` | v0.5: let the model repair heading levels over the document outline | `1` |
| `SHREW_AUTO_ROTATE` | turn sideways or upside-down pages upright before the VLM call (orientation detector CNN v4, confidence threshold 6.366, fixed; the detected turn is written to `processing_log.pages[].orientation`); `0` = off | `1` |
| `SHREW_FILLER_MAX_RUN` | Sent as `vllm_xargs {"filler_max_run": N}` on every structured page. A vLLM server with the `shrew-vllm-filler-ban` plugin blocks the (N+1)-th dot in a dot-leader run; a server without the plugin ignores the field. `0` = not sent. **Plugin pin: `shrew-vllm-filler-ban` v0.1.1 (commit 629889b0, home GitLab `btbtyler09/shrew-vllm-filler-ban`).** | `3` |
| `SHREW_LATEX_WRAP` | v0.5: wrap bare LaTeX in math delimiters (`SHREW_LATEX_WRAP_MIXED=inline\|display`) | `1` |
| `SHREW_V05_TOKEN_BUDGET` | v0.5: prompt + image + output tokens per request (the model's trained budget) | `30000` |
| `SHREW_V05_TEXT_PAGE_TOKENS` | v0.5: text-page bound in tokens (next to the 11,000-character bound) | `3500` |
| `SHREW_V05_OUTPUT_TOKEN_CUT` | v0.5: runaway cut in output tokens, JSON by tile bucket, for example `{"B1": 25500}` | `{"B0":6500,"B1":25500,"B2":29500,"B3":26500,"text":7000}` |
| `SHREW_V05_STREAM_USAGE` | v0.5: ask the model server for token usage on the stream (`0` = cut by characters only) | `1` |
| `SHREW_V05_STRIP_DATA_URIS` | v0.5: replace embedded base64 `data:` payloads in text input with `[payload removed]` | `1` |
| `SHREW_RAW_DUMP_DIR` | v0.5: append every raw model completion to `<dir>/<doc_id>.jsonl` (diagnostics; off when unset) | — |
| `SHREW_BLANK_INK_MAX` | v0.5: ink bound (fraction of the page darker than its local background) under which a short second attempt on a near-blank page is accepted rather than failed as slop — see "Decode recipe" | `0.0048` |
| `SHREW_TRY1_TEMP` | Sampling temperature of the structured first pass and its same-config re-roll (0 = greedy) — see below | `0.4` |
| `SHREW_TRY1_PP` | Presence penalty of the first pass | `0.3` |
| `SHREW_TRY2_TEMP` | Sampling temperature of the second attempt (0 = greedy) | `0.4` |
| `SHREW_RETRY_PP` | Presence penalty of the second attempt | `0.3` |
| `SHREW_SEED_POLICY` | Seed for sampled attempts: `fixed`, `random`, or an integer — see below | `fixed` |
| `SHREW_TRY2_ENFORCE` | The second attempt keeps schema enforcement; `0` = the second attempt uses the first-pass contract (no grammar) at `SHREW_TRY2_TEMP` and with `SHREW_RETRY_PP` | `0` |
| `SHREW_ABORT_REROLL` | Same-config re-rolls after a repetition stop, before the second attempt | `0` |

**Document summary (structured mode).** Each model call for a page gives a page summary. The
document `summary` is made from the page summaries and is always bounded by
`SHREW_DOC_SUMMARY_MAX_CHARS`, cut on a sentence boundary. When already the first sentence is
longer, the summary is its first words and `...`. A number, an amount or a short form such as
"U.S." is never cut. Single-page
documents return the page summary unchanged. If the document summary cannot be
produced it is returned as `null` (and logged at ERROR) — never as a
concatenation of page summaries; treat `null` as "no summary". The
response's `processing_log.doc_summary.mode_used` says which mode actually
produced it (for example `deterministic_fallback`).

Each number, date and identifier of the summary is looked up in the text of its page, and then in the whole
document. When one is not there, the page is asked again, at most two times and only to the end of its summary
(about a second each). The first new summary without such a value takes the place of the old one. If there is none,
the old one stays, because a value can stand only in a picture. `processing_log.doc_summary` then has
`pages_asked_again` (page numbers) and `values_not_found` (the values of the final summary that do not stand in the
text). These are notes for a program or a person, and never text of the document. The summary of a workbook, and one that
a model wrote from all pages (`model`, `summary_of_summaries`, `contract_sos`), is only looked at. The check finds
wrong values, not a right value for the wrong thing, and is made for English text. It also does not see a wrong
value that stands somewhere else in the document, or an invention without a number. So an empty
`values_not_found` does not mean that the summary is right.

Versions from September to 0.6.8 could cut a value in the summary of a document with two or more pages
("53." for "53.9%"). `python3 scripts/look_at_summaries.py FILE...` names the stored answers where this is
visible. Convert these documents again. A file is one answer of the server, or has one JSON object with `id`,
`summary` and `markdown` in each line. In a test on 82 damaged summaries 64 were found, and none of 714 good
ones was named. Without `markdown` fewer are found, and an initial of a name can be a false alarm.

| `SHREW_DOC_SUMMARY_MODE` | What it does | Model calls |
|---|---|---|
| `deterministic` (default) | First page's summary, then the pages the model labelled abstract / introduction / conclusion (abstract only for documents over `SHREW_DOC_SUMMARY_LONG_DOC_PAGES` pages); near-duplicate sentences dropped | 0 |
| `contract_sos` | Hierarchical: page summaries in blocks of ≤ 11,000 chars through the model's normal text-page contract, then the block summaries the same way, up to one root summary; falls back to `deterministic` if the tree fails | 1 per ~35 pages, + a few (≈ 85 for 3,000 pages) |
| `summary_of_summaries` | A free-form summary prompt over the page summaries | 1 |
| `model` | The legacy pipeline's free-form summary prompt over the first ~8k tokens of the document | 1 |
| `off` | `summary` is `null` for multi-page documents | 0 |

**Per request.** `POST /v1/convert` and `POST /v1/convert/stream` accept two
optional form fields that override the environment for that request only:
`summary_mode` (one of the modes above) and `summary_max_chars` (200–20000).
A value that is not valid gives HTTP 400. Omit them to use the server's settings,
for example `deterministic` for bulk ingests and `summary_mode=contract_sos` for large
reference books, without a restart:

```bash
curl -X POST localhost:8080/v1/convert -F file=@handbook.pdf \
     -F summary_mode=contract_sos -F summary_max_chars=3000
```

With shrew-ocr-preview, the modes `summary_of_summaries` and `model` give `null`, because
the answer to a free-form prompt is structured JSON. They are
useful only with a general-purpose model; a separate summary-model URL is not
supported yet.

**Model contracts.** A contract is the request that the model gets and the answer that must
come back. The name of a contract is the release line of the model.

| | `v0.5`, `v0.6` (default: `v0.6`) | `v0.4` |
|---|---|---|
| Models | shrew-ocr-preview v0.5 | shrew-ocr-preview v0.4, v0.4.1 |
| System turn | the bare command (`structured_extraction`, `classify_figure`, `fix_headings`) | the `structured_extraction` sentinel |
| Table / figure `bbox` | four corners `[[x,y],[x,y],[x,y],[x,y]]` (top-left, top-right, bottom-right, bottom-left; 0-1000) | `[x0, y0, x1, y1]` |
| Extra output | `tables[].description`, `images[].chart_data`, `processing_log.pages[]` | — |
| Document passes | figure check, heading fix, LaTeX wrap | — |
| `max_tokens` | 30,000 − exact prompt and image tokens, per request | fixed (`SHREW_MAX_TOKENS`, default 20,000) |
| Loop guard | content-aware guards + cut in output tokens | 2,000-char window |

`v0.4` requests, responses and `/health` are byte-identical to shrew-server
0.4.1. The contract can be set per request (`-F contract=v0.4`), so one server
can serve both. **Upgrading with a v0.4 model: set `SHREW_CONTRACT=v0.4`**
(a full version such as `v0.4.1` is accepted and means `v0.4`).
Clients that read `bbox` must handle the four-corner form under `v0.5` and `v0.6`.
Under `v0.5` the summary modes `model` and `summary_of_summaries` run as
`contract_sos` (the report carries `requested_mode`), because every v0.5
prompt is a command.

More v0.5 knobs, rarely needed: `SHREW_V05_MAX_TOKENS` (cap on `max_tokens`),
`SHREW_V05_TOKENIZER` (path to another tokenizer file),
`SHREW_V05_LOOP_*` (loop-guard thresholds), `SHREW_FIGURE_CHECK_TIMEOUT`,
`SHREW_HEADING_FIX_TIMEOUT`, `SHREW_HEADING_WINDOW_LINES`,
`SHREW_HEADING_WINDOW_CHARS`.

**Decode recipe (structured mode, v0.4.0 defaults; both contracts).** Each page gets two model
attempts, then the fallback client when one is configured. Try 1 samples at
temperature 0.4 with presence penalty 0.3; on any failure (parse, schema,
repetition stop) try 2 runs the same un-enforced contract at 0.4 / 0.3 with a
fresh seed. This is the recipe shrew-ocr-preview v0.4 was measured with. To
restore the v0.3.x greedy ladder (greedy first pass, one re-roll on a loop,
greedy enforced second attempt at penalty 0.6):

```bash
SHREW_TRY1_TEMP=0 SHREW_TRY2_TEMP=0 SHREW_TRY2_ENFORCE=1 SHREW_ABORT_REROLL=1 SHREW_RETRY_PP=0.6
```

`SHREW_TRY1_TEMP` sets the first pass (and the re-roll that repeats it after a
repetition stop, when `SHREW_ABORT_REROLL` > 0); `SHREW_TRY2_TEMP` sets the second attempt.
A seed is sent only on an attempt whose temperature is above 0:
`fixed` derives it from the page's model input plus the attempt number, so a
rerun of the same page reproduces and each later attempt is a different sample;
`random` sends none; an integer pins every attempt to that seed. Per request,
`/v1/convert` and `/v1/convert/stream` accept `temperature`, `retry_temperature`,
`seed_policy` and `retry_enforce` (same rules; not valid → HTTP 400). The full
recipe used — both temperatures, the seed policy, both presence penalties and
whether the second attempt was enforced — is reported in `processing_log.decode`.
Each page records `rescued_by` — `none`, `reroll`, `retry_enforced`,
`retry_unenforced` or `fallback` — and `model_calls`. `schema_coerced` means
"rescued by the retry tier" for historical reasons, enforced or not, and
`attempts` keeps its historical value; `processing_log.decode` tallies
`rescued_by`, `attempts` and `model_calls` per document.
A second attempt that gives almost nothing after a long failed first pass is counted
failed (`coerced_empty`) — the signature of a hallucinated rescue — unless,
under `v0.5`, the page itself is near-blank: when the page's ink is below
`SHREW_BLANK_INK_MAX` the short answer is accepted as `ok_coerced` and the page
record carries `near_blank` (`{ink, max, content_chars}`).

**Using OpenRouter** instead of a local VLM:
```bash
VLM_URL=https://openrouter.ai/api
VLM_MODEL=qwen/qwen3.5-35b-a3b
VLM_API_KEY=sk-or-...
```

### Hardware tuning

Parameters you can adjust in the Dockerfiles for your hardware:

**Server container** (`Dockerfile.server`):
- `SHREW_SCRATCH_DIR` — RAM-only scratch dir for uploaded documents and everything derived from them. Default `/dev/shm/shrew`. Must be tmpfs/ramfs or the server refuses to start (see [Data handling](#data-handling)).
- `SHREW_ALLOW_DISK_SCRATCH` — `1` lets the server start with a scratch dir (or `SHREW_RAW_DUMP_DIR`) that is not in memory. Default off.
- `SHREW_KEEP_PAGES_HOURS` — How long the finished pages of a broken conversion, or of one with pages that the model server did not answer, stay in RAM for the next try. Default `6`; `0` switches the store off (see [Data handling](#data-handling)).
- `SHREW_KEEP_PAGES_MB` — Largest size of that store. Default `200`, and at most 5 % of the scratch dir. 1,000 pages need about 60 MB.
- `MAX_UPLOAD_MB` — Largest accepted upload, default `100`. Size the scratch tmpfs to match ([Sizing scratch RAM](#sizing-scratch-ram)).
- `VLM_CONCURRENCY` — Max in-flight VLM calls **across all uvicorn workers combined**. The model server has a fixed number of serving slots, so this is a machine-wide gate (crash-safe flock slot files under `SHREW_CONCURRENCY_DIR`) — `SHREW_WORKERS` does **not** multiply it. Size it to your VLM server's slot count. Default `4`. (Before v0.3.8 the gate was accidentally per-worker: real load was `SHREW_WORKERS ×` the configured value.)
- `PIPELINE_CONCURRENCY` — How many documents process simultaneously **per uvicorn worker**; effective capacity is `SHREW_WORKERS × PIPELINE_CONCURRENCY`. One gate covers both `/v1/convert` and `/v1/convert/stream` (they never had separate capacity from v0.3.7 on). Default `3`. `/health`'s `concurrency` section reports both the per-worker and effective limits plus live running/queued conversion counts.
- `VLM_TIMEOUT_MARGIN` — Multiplier for the adaptive timeout. A page is marked for one more attempt when its VLM response time is longer than `max_observed * margin`. Default `1.5` (50% above max). Increase if your VLM has high latency variance under load.

**Doc Processing model container** (`Dockerfile.cuda` / `Dockerfile.rocm` / `Dockerfile.vulkan`):
- `--ctx-size 100000` — Total context window shared across all parallel slots. The KV cache is allocated at startup (vLLM allocates on demand), and the slots get equal parts: `--parallel 4` gives 25000 tokens per slot. The Doc Processing model needs ~9000 tokens for semantic chunking, so 25k per slot is sufficient.
- `--parallel 4` — Concurrent request slots in llama.cpp. Each slot gets `ctx-size / parallel` tokens. Reduce if you're tight on VRAM.
- Base model quantization — The default `Q8_K_XL` (~2.5 GB) is high quality. For smaller VRAM, swap the `ADD` URL for a Q4 quantization from [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF).

**Rough VRAM requirements for the Doc Processing model container:**

| Config | VRAM |
|--------|------|
| `--parallel 1 --ctx-size 25000` (minimal) | ~4 GB |
| `--parallel 4 --ctx-size 100000` (default) | ~7 GB |
| `--parallel 8 --ctx-size 200000` (high throughput) | ~12 GB |

## Data handling

Uploaded documents can be sensitive. Since v0.5.3, the bytes of a document, and all data
made from them, stay in memory only:

- **One scratch dir for everything.** The upload, the multipart upload buffer, rendered page
  images, LibreOffice output and its per-call profile, figure crops and the per-request
  output dir all live under `SHREW_SCRATCH_DIR` (default `/dev/shm/shrew`). At startup,
  Python's `tempfile` module and `TMPDIR`/`TMP`/`TEMP` are set to this folder, so third-party
  libraries and child processes (LibreOffice, PDF tools) write there too. `HOME`/`XDG_*` of
  LibreOffice point to the profile of the call. No user state goes to disk.
- **It must be in RAM.** The scratch dir must be tmpfs or ramfs (checked with `statfs` at
  startup). If it is not, the server **does not start**. `SHREW_ALLOW_DISK_SCRATCH=1` overrides
  this. Only set it where disk scratch is acceptable. The same rule applies to the debug
  `SHREW_RAW_DUMP_DIR`, which receives raw model output.
- **Reported in `/health`.** The `scratch` object gives `dir`, `fs`, `in_memory`,
  `allow_disk`, `total_bytes` and `free_bytes`.
- **When the scratch space is full, the request fails with 507.** No data goes to disk. The body is
  `{"error": ..., "detail": ..., "reason": "scratch_full"}`. On `/v1/convert/stream` that
  JSON 507 is returned when the upload itself doesn't fit. If scratch fills mid-conversion,
  the stream's error event starts with `scratch_full:`. Other requests continue.
  `MAX_UPLOAD_MB` is checked against `Content-Length`. A chunked upload without one is
  counted as it is saved, so it can fill scratch (and 507 concurrent requests) until the
  count trips. If clients can send chunked uploads, put a proxy with a body limit in front.
- **Finished pages stay in RAM for up to 6 hours, for the next try.** When a conversion
  breaks at page 900 of 1,000, the next request for the same file starts there: the 900
  pages come from RAM, and the answer is the same as without the break. The store has the
  text of these pages, not the file and not its name, in `pages/` of the scratch dir. The
  pages of a document are deleted when the answer is delivered. **One exception:** when the
  answer has a page with the status `transport_error` (the model server did not answer), the
  text of the good pages stays in RAM after the delivery, and the next request for the same
  file asks the model only for the other pages. Above the limit
  (`SHREW_KEEP_PAGES_MB`, and at most 5 % of the scratch dir) the oldest are deleted
  first. `SHREW_KEEP_PAGES_HOURS=0` switches the store off.
  There are two kinds of entries: a finished page (`.json`; for a text file, a block of its text) goes away with the
  delivery, after 6 hours, above the size limit, or when the scratch dir has less than 15 % free; a half-written one
  (`.part`) goes away at once on an error, or else after 10 to 20 minutes. A restart of the container deletes all.
- **Cleanup.** Each request's files are deleted when it finishes, fails or is stopped.
  A container restart empties the tmpfs. Files left by a stopped worker inside a running
  container are swept at startup once older than `SHREW_TMP_MAX_AGE_H` (default 24 h).
- **What still touches disk** (no document content): run telemetry (see
  [Run diagnostics](#run-diagnostics-telemetry); the compose file keeps it on a small
  volume) and VLM-slot lease files in the system temp dir. Also the `page_metrics.json`
  counters next to the code, and font/package caches. The supplied compose file runs the
  container with a **read-only root filesystem**: the counters and caches then fail
  harmlessly, and a write that bypassed the scratch dir fails loudly instead of landing on
  disk.
- **Scope.** This applies to the HTTP server (`shrew serve`). The local `shrew convert` CLI
  uses your normal temp dir.
- **Swap.** tmpfs pages can be swapped out. Run the container with swap disabled
  (`memswap_limit` equal to `mem_limit`, or `--memory-swap` equal to `--memory`), or on a
  host without swap.
- **Logs.** The telemetry data has no document content and no upload file name. The name on
  disk is random. Error messages from parsers or LibreOffice can quote fragments
  of a malformed document; treat container logs accordingly.

### Docker: give the scratch dir a tmpfs

Docker's default `/dev/shm` is only 64 MB, too small for large uploads. The compose file
mounts a dedicated tmpfs:

```yaml
    read_only: true
    environment:
      - SHREW_SCRATCH_DIR=/scratch/shrew
      - SHREW_TELEMETRY_DIR=/var/lib/shrew/telemetry
    tmpfs:
      - /scratch:size=${SHREW_SCRATCH_SIZE:-4g},mode=1777
      - /tmp:size=${SHREW_TMP_SIZE:-1g},mode=1777
    volumes:
      - shrew-telemetry:/var/lib/shrew   # content-free run traces
```

`/tmp` (1 GB) holds no document data: only small work-control files (VLM slot locks and job leases in `/tmp/shrew-concurrency`, page counters and timings in `/tmp/shrew-telemetry`, and the LibreOffice IPC pipe). The measured `/tmp` peak was 48 KB (a 3,501-page PDF, pages 1-300 converted); 1 GB is a cap, not a reservation, so RAM is used only as files are written.

With plain `docker run`: `--read-only --tmpfs /scratch:size=4g,mode=1777 --tmpfs /tmp:size=1g,mode=1777 -e SHREW_SCRATCH_DIR=/scratch/shrew`.

### Sizing scratch RAM

Scratch use grows with the number of **pages** of the document, not only with its size in bytes. Rendered page images are kept
until the request finishes. Peak scratch use measured with v0.5.3 at one pipeline slot (the
upload and its buffer copy are included):

| Input | Example | Peak scratch | Per input MB | Per page |
|---|---|---|---|---|
| Scanned PDF (~2 MB/page JPEG scans) | 89 MB, 43 pages | 872 MB | 9.8× | 20.3 MB |
| Scanned PDF | 449 MB, 216 pages | 4,379 MB | 9.8× | 20.3 MB |
| DOCX (image-heavy) | 80 MB, 60 pages | 748 MB | 9.4× | 12.5 MB |
| Born-digital PDF (text) | 19.5 MB, 803 pages | 1,018 MB | 52× | 1.3 MB |
| XLSX | 15 MB | 30 MB | 2.0× | not rendered |

Scaling is linear: the 449 MB scan used 5.0× the scratch of the 89 MB one for 5.0× the pages.

```
scratch ≈ PIPELINE_CONCURRENCY × SHREW_WORKERS × peak_per_doc
        + waiting_uploads × 2 × MAX_UPLOAD_MB
        + SHREW_WORKERS × 0.4 GB         the place for small files (a text PDF of 1 MB, about 300 pages)
peak_per_doc ≈ k × MAX_UPLOAD_MB      k = 9.8 scanned PDF, 9.4 DOCX, 2.0 XLSX
             ≈ 1.3 MB × pages         born-digital PDF (bytes say little about its pages)
```

Requests waiting for a pipeline slot already hold their upload (about 2× its size). The
examples below allow one waiting upload per slot. Worked examples for scanned PDFs,
`SHREW_WORKERS=1`:

| MAX_UPLOAD_MB | PIPELINE_CONCURRENCY=3 | PIPELINE_CONCURRENCY=1 |
|---|---|---|
| 100 (default) | 3 × 980 + 3 × 200 = 3.5 GB → `4g` | 980 + 200 = 1.2 GB |
| 500 | 3 × 4,900 + 3 × 1,000 = 17.7 GB | 4,900 + 1,000 = 5.9 GB |
| 1024 | 3 × 10,035 + 3 × 2,048 = 36.2 GB | 10,035 + 2,048 = 12.1 GB |

Born-digital PDFs are sized by pages (1.3 MB each): a 100 MB, 4,000-page PDF needs about
5.2 GB on its own, so raise `SHREW_SCRATCH_SIZE` if you expect those. Add the server process
itself on top. Outside the supplied image, on a system with glibc (Debian, Ubuntu, Red Hat), start
the server with `MALLOC_ARENA_MAX=2`: without it, the process keeps freed memory and can grow to
more than 2 GB. Container memory peaked at about 8.5 GB at one pipeline
slot, scratch and page cache included. A tmpfs `size=` is a cap, not a reservation: RAM is
used only while documents are in flight. A document that does not fit gets a 507 instead
of a disk fallback.

The real cost of a large file is its page count. Every page is one or more model calls, so
conversion time scales with pages, not megabytes. For scale: about 600 pages/hour on a single
16 GB consumer GPU (AMD Radeon RX 9070, v0.5 BF16 weights, `VLM_CONCURRENCY=4`, a mixed
real-world document batch). That figure is approximate, and your documents and hardware will
differ. At that rate a 1,000-page upload takes well over an hour in one request, so check
every client and proxy timeout along the way before raising `MAX_UPLOAD_MB`. Any proxy or gateway in front of shrew-server also needs
its own body-size limit and read timeouts raised to match.

## API

### `POST /v1/convert`

Convert a document to markdown + structured JSON.

**Request** (multipart form):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | file | required | PDF, image, or office document |
| `model` | string | server default | VLM model name override |
| `pages` | string | all | Page range, for example `1-5` or `3`. Bounds work for every input type: PDF/image pages, and paginated text/CSV/spreadsheet blocks. Page numbers keep their original (1-indexed, whole-document) values; `source_pages`/`processing_log.total_pages` always report the full document, not the size of the requested slice. A range past the end is clamped; one starting past the end processes nothing. |
| `format` | str | `json` | `json` (full response) or `markdown` (text/markdown body of the structured markdown only) |
| `skip_extraction` | bool | `false` | Skip structured extraction (metadata/summary/chunking). `skip_stage3` is a deprecated alias. |
| `high_dpi` | int | `200` | DPI for page images sent to VLM |
| `contract` | str | server default | `v0.6`, `v0.5` or `v0.4`. See "Model contracts". |
| `figure_check`, `heading_fix` | bool | on | v0.5 document passes (turning one on under `v0.4` is a 400) |

**Response** (JSON, structured pipeline — the default; boxes are shown in the
`v0.4` form, under `v0.5` each `bbox` is four corners):
```json
{
  "markdown": "<page 1>\n# Document Title\n\n...",
  "metadata": {
    "title": "...", "authors": ["..."], "organization": "...",
    "year": 2024, "doc_type": "research_paper",
    "type": "pdf", "id": "...", "file_path": "report.pdf",
    "source_pages": 12, "num_chunks": 34
  },
  "summary": "Document-level summary assembled from per-page summaries.",
  "semantic_chunks": [
    {
      "chunk_id": "p1_c1",
      "title": "Abstract and Introduction Overview",
      "title_source": "model",
      "content": "...",
      "section_type": "abstract",
      "keywords": ["..."],
      "page": 1, "pages": [1]
    }
  ],
  "tables": [
    {
      "table_id": "t1", "page": 3, "pages": [3],
      "continues": null, "continued_by": null,
      "bbox": [481.2, 680.0, 810.0, 815.0],
      "caption": "...", "html": "<table>...</table>",
      "flat_text": "...", "format": "png", "data": "<base64 table crop>",
      "rows_narrower_than_head": false
    }
  ],
  "images": [
    {
      "index": 0, "data": "<base64 figure crop>", "format": "png",
      "caption": "...", "description": "...", "page": 2, "bbox": [557.1, 155.0, 830.0, 300.0]
    }
  ],
  "server_version": "0.7.0", "model": "shrew", "contract": "v0.6",
  "processing_log": {
    "total_pages": 12, "total_figures": 4, "total_time_seconds": 45.2,
    "modality": "image",
    "failed_pages": 0, "failed_page_numbers": [], "fallback_page_numbers": [],
    "content_cut": [], "page_notes": [],
    "missing_text": [{"page": 3, "text": "9.3 Inputs", "added": true}],
    "missing_text_lines": 1, "picture_text": [], "picture_text_lines": 0,
    "incomplete_pages": [], "not_compared_pages": [],
    "gates": {
      "pages": 12, "first_pass_ok": 11, "schema_coerced": 1,
      "degenerate": 0, "repetition_aborted": 0, "wall_clock_aborts": 0,
      "coerced_empty": 0, "fallback_pages": 0,
      "buckets": {"B1": 8, "B2": 4}
    },
    "fidelity": {
      "flagged": [
        {"token": "DCRrectifierControl_PH", "closest": "DCRectifierControl_PH",
         "distance": 1, "where": "doc_summary", "count": 1,
         "class": "ident", "ambiguous": false, "corrected": true}
      ],
      "vocab_size": 412, "checked": 38, "corrected": 1,
      "restored": [{"page": 4, "old": "CBQI-5088", "new": "OBQl-5088"}],
      "joined": [{"page": 2, "old": "Odaly s", "new": "Odalys"}]
    }
  }
}
```

Notes on the shape:
- `section_type` is one of the model's trained categories — the 36-value
  taxonomy in `app/section_types.py` (document structure such as `abstract` /
  `methodology` / `appendix`, generic `body`, and newspaper/magazine regions
  such as `news_article`, `feature_article`, `opinion`, `photo_caption`,
  `stat_box`, `advertisement`, `masthead`, plus the fallback `other`). A value
  outside the taxonomy is folded onto its canonical value (`article` →
  `news_article`) or `other` and logged; it never fails the page or causes a
  second attempt (v0.3.14).
- Bounding boxes are `[x0, y0, x1, y1]` on a 0–1000 grid normalized to the
  page image. `images` are figure crops cut from the hires page render using
  those boxes; `tables` carry both the crop and the model's `html` /
  `flat_text` transcriptions, with `continues`/`continued_by` linking
  cross-page table fragments.
- A part of a page is in `images` one time. When the model gives it several captions, `caption` has all of them,
  separated by "; ". The markdown then has one reference for each caption, all with the same number.
- Each picture that the model marks is in `images`, also a small one. A box with a side under 0.5 % of the page,
  no box, or a failed cut gives no picture. Then there is no entry: the text has a line `[Figure: caption. description]`, and
  `processing_log.pictures_not_made` has the page, the reason (`its box has no area`, `it has no box`, `the picture could not be cut out of the page`), `bbox`,
  `caption` and `description`. Under the contract v0.4 such an entry stays in `images`, with `data` null. In files
  that are not drawn as pages (plain text, for example) a picture has no box, and its entry has only the caption.
- A page that is a drawing always has one picture of the whole page. When the model marked only parts of it, one
  more entry comes after all others: `bbox` is the whole page, `caption` the sheet number (without one the drawing
  number, or "Sheet 8 of 71"; `null` when the text of the page names none), and `description` the other data of the
  title block (sheet, drawing number, revision, project, client) and the captions of the views. All of this comes
  from the text of the page. The answer names no title for the sheet: the lines of the title block are in the text.
  When the model itself marked the whole sheet, its picture has the number before the caption of the model.
  Limits: many sheets have no number in the text of the page, then it is missing. When a new label covers the title
  block of an old drawing, the number can be the old one.
- A page counts as a drawing when it is 11 x 17 inch or larger and has a picture that is not a photo (and less than
  300 words of running text) or a title block, or when a smaller page has both a title block and such a picture. A
  poster with diagrams can count as a drawing too; it then has one picture more. Title blocks are found in English
  only. This is for the contracts v0.5 and v0.6, not for `pipeline_mode=raw`.
- The pictures of a drawing are PNG files with 256 colours and at most 4,000 points on the long edge. This is about a
  tenth of the size of a picture in full colour. The pictures of all other pages are cut from the page as they are.
- `rows_narrower_than_head` of a table is `true` when more than half of its rows end before the last
  heading. Values can then stand under a wrong heading: compare the table with the page before you use it.
  Under three or more headings, a line of one cell, such as "Part A", does not count as a row.
  `false` does not prove that a table is right. `null`: the table has no head or no values, or it comes from the
  cells of a workbook. The field is in the answers of the contracts v0.5 and v0.6. The server does not change the table.
- In `markdown`, a table stands between the lines that are above and below it on the page, when the
  file has text and these two lines follow one another in the answer. In all other cases (a scan, a table that goes
  over a page break, a line that the model wrote in another way), it stands at the end of its page.
- Chunks carry page provenance (`page`/`pages`) so every chunk traces back to
  its source page(s).
- `processing_log.gates` reports the serving-gate outcomes per document
  (first-pass successes, schema coercions, repetition/degeneration stops,
  bucket routing counts). A page that fails every tier is counted in
  `failed_pages`, named in `failed_page_numbers` and omitted from content —
  never silently filled.
- **Titles that the document does not have.** The model gives each chunk a title, and the
  title is a heading in the markdown, also when the page has no such line. Do not quote
  such a heading as text of the document. `title_source` of each chunk says where the
  title is from: `document` (the page has these words), `model` (the page does not have
  them), `not_checked` (the page has no text to compare with, such as a scan), or `added`
  (for example "Comments"). For readers of the markdown, `processing_log.titles` has the
  list `not_in_document` (`page`, `title`) and the list `not_checked_pages`.
- **Text files** (txt, md, html, rtf, eml, msg): the text of the answer is cut from the
  file, line by line, in its order: program code, one-line JSON and a tag such as
  `<tool_call>` stay as they are. Only HTML files and HTML mails are changed to Markdown first. The model
  gives the titles, keywords, `section_type`, metadata and summary. A table stays in the text
  as it stands in the file, and is in `tables[]` too. **For programs that read the answer:** `figures` and
  `processing_log.missing_text` are always empty for these files. When the model fails on a block, the block's
  own text is the page. The page is in `fallback_page_numbers` and in
  `gates.fallback_pages`, and `processing_log.pages[]` has
  `"source": "file_text"` with the failure in `model_status`.
- **Missing text** (PDFs with text of their own, office files):
  each page is compared with the file's own text before pages are joined.
  - The values of PDF form fields (text, lists) are compared too, each in its line
    ("Shaft length 32.5 mm") or with the label at its left ("Rated flow: 73.25").
    Check boxes and radio buttons: the model writes the marks of some forms and leaves
    out those of others. A box that is set, and has no mark beside its label in the
    answer, is in `missing_text` with `"added": false`: `{"page": 1, "text": "☒ Seal is dry",
    "added": false, "numbers": [{"file": "☒ Seal is dry", "answer": "Seal is dry"}]}`.
    A radio button has the sign `◉`. When boxes stand in columns far from the text, the
    entry shows them in their order: `Is the pit dry? ☐ ☒`. An empty mark at a set box,
    or a mark at another box, is named too. A box without text beside it is only `☒`: text
    above or below a box is not taken as its label, and of a label over two lines only the
    first line is named. This holds for the form fields of a PDF:
    boxes in a scan, or drawn as lines, are not found. A box that is set in the file but
    looks empty on the picture is named too.
    **The mark goes into the text only without doubt:** the picture shows the box as set, the
    label stands once on the page and once in the answer, and no mark or empty box stands beside
    it. Then `☒ ` (or `◉ `) stands in front of the label, and the entry has `"added": true` and no
    `numbers`. A mark that the model wrote is never changed. For a box that is not set, nothing is written.
    A field with no drawing of its own, on a page that a program cut out of its form, is
    not on the picture. The value of a text field there is still compared.
    Hidden fields and password fields are left out, also of the picture.
    When the drawing of a field shows another text than its value, only the drawing
    counts. Some drawings cannot be compared (text in hex, or a font with its own
    numbers for the letters). There the value counts, also when the drawing is older.
  - `missing_text` names each line that the model left out (at most 500;
    `missing_text_lines` is the full count). `"added": true`: the line is in
    the answer. **Added lines stand at the end of their page, not in their
    place**, in a chunk with the title "From the file's own text: left out by
    the conversion" (the mark of a check box stands at its label). `"added": false`: the line is only named, because its
    words are on the page in another order (a sentence whose words stand far
    apart is added), or because it is white text or
    stands once in the header or footer place, or because only a few letters are
    missing ("dk" can be `$d_k$` in the answer), or because the line has a
    formula (a result such as `Q = 0.16617` is added when its number is not on the page, with a lost formula directly
    beside it), or because one of its numbers has another unit in the answer
    ("0.1405 mm" in the file, "0.1405 in" in the answer: compare it with the file), or another decimal point,
    comma or minus sign. **Such an entry is no lost line, but a changed number.** It has one more field, `numbers`:
    `[{"file": "1.5", "answer": "15"}]` (`answer` is `null` when the number is not found). Show both to the reader: the
    answer still has the model's number. "1,250" and "1250" are the same number.
    **A lost sign** is named in the same way: `[{"file": "≤ 36", "answer": "36"}]`. This holds for ≤ ≥ < > ± ≈ in front of
    a number, Δ in front of a letter and Ω behind a number, when the same word or number stands beside it in the
    answer. A sign that stands alone, or in front of a letter ("σ ≤ x"), is not compared.
    **A word that a row or a head has more often than the answer** is named in the same way (not in a sentence):
    `[{"file": "Jan Feb Mar (2 times)", "answer": "Jan Feb Mar (1 time)"}]`. So a lost column of a table with two
    years is seen. When the same line stands several times on the page and the answer has it fewer times, that is not named.
    **Not each change is found.** For the numbers, we
    took one decimal point out of good answers, 1,154 times: 957 were named. The number stood once on the page:
    567 of 567. The same number stood on the page again: 390 of 587, because the line is not always found as a
    whole (a formula in it is written in another way) or stands there twice. A scan has no text to compare
    with: a line that the model leaves out there is not named. Seen on 1 of 8 made-up scanned pages: the end of
    a sentence from the page before, at the top of the page above the first heading, was not in the answer.
    Addresses of links do not count as text.
  - `picture_text` names the labels inside a figure that the answer does not
    have, for example the tags on a drawing or the numbers on the axis of a plot
    (at most 20,000 labels and 2 million characters; `picture_text_lines` is the full count). 20,000 labels make
    the answer about 0.6 MB larger, and at most about 6.5 MB: a program with a limit on the size of an answer must
    know this. The labels are not lost text and are not added. A whole sentence inside a figure counts as text.
    **Tags in circles:** in a piping drawing the letters often stand above the number in one circle, "XV" above
    "2207". Such a tag has one more entry, `XV-2207`, after the labels of its page. The two pieces stay as they are.
    Only 2 to 5 capital letters above 2 to 5 digits (one letter can follow: `306A`) in a closed circle without
    other text are joined. In a diamond, a square, or with a third line, the pieces are not joined. The same two
    words in three or more circles of a page are not joined: they name a kind and a size, not one instrument.
    On a page with more than 300,000 objects (a large map), the search for tags ends early, without an error.
    **A table that the model gives as a picture** keeps its rows: when the text in the box of a figure stands like a
    table (three rows or more with the same left edge, each with two words or numbers), its rows are added to the
    end of the page.
    **A page that is only a picture**, for example a drawing, is different: all
    its visible text in the file is added, so that a search finds the drawing by
    its number.
    **Large sheets with very small text are read in part only.** On five sheets of 36 x 24 inches, the model read 38 % to 54 % of
    the words on four of them and 75 % to 86 % on the fifth. Of the lost words, 91 % stood in lines that `missing_text` or
    `picture_text` names. A scan has no text to compare with, so nothing is named there: check such a sheet against the original.
    **Limit:** in a scanned drawing, or in a drawing whose letters are lines, the tags in the drawing are not in
    the text, and no message says so.
  - `lost_in_document` (all files, also scans; only when it happens): text of a page that a later step lost,
    for example when a table over a page break is joined. All words of the pages are counted once more in the
    finished document. `"added": true`: the text is at the end of its page, in the chunk for added lines.
    A title of a scan is only named (`"added": false`). The model can also have made up such a title: look at the
    page, and do not take the entry as a proven loss.
  - `letters_without_font` (office files, only when it happens): the image has no
    font for some letters of the file, so they are not on the page, and the model
    cannot read them. It has the number of `paragraphs`, their `pages` and the
    `scripts` (`"HANGUL"`). These paragraphs are added from the file (also in
    `missing_text`): on their slide, or in a text document on the page of the text
    before them, in the chunk for added lines. That page is an estimate: the entry in
    `missing_text` then has `"page_estimated": true`. Install the font, and the text
    stands in its place. Signs (✓, 😀) are not checked.
  - `outside_page_text` (PDF only; only when there is some): text that the file holds outside of the visible
    page, for example beside a cropped page. Nobody sees it on the page, so it is **not** in the answer's text.
    Each entry has `page` and `text`: `{"page": 1, "text": "Old remark"}`. At most 500 entries, each with at most
    1,000 characters; a text that was cut has its full length in `characters`. `outside_page_text_lines` is the
    number of all. Values of text fields and lists outside of the page are named too; hidden fields, password
    fields and check boxes are not. With `SHREW_MISSING_TEXT=0`, this field is not made.
    In a scanned file it holds mostly scraps of the text recognition of the scanner: do not show it to users there.
    Text that is hidden inside of the page, for example the cut-off part of a pasted form, is not named here. It
    can still come into the answer's text.
  - `incomplete_pages`: the file's text is good, and the finished page has less than
    half of it. The model was asked a second time, the better answer is used, and the
    lines that are surely missing are added. A page that has its text after that is not
    in this list, but it is in `fallback_page_numbers`, and `pages[].incomplete` is true:
    the added lines stand at its end, not in their place or table. A block of a text
    file that stays incomplete gets the file's own text (`model_status`
    `incomplete`).
  - `not_compared_pages`: there is nothing to compare with, or not for all of the
    page. The page is a scan, a large picture lies over a part of its text (then only
    the text beside the picture is compared), it
    has no text, or its text is broken (no letters, no spaces, a wrong
    character table).
  - `numbers_not_compared_pages` (only when it happens): the text of the file has no decimal point on these pages,
    but the answer has points in three lines or more ("15" in the file, "1.5" in the answer). Most likely the font of
    the file has no character for the point. So a number with only one point more is not named there: compare the
    numbers of such a page with the file. All other changes are named.
  - A page that the model fails on gets the PDF's own text when that text is
    good (`"source": "file_text"`), and its picture stays in `images`.
  - Running headers and footers, and hidden text, are not reported.
- **Word files** (docx, doc, odt): the text is as it is after the tracked
  changes, and a line on the first page says that the file has them. Comments
  stand after the last page, in a chunk with the title "Comments".
- **Mails** (eml, msg): the text of the mail, then the mails that are attached to
  it. Other attachments are only named (`**Attachments:**`): their content is not converted. A body that
  cannot be read has a line that says so.
- **Workbooks and CSV** (xlsx, xlsm, xls, ods, csv): pages and tables come
  straight from the cells (`"source": "cells"`). A page is a block of whole
  rows of one sheet. `tables[]` has one entry for each page, with the sheet
  name in `caption`, the heading rows repeated, and the pages of one sheet
  linked by `continues`/`continued_by`. `semantic_chunks` has one short text
  for each sheet. The model is asked once, for the summary and the metadata.
  When this call fails, the summary is a list of the sheets that says so
  (`doc_summary.mode_used` = `sheet_list`).
- **Values in cells** keep all stored digits, without thousands separators. The
  number format adds what it shows: a percent or currency sign, leading zeros,
  brackets for a negative amount, units, signs (`±0.05`, `< 0.05`) and the dashes
  of a part number. A word that the format shows for some values (`yes`, `none`)
  is written in place of the number. Superscripts are written as `10⁶` or `10^{n}`,
  struck-out text as `~~45~~`. A date with year, month and day is written as `2031-03-04`, in cells and charts.
  A date that shows less is written as the sheet shows it, and what the sheet does not show of a date is left out.
  A formula without a stored value is written as
  `[no stored value: =A2*B2]`; nothing is calculated. A picture inside a cell is
  written as `[picture]`. In an .xls file, TRUE and FALSE of a formula are 1 and 0:
  LibreOffice does not keep the kind of the value. Hidden sheets, rows and
  columns are included and named (`processing_log.workbook.sheets[]`).
- `processing_log.page_notes` names each page that was drawn with less than the usual
  resolution, because it needs too much memory or time: `page`, `dpi`, and `note`, a sentence
  for the reader. `dpi` is `null` when the page could not be drawn, also because it is damaged in the file; then it has the text of the
  file, or it is in `failed_page_numbers`.
- `processing_log.content_cut` lists what is not in the answer, and is empty
  when nothing is cut: `{"sheet", "what", "kept", "total"}`, where `what` is
  `rows` (limit `SPREADSHEET_MAX_ROWS`, 10000; with 12 columns, 10,000 rows give
  5 MB in 9 s, 50,000 rows 27 MB in 19 s, 100,000 rows 52 MB in 40 s), `columns`
  (`SPREADSHEET_MAX_COLS`, 256), `chart_points` (the points of a chart, limit
  `SPREADSHEET_MAX_ROWS`), `images` (20 in a workbook, and pictures that
  cannot be read), `pages` (of a TIFF, limit `IMAGE_MAX_FRAMES`, 500), `formula_values`, `pivot_data` (pivot tables whose hidden
  copy of data is in no sheet), `text_boxes`,
  `speaker_notes` of a presentation, or `changes_and_comments` of a Word file
  (they cannot be read). Five more are also named by a sentence in the text:
  `charts` (charts of a sheet that cannot be read), `chart_data` (charts with too
  much data to repeat), `mail_body` (mails whose text cannot be read; an attached
  mail counts too), `attached_mails` (attached mails that are only named; this entry has their
  `names`, at most 500), and
  `tracked_changes` of a Word or OpenDocument file: `kept` is 0 when the deleted
  text is left out, and 1 when deleted and new text can stand side by side.
  `content_cut`, `page_notes` and `failed_page_numbers` are the same in the last
  event of `/v1/convert/stream` and with `pipeline_mode=raw`.
- `processing_log.hidden_slides` (only when there are some) has the numbers of the hidden slides
  of a presentation, at most 500. `hidden_slides_count` is the number of all. Their text is in the answer.
- `server_version`, `model` and `contract` at the top level name what made the
  answer.
- `processing_log.fidelity` (born-digital PDFs and office docs only) is a
  cross-check of the model output against the source's deterministic text
  layer. `flagged` lists precision tokens — identifiers, acronyms, standard
  references, part codes, section/version numbers — that appear in the output
  but are not backed by the source, each with the closest source spelling when
  one is near (`closest`/`distance`) and the output field it appeared in
  (`where`). VLMs can corrupt such strings when *composing* summaries or
  paraphrases (transcription is far more reliable), so do not quote a flagged token as a
  fact of the document. Flagged tokens are not verified. At most 100 are listed. Only long **identifiers** with a
  unique source match are corrected in the output (markdown, chunks, tables,
  captions) and marked `"corrected": true`
  (`DCRrectifierControl_PH`→`DCRectifierControl_PH`, truncations, case-only
  mangling like `DCRECTIFIERCONTROL_PH`). Everything else is only named, never
  rewritten: **numbers** (`22.4` near `22.5`), **codes and tags** (pump `P-101A`
  is not a wrong `P-101B`; text inside a picture is not in the source, so a
  right tag can be in this list), names with another digit or another single
  letter, tokens under 6 characters, **acronyms** (`HTTP`, `HTTPS`), and any
  token with more than one equally near match. Absent for scanned PDFs and image uploads (no
  deterministic source — unavailable, not "all clear").
  **Word and PowerPoint files:** the exact text is in the file, and the model reads a
  picture of the text. A number that differs from the file only in
  look-alike characters (`0 O Q C o`, `1 l I i`, `5 S s`, `8 B`, `2 Z z`, `6 G`)
  gets the spelling of the file, when the whole line stands at this place and
  only one spelling is possible. In a table row a number of 8 characters or
  more can also differ in up to two other characters, when the row fits this
  line of the file and no other, two other entries are exactly the same, and no
  similar number stands in the file; never an amount, a date or a value with a
  unit. `restored` lists each change. The text of
  pictures is never changed, and PDFs have no such correction.
  **Broken words:** a rare name can come back in two pieces ("Odaly s"). When the text
  of the page has the pieces only as one word, and one piece is no word of its own, they
  are joined, also for PDFs with a text layer. `joined` lists each one. Numbers are
  never joined, and a scan has no text to compare with.
  `not_compared`: the comparison failed, for example because a page needs too much
  memory. It is a sentence, and `flagged` is absent. For a scan or a picture there is
  nothing to compare with, and `not_compared` is absent too.
  `SHREW_FIDELITY_CORRECT=0` keeps flags but disables correction;
  `SHREW_FIDELITY=0` disables the whole layer.

The **legacy multi-stage pipeline** (`pipeline_mode=vlm` or `conventional`)
returns the pre-v2 shape without `tables`, bboxes, or `gates`.

### `POST /v1/convert/stream`

Same as `/v1/convert` but returns Server-Sent Events with progress updates:

```
event: progress
data: {"percent": 25, "message": "Extracting pages (3/12)...", "pages_done": 3, "pages_failed": 1, "total_pages": 12}

event: progress
data: {"percent": 70, "message": "Extracting metadata..."}

event: complete
data: {"percent": 100, "result": { ... full response ... }}
```

While the pages are read, `pages_done` counts all pages that are finished, also the failed ones, and `pages_failed` counts the failed
ones. The final answer has its own number, `processing_log.failed_pages`. It can be lower, because a failed page can get the text of
the PDF, or higher, because a page that could not be drawn is counted only there. A block of a text file does not fail: without an
answer from the model it has the text of the file.

When the connection to the model server broke at some pages, or a gateway in front of it answered 502, 503 or 504,
or the model server ended an answer in the middle (`finish_reason` = `abort`, or an `error` object in the stream), the server
waits at the end, for 60 seconds at most in one document, and asks for these pages again. A `Retry-After` of the gateway counts
inside this time. `pages_failed` then goes down, and `pages_done` stays. The answer is ready later only when a page was lost in
this way.

**Limit:** when the model server stays away, the 503 `model_backend_unavailable` comes only after this wait. In a test with six
pages it came after 73 seconds, so give a client a longer time limit than that. While the server knows that the model server is
away, it refuses new documents with 503 at once.

### When a document is refused

The JSON answer has the same sentence in `error` and in `detail`, and one word in `reason`. The words are a fixed list. With 4xx, the
same file with the same settings is refused again, so do not send it again. With 5xx, a new try can help.

| Code | `reason` | Cause |
|---|---|---|
| 413 | `file_too_large` | The file has more bytes than `MAX_UPLOAD_MB` or `MAX_TEXT_MB` |
| 422 | `file_too_large` | The file is too large when it is unpacked, or has too many cell formats or picture points |
| 422 | `memory_limit` | The document needs more memory than `SHREW_RASTER_MAX_MB` or `SHREW_WORKBOOK_MAX_MB` |
| 422 | `time_limit` | The workbook needs more processor time than `SHREW_WORKBOOK_MAX_S` |
| 422 | `not_readable` | The file is damaged or of another kind, or none of its pages can be drawn |
| 422 | `password` | The file has a password |
| 422 | `rights_protected` | The file is locked for certain people by its organization. Ask its owner for a copy without this protection |
| 422 | `certificate` | The file is locked for named people with a digital certificate. Ask one of them for a copy without this protection |
| 422 | `wrong_pages` | All pages of `pages` are outside of the document. A range that ends after the last page is good |
| 422 | `no_text`, `model_empty_answers` | See [Failure handling](#failure-handling-large-document-resilience) |
| 500 | `timed_out` | A time limit on the clock: a busy machine can be the cause |
| 500 | `crashed` | A process ended without a result |
| 503 | `model_backend_unavailable` | The model server does not answer |
| 503 | `not_ready` | The server starts. The answer has `Retry-After: 10` |
| 507 | `scratch_full` | The scratch space is full |

Known limit: a password on an old PowerPoint file (`.ppt`) is not recognized. Its `reason` is `not_readable` or `crashed`.

No real file from Microsoft's rights management was available. The tests use made-up outer forms only.

A refusal without `reason` is a request that is not valid (400, 422) or an error in the server (500). The log of the server has the
cause of each refusal. `/v1/convert/stream` checks the request first and gives these codes too. After its start, the code is 200, and
the event `error` has the sentence in `message` and `detail`, and the word in `reason`.

### `GET /health`

The answer is `{"status": "ok"}` when all model servers answer. When a model server does not answer, the answer is `503` with details:
```json
{"status": "unhealthy", "unavailable": ["vlm"]}
```

Before a conversion, `/v1/convert` and `/v1/convert/stream` also test the model server. If the model server does not answer, the result is `503`.

Every `/health` response — healthy, degraded, or unhealthy — carries a
`concurrency` section reporting configured capacity and live conversion
activity aggregated across all uvicorn workers:

```json
{
  "concurrency": {
    "workers": 2,
    "pipeline": {"per_worker_limit": 3, "effective_limit": 6, "small_file_places": 2},
    "vlm": {"limit": 4, "cross_process": true, "in_flight": 2},
    "conversions": {"running": 2, "queued": 1}
  }
}
```

After five empty answers of the model in a row, the status is `degraded` (503):
the answers are empty, although the model server is up. The alarm ends with the next page
that has text, or 5 minutes after the last empty answer (`SHREW_EMPTY_ALERT_S`). Then a
waiting caller can try again.

A conversion counts as `queued` from admission until it acquires its worker's
pipeline gate, and `running` until it completes, fails, is stopped, or the
client disconnects. Counts are tracked in a crash-safe lease directory
(`SHREW_CONCURRENCY_DIR`, default `<tmpdir>/shrew-concurrency`, `0700`) —
a worker that dies drops its flock, and its leases are pruned rather than
counted, so no stale count survives a crash or restart. `vlm.in_flight` is
the live machine-wide count of VLM calls holding a slot of the cross-process
`VLM_CONCURRENCY` gate. Reading `/health` never triggers model inference.

When a folder gives no answer within 1 second (a disk that stands still),
`/health` shows the last known state, and `concurrency.no_answer_from` names
it: `conversions` and `vlm` (the lease directory), `active` (the telemetry
directory). The field is absent otherwise.

`conversions.active` lists each in-flight run's live progress, so a long
document (hundreds/thousands of pages) can be watched in real time:

```json
{"conversions": {"running": 1, "queued": 0, "active": [
  {"phase": "transcribe_start", "pages_done": 1840, "total_pages": 3500,
   "rss_mb": 5120.4, "elapsed_s": 1830.0}
]}}
```

### Run diagnostics (telemetry)

Each conversion has a diagnostic trace that stays after a crash and has **no document content**,
only the server state and the evidence of a failure. When a conversion stops in
the middle of transcription (out of memory, disk full, many VLM connection errors), the
trace shows the failure.

Each conversion makes one JSONL file (appended and flushed per event, so a hard kill
loses only the last line) under `SHREW_TELEMETRY_DIR`
(default `<tmpdir>/shrew-telemetry`, `0700`), named by a content-derived run
id — never the filename. Events:

- `phase` — `rasterize_done`, `transcribe_start/done`, `assemble_start`,
  `missing_text`, `fidelity`, `json_build`, `serialize_start/done`.
- `page` — page **number**, status enum, latency ms, glyph bucket. No text.
- `sample` — a resource heartbeat (`rss_mb`, `open_fds`, `threads`,
  `disk_free_mb`, `pages_done`) every `SHREW_TELEMETRY_SAMPLE_S` seconds
  (default `10`), so a hung run still leaves a trail.
- `died_at` — on failure: the phase, the exception **class name** and a fixed
  **category** (`oom` / `disk_full` / `timeout` / `connection` / `parse` /
  `fd_exhausted` / …). The raw exception message is never stored (it can echo
  model output); the run is keyed by a hash, never the filename.

To find why a conversion failed, read the last lines of its trace: the `died_at` line (or the
last `sample` before the end of the trace) shows where the conversion stopped and the server
state at that time. Set `SHREW_TELEMETRY=0` to disable the layer entirely.
Telemetry is advisory — a failure to write it never fails a conversion.

### Failure handling (large-document resilience)

When a problem occurs during a long conversion, these rules apply:

- **The model server does not answer any more.** Then the other pages are **not** converted, and you do not get a mostly
  empty document as a good result. After `SHREW_BACKEND_DOWN_STREAK` `transport_error` pages
  one after the other (default `25`), the request ends with **HTTP 503** `{"reason": "model_backend_unavailable"}`.
  When the model server answers again, convert the document again. (A known
  cause: a 3,500-page book on a 12 GB GPU. vLLM ran out of memory after about 2/3 of
  the pages. Set `--max-num-seqs` and `--gpu-memory-utilization` for your VRAM.)
- **Empty answers for every page.** When the model server is up but gives an
  empty answer for every page, the request ends with **HTTP 422**
  `{"reason": "model_empty_answers"}` (on `/v1/convert/stream`: an `error`
  event that starts with `model_empty_answers:`). Only pages with text or ink
  count. A document with one such page keeps the file's own text, and the page is
  in `fallback_page_numbers`; without a text of its own (a scan) it is this error
  too. This is
  not a 5xx: one document can cause it, so mark that document as failed and continue with
  the next one. Some gateways give every 5xx the meaning "cannot be reached".
- **A file with content never gives an empty answer.** When the answer would have
  no text and no picture for another reason (the model gave no usable answer for
  any page, or no text was found in an HTML file), the request ends with **HTTP
  422** `{"reason": "no_text"}`. A page where the model finds nothing to read,
  such as a blank form, is no error: the answer has the picture of the page and
  the note `[Page 1: the model found no text on this page]`. A workbook without a readable sheet is an error
  too. An empty file and a blank scan are no errors.
- **Readiness after transport errors.** `/health` keeps a cached readiness stamp, so that a
  *busy* model server does not cause queued work to be rejected. After `VLM_TRANSPORT_TRIP` consecutive `transport_error`
  pages (default `3`) readiness is *tripped*: the cache is bypassed, the socket
  is re-probed, and if the probe fails `/health` returns **HTTP 503**
  `{"status": "degraded", "transport_errors": {...}}` until a probe succeeds.
  The `transport_errors` block (`consecutive`, `recent` within
  `VLM_TRANSPORT_WINDOW_S`, `tripped`) is always present in `/health`. Still:
  after swapping a model serve, prove it with a real `/v1/convert`, not the
  health probe.
- **Never skip a page.** A page that fails transcription while the model server is
  healthy (a repetition loop, or an answer in the wrong form after the second attempt) is
  **not** dropped — its rendered page image ships in `images[]` and as an
  inline image reference in the markdown, captioned
  `[Page N: transcription unavailable (<status>)]`. A human can still read the
  page the model couldn't.
- **Second attempt on a repetition loop.** A `repetition_abort` sends the page
  to try 2 — a fresh sample of the same contract (v0.4.0 default). Under the
  v0.3.x greedy ladder, `SHREW_ABORT_REROLL=1` re-runs the **same** first-pass
  config once before the enforced second attempt, because greedy decode on a batched
  model server is not deterministic across batch compositions and a looped page
  often decodes clean on a second draw.

## CLI

The `shrew convert` CLI is for the **legacy multi-stage pipeline** (hence the
Qwen examples below) — the structured shrew-ocr-preview pipeline is served
via `shrew serve` / the API above. `--markdown` prints the assembled markdown
to stdout.

```bash
pip install .

# Basic conversion
shrew convert doc.pdf -o output/ --vlm-model Qwen/Qwen3.5-35B

# OpenRouter
shrew convert doc.pdf -o output/ \
  --vlm-url https://openrouter.ai/api \
  --vlm-model qwen/qwen3.5-35b-a3b \
  --api-key sk-or-...

# Image input
shrew convert scan.png -o output/ --vlm-model Qwen/Qwen3.5-35B

# Multi-page TIFF
shrew convert scan.tiff -o output/ --vlm-model Qwen/Qwen3.5-35B

# Specific pages, skip structured extraction
shrew convert doc.pdf -o output/ --vlm-model Qwen/Qwen3.5-35B --skip-extraction --pages 1-5

# With Doc Processing model for structured extraction
shrew convert doc.pdf -o output/ --vlm-model Qwen/Qwen3.5-35B \
  --shrew-vllm-url http://localhost:8000 --async-extraction
```

## Output

CLI (legacy pipeline) output directory layout — API users get the JSON
response documented above instead:

```
output/
├── clean.md                  # Final markdown with <page N> tags
├── dirty.md                  # Raw VLM transcription
├── processing_log.json       # Timing and config
├── structured.json           # Metadata, summary, chunks, images (unless --skip-extraction flag)
├── figures/                  # Extracted figure crops
│   └── figure_page3_0.png
└── pages/
    ├── page_0001_hires.png   # 200 DPI (sent to VLM)
    ├── page_0001_display.png # 100 DPI (figure detection)
    ├── page_0001_dirty.md    # Per-page raw output
    └── page_0001_clean.md    # Per-page final output
```

## Supported file types

| Format | Extension | Notes |
|--------|-----------|-------|
| PDF | `.pdf` | Native rasterization via pypdfium2 |
| PNG | `.png` | Single page |
| JPEG | `.jpg`, `.jpeg` | Single page |
| TIFF | `.tiff`, `.tif` | Multi-page supported (one page per frame) |
| BMP | `.bmp` | Single page |
| WebP | `.webp` | Single page |
| GIF | `.gif` | First frame only |
| Word | `.docx`, `.doc` | Converted to PDF via LibreOffice |
| PowerPoint | `.pptx`, `.ppt` | One slide per page, with its speaker notes; hidden slides too |
| OpenDocument text/presentation | `.odt`, `.odp` | Converted to PDF via LibreOffice |
| Excel / OpenDocument spreadsheet | `.xlsx`, `.xlsm`, `.xls`, `.ods` | Extracted deterministically via openpyxl (per-sheet markdown tables + chart metadata); no transcription; semantic chunking skipped |
| CSV | `.csv` | Rendered directly as a markdown table; no transcription; semantic chunking skipped |
| Plain text | `.txt` | Read directly; no transcription |
| Markdown | `.md` | Read directly; no transcription |
| RTF | `.rtf` | Converted to plain text via LibreOffice; no transcription |
| HTML | `.html`, `.htm` | Parsed with BeautifulSoup (scripts/styles stripped), converted to markdown; no transcription |

## License

MIT
