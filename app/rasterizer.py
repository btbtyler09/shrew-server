"""Document page rasterization and format conversion.

Supports three input categories that need page images:
- PDF: rasterize via pypdfium2 (two resolutions per page)
- Images: create page structure directly via Pillow (multi-page TIFF supported)
- Office docs: convert to PDF via LibreOffice headless, then rasterize

Text-family inputs (txt/md/rtf/html/csv/eml/msg, plus spreadsheets) bypass
this module entirely — see text_extract.py and spreadsheet_extract.py.
"""

import errno
import logging
import math
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import pypdfium2
from PIL import Image, ImageStat

from . import scratch as _scratch
from .password import has_password
from .protected_files import check_file
from .refusal import PASSWORD, Refusal, the_file_is_the_cause

logger = logging.getLogger("shrew.rasterizer")

# PDFium (pypdfium2's C core) is not thread-safe, and its Python-side
# finalizers run on whatever thread drops the last reference — a lock around
# our own calls cannot serialize that native teardown. Worse, any PDFium
# fault (bad PDF, lifetime slip, upstream bug) is a segfault that takes the
# whole server down with every in-flight request. So all PDFium work runs in
# a short-lived SPAWNED worker process: a native crash there surfaces as a
# clean RuntimeError for that one document (exit code 139 observed in
# production on an 889-page conversion under overlapped /v1/convert/stream
# requests). The lock survives as a resource throttle — one document
# rasterizes at a time, bounding peak memory/disk pressure. RLock because
# pipeline call sites already hold it when they reach prepare_pages.


class _DrawingLock:
    """One document at a time, and beside it one small file: it does not wait until a
    book is drawn. The thread of a document says once which of the two it has."""

    def __init__(self):
        self._documents, self._small_files = threading.RLock(), threading.RLock()
        self._thread = threading.local()

    def this_thread_has_a_small_file(self, small: bool) -> None:
        self._thread.small = small

    def _lock(self):
        return self._small_files if getattr(self._thread, "small", False) else self._documents

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self._lock().acquire(blocking, timeout)

    def release(self) -> None:
        self._lock().release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


RASTERIZE_LOCK = _DrawingLock()

_MP_CTX = multiprocessing.get_context("spawn")

# Wall clock for one document's rasterization. PDFium can also HANG in native
# code on pathological PDFs; without a bound that wedges the worker (and the
# throttle lock) forever. 30 min covers 1000+-page books at 200 DPI with
# a wide margin (~2 min measured for 889 pages).
RASTER_TIMEOUT_S_DEFAULT = 1800.0


# The most memory that the process of one document may use. A small file can be made to
# need any amount. The largest picture that is accepted needs 2,400 MB.
RASTER_MAX_MB_DEFAULT = 4096.0
# The same for the reading of a workbook, and its time.
WORKBOOK_MAX_MB_DEFAULT, WORKBOOK_MAX_S_DEFAULT = 4096.0, 1800.0
_LOOK_AT_MEMORY_S = 0.25


# One drawing of a PDF page. Of 416 real pages, many of them maps and scans of large sheets, each can be
# drawn with this, 14 of them with a lower dpi. The time is that of the processor: a busy machine refuses no page.
PAGE_MAX_MB_DEFAULT, PAGE_MAX_S_DEFAULT = 2048.0, 30.0
_PAGE_HANGS = 4                        # times PAGE_MAX_S by the clock: a page that hangs uses no processor
_LOWEST_DPI, _READABLE_DPI = 72, 100
_LOOK_AT_PAGE_S = 0.05


class _PageStopped(Exception):
    """The process was stopped while it drew a page: a limit, or the system had no memory left."""


def _limit(name: str, default: float) -> float:
    """A limit from the environment; 0 = none."""
    return float(os.environ.get(name, default) or 0) or math.inf


def _processor_s(pid: int) -> float:
    """The processor time of a process. 0 when the system does not say it."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            times = f.read().rpartition(")")[2].split()
        return (int(times[11]) + int(times[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return 0.0


class _PageWatch:
    """What a drawing process has told about its pages, and the limits of the present one."""

    def __init__(self):
        self.page, self.images, self.dims, self.total, self.killed, self.form = None, {}, {}, None, False, False
        self.crashed = False
        self.damaged: list[int] = []
        self.most_mb = min(_limit("SHREW_PAGE_MAX_MB", PAGE_MAX_MB_DEFAULT), _limit("SHREW_RASTER_MAX_MB", RASTER_MAX_MB_DEFAULT))
        self.most_s = _limit("SHREW_PAGE_MAX_S", PAGE_MAX_S_DEFAULT)

    def told(self, pid: int, what: str, *values) -> None:
        if what == "pages":
            self.total = values[0]
        elif what == "damaged":
            self.damaged.append(values[0])
        elif what == "form":
            self.form = True
        elif what == "drawing":
            self.page, self.since, self.clock = values[0], _processor_s(pid), time.monotonic()
        else:
            page, size, images = values
            self.page, self.dims[page] = None, size
            if images:
                self.images[page] = images

    def look(self, pid: int) -> None:
        if self.page is None:
            return
        mb, seconds = _own_memory_mb(pid), _processor_s(pid) - self.since
        if mb > self.most_mb or seconds > self.most_s or time.monotonic() - self.clock > _PAGE_HANGS * self.most_s:
            logger.warning("page %d: its process used %.0f MB and %.0f s; it is stopped", self.page, mb, seconds)
            raise _PageStopped


def _own_memory_mb(pid: int) -> float:
    """The memory of a process without files and tmpfs. 0 when the system does not say it."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as f:
            return next((int(line.split()[1]) / 1024 for line in f if line.startswith("RssAnon:")), 0.0)
    except (OSError, ValueError):
        return 0.0


def _group_memory_mb(group: int) -> float:
    """The same for all processes of a group: LibreOffice is started by a script, and works in a process below it."""
    total = 0.0
    for name in os.listdir("/proc") if os.path.isdir("/proc") else ():
        if name.isdigit():
            try:
                if os.getpgid(int(name)) == group:
                    total += _own_memory_mb(int(name))
            except OSError:                     # it has ended
                pass
    return total


_CLOCK_FOR_WORK = 2             # a workbook gets so many times its processor time on the clock


class _Work:
    """What a process does: its memory limit, and the sentences for the user when it does not come to an end."""

    def __init__(self, timeout: float):
        self.most_mb = _limit("SHREW_RASTER_MAX_MB", RASTER_MAX_MB_DEFAULT)
        self.too_much = (f"The document needs more than {self.most_mb:,.0f} MB of memory. It was not converted. Other documents are not "
                         "affected. Save the file again from its source, or increase SHREW_RASTER_MAX_MB.")
        self.too_slow = (f"Rasterization timed out after {timeout:.0f}s. The document was not converted. Other documents "
                         "are not affected. Increase SHREW_RASTER_TIMEOUT_S, or split the document.")

    most_s = math.inf               # processor time; only a workbook has this limit

    failed = ("Rasterization failed. The document was not converted. Make sure that the file opens, then convert it again.")

    def crashed(self, code) -> str:
        return (f"Rasterization crashed (exit code {code}). The document was not converted. Possibly it "
                "is a malformed PDF. Save the PDF again from its source, then convert the new file.")


class _WorkbookWork(_Work):
    def __init__(self, timeout: float):
        self.most_mb = _limit("SHREW_WORKBOOK_MAX_MB", WORKBOOK_MAX_MB_DEFAULT)
        self.too_much = (f"The workbook needs more than {self.most_mb:,.0f} MB of memory. It was not converted. Other documents are not "
                         "affected. Split the workbook, or increase SHREW_WORKBOOK_MAX_MB on the server.")
        self.most_s = timeout / _CLOCK_FOR_WORK
        self.too_slow = (f"The workbook was not read after {timeout:g} s. It was not converted. Other documents are not affected. "
                         "Convert it again when the server has less work.")
        self.too_long = (f"The workbook needs more than {self.most_s:g} s of processor time. It was not converted. Other documents "
                         "are not affected. Split the workbook, or increase SHREW_WORKBOOK_MAX_S on the server.")

    failed = "The workbook was not converted: it cannot be read. Open it in Excel, save it again, then convert the new file."

    def crashed(self, code) -> str:
        return (f"The reading of the workbook ended without a result (exit code {code}). It was not converted. Possibly the server "
                "had no memory left. Convert it again, or split the workbook.")


def _wait_for_result(recv, pid: int, timeout: float, watch: _PageWatch | None = None, work: _Work | None = None):
    """What the process has sent at its end, or None after `timeout`. EOFError: it ended without a word."""
    work = work or _Work(timeout)
    limit = work.most_mb
    step = _LOOK_AT_PAGE_S if watch else _LOOK_AT_MEMORY_S if min(limit, work.most_s) < math.inf else timeout
    looked = time.monotonic()
    end = looked + timeout
    while True:
        if recv.poll(max(0.0, min(step, end - time.monotonic()))):
            message = recv.recv()
            if message[0] != "told":
                return message
            watch.told(pid, *message[1])
            if time.monotonic() < min(end, looked + step):
                continue
        looked = time.monotonic()
        if watch:
            watch.look(pid)
        used = _own_memory_mb(pid)
        if used > limit:
            logger.warning("the process of a document used %.0f MB of memory; it is stopped", used)
            raise Refusal(work.too_much, "memory_limit")
        if work.most_s < math.inf and _processor_s(pid) > work.most_s:
            raise Refusal(work.too_long, "time_limit")
        if time.monotonic() >= end:
            return None


def _tell(*what) -> None:
    """Say something to the server while the work goes on. Set in the drawing process only."""


def _end_with_the_server() -> None:
    """When the server process is killed, nobody waits for the drawing, and nobody stops it at its limits."""
    multiprocessing.parent_process().join()
    os._exit(1)


def _isolated_entry(conn, fn_name: str, args: tuple) -> None:
    """Worker-process entry: run a rasterizer function and pipe back the result.

    Runs in a fresh spawn'd interpreter — this module is re-imported there, so
    the target is resolved by name (closures/monkeypatches don't cross spawn).
    """
    # The child's stderr is inherited from the server process, so configure
    # logging to preserve the per-10-pages progress lines operators rely on.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    threading.Thread(target=_end_with_the_server, daemon=True).start()
    # Test-only fault injection: spawn children inherit os.environ, and a
    # fresh import can't see pytest monkeypatches — env vars are the only
    # practical way to make the worker crash/hang on demand in tests.
    if os.environ.get("SHREW_RASTER_TEST_CRASH"):
        os.kill(os.getpid(), signal.SIGSEGV)
    if os.environ.get("SHREW_RASTER_TEST_HANG"):
        time.sleep(float(os.environ["SHREW_RASTER_TEST_HANG"]))
    if os.environ.get("SHREW_RASTER_TEST_SPIN"):
        while time.process_time() < float(os.environ["SHREW_RASTER_TEST_SPIN"]):
            pass
    if os.environ.get("SHREW_RASTER_TEST_MB"):
        held = []
        for _ in range(int(os.environ["SHREW_RASTER_TEST_MB"]) // 10):
            held.append(b"x" * 10_000_000)
            time.sleep(0.02)
    global _tell
    def _tell(*what):
        conn.send(("told", what))
    try:
        result = globals()[fn_name](*args)
        conn.send(("ok", result))
    except Refusal as e:
        if e.__cause__:                 # it does not go to the server with the refusal
            logger.warning("the document is refused: %s: %s", type(e.__cause__).__name__, e.__cause__)
        conn.send(("refused", e))
    except Exception as e:  # noqa: BLE001 - the server writes it into its log
        import traceback
        conn.send(("full" if _scratch.is_full_error(e) else "err", traceback.format_exc()))
    finally:
        conn.close()


def _run_isolated(fn_name: str, *args, watch: _PageWatch | None = None, timeout: float | None = None, kind: type[_Work] = _Work):
    """Run a module-level rasterizer function in an isolated worker process.

    Returns its result, or raises RuntimeError if the worker segfaults, hangs
    past the timeout, or errors — the server process itself is never at risk.
    SHREW_RASTER_INPROC=1 skips the subprocess (debugging escape hatch; the
    crash containment is gone but the fixed close-ordering still applies).
    With a ``watch``, raises _PageStopped when the present page needs too much.
    """
    with RASTERIZE_LOCK:
        if os.environ.get("SHREW_RASTER_INPROC") == "1":
            return globals()[fn_name](*args)

        if timeout is None:
            timeout = float(os.environ.get("SHREW_RASTER_TIMEOUT_S", RASTER_TIMEOUT_S_DEFAULT))
        work = kind(timeout)
        recv, send = _MP_CTX.Pipe(duplex=False)
        proc = _MP_CTX.Process(
            target=_isolated_entry, args=(send, fn_name, args), daemon=True)
        proc.start()
        send.close()  # parent keeps only the read end
        try:
            try:
                message = _wait_for_result(recv, proc.pid, timeout, watch, work)
            except EOFError:
                # Worker died before sending — native crash (segfault) path.
                proc.join(5)
                if watch and watch.total is not None and proc.exitcode == -signal.SIGKILL:
                    watch.killed = True                 # the system had no memory left
                    raise _PageStopped from None
                raise Refusal(work.crashed(proc.exitcode), "crashed") from None
            if message is None:
                raise Refusal(work.too_slow, "timed_out")
            status, payload = message
            if status == "refused":
                raise payload
            if status == "full":
                raise OSError(errno.ENOSPC, "no room for the work of a document")
            if status == "err":
                logger.warning("the process of a document failed:\n%s", payload)
                raise Refusal(work.failed, "crashed")
            return payload
        finally:
            recv.close()
            if proc.is_alive():
                proc.terminate()
            proc.join(5)
            if proc.is_alive():  # terminate ignored (stuck in native code)
                proc.kill()
                proc.join(5)


def read_large_workbook(fn_name: str, *args):
    """A function of spreadsheet_extract in a process of its own, with SHREW_WORKBOOK_MAX_MB and SHREW_WORKBOOK_MAX_S.
    It has the place of a drawing, so not more than two such processes use memory at the same time."""
    timeout = min(_limit("SHREW_WORKBOOK_MAX_S", WORKBOOK_MAX_S_DEFAULT), 1e6) * _CLOCK_FOR_WORK
    return _run_isolated("_workbook_worker", fn_name, args, timeout=timeout, kind=_WorkbookWork)


def _workbook_worker(fn_name: str, args: tuple):
    from . import spreadsheet_extract
    return getattr(spreadsheet_extract, fn_name)(*args)


_CONTAINER_MEMORY = "/sys/fs/cgroup/memory.max"


def limits_too_large(places: int) -> str | None:
    """A sentence when ``places`` processes can together use more memory than the container has."""
    try:
        with open(_CONTAINER_MEMORY, encoding="ascii") as f:
            has = int(f.read()) / 2 ** 20
    except (OSError, ValueError):               # no container, or no limit ("max")
        return None
    largest = max(_limit("SHREW_RASTER_MAX_MB", RASTER_MAX_MB_DEFAULT), _limit("SHREW_WORKBOOK_MAX_MB", WORKBOOK_MAX_MB_DEFAULT))
    if places * largest <= has:
        return None
    uses = f"{places} x {largest:,.0f} MB" if largest < math.inf else "memory without a limit"
    return (f"The memory limit of the container is {has:,.0f} MB, and very large documents can use {uses}. The system can then end the "
            "server. Set SHREW_RASTER_MAX_MB and SHREW_WORKBOOK_MAX_MB to a smaller value, or give the container more memory.")


# Long-edge ceiling for a rendered page, in pixels. A fixed DPI is blind to the
# page's physical size: a poster-sized page (or one with corrupt MediaBox
# metadata) rendered at 200 DPI produces a 300-700 MP image, which PIL then
# refuses to open (decompression-bomb guard, ~179 MP) — the doc 500s before the
# model transform ever runs. Clamping the long edge loses nothing: the bucket
# transform downsizes to at most 2304x3072 anyway, and the routing rule is
# scale-invariant (effective glyph = native_glyph_px * min(bw/w, bh/h); halving
# the render halves both factors' numerator and denominator alike), so the
# bucket choice is unchanged as long as the clamp stays above the B3 grid.
RENDER_MAX_LONG_EDGE = 6000


def _clamped_scale(page, dpi: float) -> float:
    """Render scale for `dpi`, reduced if the page's long edge would exceed
    RENDER_MAX_LONG_EDGE px. pdfium page sizes are in points (1/72 inch)."""
    scale = dpi / 72
    w, h = page.get_size()
    long_edge = max(w, h) * scale
    if long_edge > RENDER_MAX_LONG_EDGE:
        scale *= RENDER_MAX_LONG_EDGE / long_edge
    return scale

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp", ".gif"}
OFFICE_EXTENSIONS = {".docx", ".pptx", ".doc", ".ppt", ".odt", ".odp"}
SLIDE_EXTENSIONS = {".pptx", ".ppt", ".odp"}
SPREADSHEET_EXTENSIONS = {".xlsx", ".xlsm", ".xls", ".ods"}
TEXT_EXTENSIONS = {".txt", ".md", ".rtf", ".html", ".htm", ".eml", ".msg"}
CSV_EXTENSION = ".csv"

# Cap image dimensions to prevent OOM
MAX_IMAGE_DIM = 10000


def unsupported_file_type(ext: str) -> str:
    return (f"Unsupported file type: {ext}. Send a PDF, an image, an office document, a spreadsheet, "
            "a text file or a mail.")


def classify_file(file_path: str) -> str:
    """Classify input file by extension.

    Returns 'pdf', 'image', 'office', 'spreadsheet', 'text', or 'csv'.
    Raises ValueError for unsupported extensions.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return "pdf"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in OFFICE_EXTENSIONS:
        return "office"
    if ext in SPREADSHEET_EXTENSIONS:
        return "spreadsheet"
    if ext in TEXT_EXTENSIONS:
        return "text"
    if ext == CSV_EXTENSION:
        return "csv"
    raise ValueError(unsupported_file_type(ext))


# Calibri, Cambria and Consolas are in no free image. Without these rules
# fontconfig gives a typewriter font for each unknown name, and LibreOffice then
# puts the letters of another font at its widths: gaps in the words, and letters
# on each other. A font that is in the image is always used first.
_SANS = ("Liberation Sans", "Arimo", "DejaVu Sans", "Noto Sans")
_REPLACED = [
    (("Calibri",), ("Carlito", *_SANS)),
    (("Cambria",), ("Caladea", "Liberation Serif", "Tinos", "DejaVu Serif", "Noto Serif")),
    (("Consolas", "Lucida Console", "Lucida Sans Typewriter", "Cascadia Code", "Cascadia Mono", "Menlo", "Monaco",
      "Andale Mono", "DejaVu Sans Mono", "Source Code Pro", "Inconsolata", "Fira Code", "JetBrains Mono", "Roboto Mono"),
     ("Liberation Mono", "Cousine", "DejaVu Sans Mono", "Noto Sans Mono")),
]


def font_rules(folder: str) -> str:
    """Write the font rules for LibreOffice into the folder and give their path.
    The rules of the system come first."""
    from html import escape
    system = escape(os.environ.get("FONTCONFIG_FILE") or "/etc/fonts/fonts.conf")
    aliases = "".join(
        f'  <alias binding="same"><family>{name}</family>\n    <accept>'
        + "".join(f"<family>{other}</family>" for other in others) + "</accept></alias>\n"
        for names, others in _REPLACED for name in names)
    last = "".join(f"<string>{name}</string>" for name in _SANS)
    path = os.path.join(folder, "shrew-fonts.conf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <include ignore_missing="yes">{system}</include>
{aliases}  <match target="pattern">
    <test qual="all" name="family" compare="not_eq"><string>monospace</string></test>
    <edit name="family" mode="append_last">{last}</edit>
  </match>
</fontconfig>
""")
    return path


def warn_without_fonts() -> None:
    """Say it at the start when the image has no good font for Office files."""
    try:
        found = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return
    names = {name.strip() for line in found.splitlines() for name in line.split(",")}
    if not names & {"Carlito", *_SANS}:
        logger.warning("no font for Office files: install Liberation (or Carlito) in the image. Without it, "
                       "pages of presentations can have letters on each other, and wrong numbers in the text")


# With less room than this a failed conversion says nothing about the document.
_LO_NEEDS_BYTES = 32 * 2 ** 20


# Its words when it does not know the file, or knows it as a file of another kind.
_LO_CANNOT_READ = ("source file could not be loaded", "no export filter for")


class _LibreOfficeCrash(Refusal):
    """LibreOffice ended with an error of its own, before the time limit."""


def _may_be_cut(path: str, sizes: set[int]) -> bool:
    """Is this file perhaps only the start of the result? LibreOffice 25.8 (Alpine) ends
    with 0 when the disk is full, and the first blocks of the file stay. A PDF and a ZIP
    file have an end mark. A text has none: it can be cut when it fills whole blocks, and
    it is whole when two tries give the same size (``sizes``: of the tries before)."""
    size = os.path.getsize(path)
    if path.endswith(".pdf"):
        with open(path, "rb") as f:
            f.seek(max(0, size - 1024))
            return b"%%EOF" not in f.read()
    if path.endswith((".docx", ".odp", ".pptx", ".xlsx")):
        return not zipfile.is_zipfile(path)
    if not path.endswith(".txt"):
        return False
    again = size in sizes
    sizes.add(size)
    return size % 4096 == 0 and (not again or shutil.disk_usage(os.path.dirname(path)).free < _LO_NEEDS_BYTES)


def run_libreoffice(convert_to: str, src_path: str, outdir: str,
                    timeout: float = 120.0, binary: str = "libreoffice") -> None:
    """Run one LibreOffice conversion, and once more with a new profile when it
    crashes: about 1 of 100 first conversions in a fresh container ends with
    "Unspecified Application Error", and the same file works in the next try.
    It has the place of a drawing: not more than two such processes use memory at the same time."""
    with RASTERIZE_LOCK:
        _run_libreoffice(convert_to, src_path, outdir, timeout, binary)


def _run_libreoffice(convert_to: str, src_path: str, outdir: str, timeout: float, binary: str) -> None:
    end = time.monotonic() + timeout            # both tries together have one time limit
    sizes: set[int] = set()
    try:
        return _run_libreoffice_once(convert_to, src_path, outdir, timeout, binary, sizes)
    except _LibreOfficeCrash as e:
        first, left = e, end - time.monotonic()
    logger.warning("%s", str(first).strip()[:300])
    if left >= 10:
        logger.warning("trying once more")
        try:
            return _run_libreoffice_once(convert_to, src_path, outdir, left, binary, sizes)
        except _LibreOfficeCrash as e:
            if e.reason == first.reason:
                raise
    # It says sometimes that it cannot load a good file, when it gets no process from the system: both tries must say so.
    raise _LibreOfficeCrash(str(first), "crashed") from first


def _run_libreoffice_once(convert_to: str, src_path: str, outdir: str, timeout: float, binary: str,
                          sizes: set[int]) -> None:
    """Run ONE isolated LibreOffice headless conversion. Shared by the
    office→pdf, xls/ods→xlsx, and rtf→txt call sites.

    Two hardenings over a bare subprocess.run:
    - a unique ``-env:UserInstallation`` profile per invocation — concurrent
      conversions otherwise contend on the singleton profile lock and
      spuriously fail;
    - ``start_new_session`` + process-group SIGKILL at the limits of time and memory —
      ``subprocess.run(timeout=)`` kills only the wrapper, and an orphaned
      ``soffice.bin`` holding the profile lock poisons every later
      conversion on the host.
    """
    basename = os.path.basename(src_path)
    profile = tempfile.mkdtemp(prefix="shrew_lo_")
    # A folder of its own: half a file of a try that crashed must not look like the result.
    done = tempfile.mkdtemp(prefix="lo_", dir=outdir)
    cmd = [binary, "--headless",
           f"-env:UserInstallation=file://{profile}",
           "--convert-to", convert_to, "--outdir", done, src_path]
    try:
        try:
            # HOME/XDG -> the per-call profile dir: LibreOffice otherwise
            # writes dconf/config state under the real HOME on disk.
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True,
                env={**_scratch.child_env(home=profile), "FONTCONFIG_FILE": font_rules(profile)})
        except FileNotFoundError:
            raise Refusal(
                "LibreOffice is not installed. "
                "Install it to process office documents: apt install libreoffice")
        work, end = _Work(timeout), time.monotonic() + timeout
        step = _LOOK_AT_MEMORY_S if work.most_mb < math.inf else timeout
        try:
            while True:
                try:
                    _out, err = proc.communicate(timeout=max(0.0, min(step, end - time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    used = _group_memory_mb(proc.pid) if work.most_mb < math.inf else 0.0
                    if used > work.most_mb:
                        logger.warning("LibreOffice used %.0f MB of memory; it is stopped", used)
                        raise Refusal(work.too_much, "memory_limit") from None
                    if time.monotonic() >= end:
                        raise Refusal(
                            f"LibreOffice conversion timed out after {timeout:.0f}s. The document was not "
                            "converted. Split the document, then convert the parts.", "timed_out") from None
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
            raise
        # 25.8 (Alpine) ends with 0 after an error too. On a full disk its lock file stays (".~lock.a.pdf#").
        results = [name for name in os.listdir(done) if not name.startswith(".~lock.")]
        if proc.returncode != 0 or not results or any(_may_be_cut(os.path.join(done, name), sizes) for name in results):
            logger.warning("LibreOffice ended with code %s for %s: %s", proc.returncode, basename, err.strip()[:2000])
            if shutil.disk_usage(outdir).free < _LO_NEEDS_BYTES or _scratch.is_full_error(OSError(err)):
                raise OSError(errno.ENOSPC, "no room for the LibreOffice conversion")
            if has_password(src_path):
                raise Refusal(PASSWORD, "password")
            raise _LibreOfficeCrash(
                "LibreOffice conversion failed. The document was not converted. Make sure that the file opens, then "
                "convert it again.", "not_readable" if any(words in err for words in _LO_CANNOT_READ) else "crashed")
        for name in results:
            os.replace(os.path.join(done, name), os.path.join(outdir, name))
    finally:
        shutil.rmtree(profile, ignore_errors=True)
        shutil.rmtree(done, ignore_errors=True)


TEXT_DOCUMENTS = {".docx", ".doc", ".odt"}


def word_file(path: str, output_dir: str) -> str:
    """A file that `word_text` can read: the file itself, or a .docx or .odp made
    from an old .doc or .ppt (once for each conversion)."""
    stem, ext = os.path.splitext(os.path.basename(path))
    kind = {".doc": "docx", ".ppt": "odp"}.get(ext.lower())
    if kind is None:
        return path
    folder = os.path.join(output_dir, "word")
    new = os.path.join(folder, f"{stem}.{kind}")
    if not os.path.exists(new):
        os.makedirs(folder, exist_ok=True)
        run_libreoffice(kind, path, folder)
    return new


def _copy_to_print(path: str, output_dir: str) -> str:
    """The file, or a copy: with the text as it is after the tracked changes, and
    with the signs that are stored as a letter in a symbol font."""
    from . import symbols, word_text
    from .spreadsheet_extract import check_workbook_zip_size
    try:
        if path.lower().endswith(".ppt"):
            with open(path, "rb") as f:
                if not symbols.names_a_font(f.read()):
                    return path
        source = word_file(path, output_dir)
        check_workbook_zip_size(source)
        if not (word_text.has_changes(source) or word_text.has_signs(source)
                or word_text.has_first_line_bullets(source) or word_text.shows_its_name(source)):
            return path
        folder = os.path.join(output_dir, "accepted")
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, os.path.basename(source))
        word_text.accept_changes(source, target + ".part", path)
        os.replace(target + ".part", target)
        return target
    except Exception as e:  # noqa: BLE001 - the pipeline names it; the pages must not be lost
        logger.warning("no copy without tracked changes and symbol fonts: %s", type(e).__name__)
        return path


def changes_were_accepted(output_dir: str) -> bool:
    folder = os.path.join(output_dir, "accepted")
    return os.path.isdir(folder) and any(not name.endswith(".part") for name in os.listdir(folder))


def convert_office_to_pdf(office_path: str, output_dir: str) -> str:
    """Convert an office document (docx/pptx/odt/odp/doc/ppt) to PDF
    using LibreOffice headless.

    Returns path to the converted PDF file.
    Raises RuntimeError if LibreOffice is not installed or conversion fails.
    """
    basename = os.path.basename(office_path)
    logger.info(f"Converting {basename} to PDF via LibreOffice")

    ext = os.path.splitext(basename)[1].lower()
    slides = ext in SLIDE_EXTENSIONS
    if ext in TEXT_DOCUMENTS or slides:
        office_path = _copy_to_print(office_path, output_dir)
    # Without this option a hidden slide is left out, and nothing says so.
    run_libreoffice('pdf:impress_pdf_Export:{"ExportHiddenSlides":{"type":"boolean","value":"true"}}' if slides else "pdf",
                    office_path, output_dir)

    stem = os.path.splitext(basename)[0]
    pdf_path = os.path.join(output_dir, f"{stem}.pdf")
    if not os.path.exists(pdf_path):
        raise Refusal(
            "The LibreOffice conversion gave no PDF. The document was not converted. Make sure that the file opens, "
            "then convert it again.", "crashed"
        )

    logger.info(f"Converted {basename} → {stem}.pdf")
    return pdf_path


# Frame cap for multi-page TIFF input: page count is otherwise entirely
# attacker-controlled (a 10k-frame TIFF = 10k rasterizations + 10k VLM calls
# on one pipeline slot).
IMAGE_MAX_FRAMES = int(os.environ.get("IMAGE_MAX_FRAMES", "500"))


# Pillow refuses a picture of more than 178,956,970 points, and a scan of 36 x 48 inches
# at 400 dots per inch has 276 million. So above that number the memory decides.
_PILLOW_MAX_PIXELS = 178956970
IMAGE_MAX_MB = float(os.environ.get("IMAGE_MAX_MB", "1200"))
# Bytes for each point while a picture is opened and brought to RGB.
_POINT_BYTES = {"1": 2, "L": 1, "RGB": 4, "P": 5}
# Other formats, such as WebP, need several copies of the whole picture to open it.
_LEAN_FORMATS = {"TIFF", "JPEG", "PNG", "BMP"}


class PictureTooLarge(Refusal):
    reason = "file_too_large"


def picture_memory_mb(mode: str, width: int, height: int, kind: str = "TIFF") -> float:
    return width * height * (_POINT_BYTES.get(mode, 8) if kind in _LEAN_FORMATS else 16) / 1e6


def check_picture_size(mode: str, width: int, height: int, kind: str = "TIFF") -> None:
    needed = picture_memory_mb(mode, width, height, kind)
    if width * height > _PILLOW_MAX_PIXELS and needed > IMAGE_MAX_MB:
        raise PictureTooLarge(
            f"The picture is too large: {width} x {height} points need {needed:,.0f} MB of memory, and the limit is "
            f"{IMAGE_MAX_MB:,.0f} MB. The document was not converted. Save the picture with a lower resolution, "
            "for example 200 dots per inch, then convert the new file.")


# The EXIF number for how the camera was held, and what makes the picture upright.
_UPRIGHT = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
            5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90}


def _on_paper(img) -> Image.Image:
    """The picture in RGB. What is transparent becomes white, and black under a light text."""
    if not (img.mode in ("RGBA", "LA", "PA", "La", "RGBa") or "transparency" in img.info):
        return img if img.mode == "RGB" else img.convert("RGB")
    if img.mode not in ("RGBA", "LA"):
        img = img.convert("RGBA")
    if img.getextrema()[-1][0] == 255:
        return img.convert("RGB")
    small = img.reduce(max(1, max(img.size) // 1000))       # enough to see if the text is light
    alpha = small.getchannel("A")
    light = alpha.getbbox() and ImageStat.Stat(small.convert("L"), mask=alpha).mean[0] > 200
    paper = Image.new("RGB", img.size, "black" if light else "white")
    paper.paste(img, mask=img)
    return paper


def _grey_on_paper(img) -> Image.Image:
    """The same as _on_paper for a picture in black, white and grey, but it stays grey: one byte for each point, not nine."""
    clear = img.info.get("transparency")
    grey = img.convert("L") if img.mode == "1" else img
    if clear is None:
        return grey
    counts = grey.histogram()
    counts[clear] = 0
    light = sum(counts) and sum(v * n for v, n in enumerate(counts)) / sum(counts) > 200
    return grey.point([(0 if light else 255) if v == clear else v for v in range(256)])


def _page_picture(img) -> Image.Image:
    """The picture as a viewer shows it, in RGB, at most MAX_IMAGE_DIM long."""
    page = _smaller_picture(img)
    turn = _UPRIGHT.get(img.getexif().get(0x0112))      # after the reading: a TIFF is upright then, without this number
    return page.transpose(turn) if turn is not None else page


def _smaller_picture(img) -> Image.Image:
    """The picture in RGB, at most MAX_IMAGE_DIM long. A picture in black, white and grey
    gets its three colours after it is made smaller: the points are the same, the memory is not."""
    img.load()
    w, h = img.size
    if max(w, h) <= MAX_IMAGE_DIM:
        page = _on_paper(img)
        return page.copy() if page is img else page     # the caller closes the file
    source = _grey_on_paper(img) if img.mode in ("1", "L") else _on_paper(img)
    if w * h > _PILLOW_MAX_PIXELS:  # resize would need half of the memory of the picture once more
        source = source.reduce(max(2, max(w, h) // MAX_IMAGE_DIM))
        w, h = source.size
    scale = min(1, MAX_IMAGE_DIM / max(w, h))
    smaller = source.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return smaller if smaller.mode == "RGB" else smaller.convert("RGB")


def _image_worker(
    image_path: str,
    pages_dir: str,
    low_dpi: int,
    high_dpi: int,
) -> tuple[dict[int, tuple[str, str]], int, dict[int, tuple[float, float]]]:
    """All native image decoding for one upload (isolated worker).

    Pillow's C codecs (libtiff/libjpeg/libwebp/giflib) fault on crafted
    inputs exactly like PDFium does — same containment contract as
    _raster_worker: this runs in the spawned worker so a codec crash costs
    one conversion, not the server.
    """
    basename = os.path.basename(image_path)
    ext = os.path.splitext(image_path)[1].lower()

    # Our own limit (check_picture_size) stands in place of the one of Pillow, only here.
    pillow_limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    img = None
    try:
        with the_file_is_the_cause(NOT_READABLE):
            img = Image.open(image_path)
        n_frames = getattr(img, "n_frames", 1)
        is_multipage_tiff = img.format == "TIFF" and n_frames > 1
        if n_frames > 1 and not is_multipage_tiff:       # an animation, or a photo with a preview
            logger.warning(f"{img.format} with {n_frames} frames: the first one is the page")
            n_frames = 1
        in_file = n_frames
        if n_frames > IMAGE_MAX_FRAMES:
            logger.warning(
                f"{basename}: {n_frames} frames exceeds IMAGE_MAX_FRAMES="
                f"{IMAGE_MAX_FRAMES}; processing the first {IMAGE_MAX_FRAMES}")
            n_frames = IMAGE_MAX_FRAMES

        if is_multipage_tiff:
            logger.info(f"Multi-page TIFF: {n_frames} pages from {basename}")
        else:
            logger.info(f"Image input: {basename}")

        # Get native DPI (default 150 if not embedded)
        dpi_info = img.info.get("dpi")
        native_dpi = dpi_info[0] if dpi_info and dpi_info[0] > 0 else 150

        display_scale = low_dpi / high_dpi
        page_images: dict[int, tuple[str, str]] = {}
        page_dims: dict[int, tuple[float, float]] = {}

        for frame_idx in range(n_frames):
            if n_frames > 1:
                with the_file_is_the_cause(NOT_READABLE):
                    img.seek(frame_idx)

            page_no = frame_idx + 1
            check_picture_size(img.mode, *img.size, img.format)
            with the_file_is_the_cause(NOT_READABLE):
                frame = _page_picture(img)
            if max(img.size) > MAX_IMAGE_DIM:
                logger.info(f"  Page {page_no}: resized to {frame.width}x{frame.height} (capped at {MAX_IMAGE_DIM}px)")
            w, h = frame.size
            if n_frames == 1:
                img.close()  # its memory is not needed any more

            # Save hires version (original size or capped)
            hires_path = os.path.join(pages_dir, f"page_{page_no:04d}_hires.png")
            frame.save(hires_path)

            # Save display version (scaled down)
            dw, dh = max(1, int(w * display_scale)), max(1, int(h * display_scale))
            display = frame.resize((dw, dh), Image.LANCZOS)
            display_path = os.path.join(pages_dir, f"page_{page_no:04d}_display.png")
            display.save(display_path)
            display.close()
            frame.close()

            page_images[page_no] = (display_path, hires_path)
            # Dimensions in PDF points (1/72 inch)
            page_dims[page_no] = (w * 72 / native_dpi, h * 72 / native_dpi)

            if page_no % 10 == 0 or page_no == n_frames:
                logger.info(f"  Prepared page {page_no}/{n_frames}")

        logger.info(f"Prepared {n_frames} page(s) from {basename}")
        return page_images, in_file, page_dims
    finally:
        Image.MAX_IMAGE_PIXELS = pillow_limit
        if img is not None:
            img.close()


def prepare_image_pages(
    image_path: str,
    output_dir: str,
    low_dpi: int = 100,
    high_dpi: int = 200,
) -> tuple[dict[int, tuple[Path, Path]], int, dict[int, tuple[float, float]]]:
    """Create display+hires page PNGs from an image file (crash-isolated).

    Multi-page TIFFs produce one page per frame (capped at IMAGE_MAX_FRAMES; the
    total is the number in the file). Other formats use the first frame only.

    Returns:
        (page_images, total_pages, page_dims) matching the rasterize_pages contract.
    """
    pages_dir = os.path.join(output_dir, "pages")
    os.makedirs(pages_dir, exist_ok=True)
    raw_images, total_pages, page_dims = _run_isolated(
        "_image_worker", image_path, pages_dir, low_dpi, high_dpi)
    page_images = {n: (Path(d), Path(h)) for n, (d, h) in raw_images.items()}
    return page_images, total_pages, page_dims


def prepare_pages(
    file_path: str,
    output_dir: str,
    low_dpi: int = 100,
    high_dpi: int = 200,
    page_range: tuple[int, int] | None = None,
) -> tuple[dict[int, tuple[Path, Path]], int, dict[int, tuple[float, float]]]:
    """Prepare page images from any supported file format.

    Unified entry point that handles PDFs, images, and office documents.

    Returns:
        (page_images, total_pages, page_dims) where:
        - page_images: {page_no: (display_path, hires_path)}
        - total_pages: int
        - page_dims: {page_no: (width_pts, height_pts)}
    """
    file_type = classify_file(file_path)

    if file_type == "image":
        if page_range:
            logger.warning("page_range ignored for image input")
        return prepare_image_pages(file_path, output_dir, low_dpi, high_dpi)

    if file_type == "office":
        check_file(file_path)
        file_path = convert_office_to_pdf(file_path, output_dir)
    elif file_type in {"text", "csv", "spreadsheet"}:
        raise ValueError(
            f"Text/CSV/spreadsheet input should bypass prepare_pages "
            f"(file_type={file_type})"
        )

    # PDF path (original or converted from office/spreadsheet).
    # One isolated worker call does count + dims + rendering in a single
    # document open — see _run_isolated for the crash-containment contract.
    pages_dir = os.path.join(output_dir, "pages")
    os.makedirs(pages_dir, exist_ok=True)
    logger.info(f"Rasterizing {os.path.basename(file_path)} in isolated worker")
    page_images, total_pages, page_dims = _draw_pages(file_path, pages_dir, low_dpi, high_dpi, page_range)
    logger.info(f"Rasterized {len(page_images)} pages to {pages_dir}")
    return page_images, total_pages, page_dims


class PageImages(dict):
    """{page: (display, hires)}. ``notes`` names the pages that were drawn smaller or not at all."""

    def __init__(self, images=(), notes=()):
        super().__init__(images)
        self.notes = list(notes)


def drawn_smaller(page: int, dpi: int, asked: int) -> dict:
    return {"page": page, "dpi": dpi, "note": f"Page {page} was drawn at {dpi or 'less than 1'} dpi, because it needs too much memory or time "
            f"at {asked} dpi." + (" Small text on it can be unreadable." if dpi < _READABLE_DPI else "")}


def _needs(watch: _PageWatch) -> str:
    limits = [f"{watch.most_mb:,.0f} MB of memory"] * (watch.most_mb < math.inf) + [f"{watch.most_s:.0f} s"] * (watch.most_s < math.inf)
    return "more than " + " or ".join(limits) if limits else "more memory than the server has"


def _not_drawn(page: int, watch: _PageWatch, dpi: int) -> dict:
    return {"page": page, "dpi": None, "note": f"Page {page} could not be drawn: it needs {_needs(watch)}, also at {dpi} dpi. "
            "The other pages are not affected."}


def _damaged(page: int) -> dict:
    return {"page": page, "dpi": None, "note": f"Page {page} could not be drawn: it is damaged in the file. The other pages are not affected."}


def _draw_pages(pdf_path: str, pages_dir: str, low_dpi: int, high_dpi: int, page_range: tuple[int, int] | None):
    """(PageImages, number of pages, {page: size}). One process draws all pages, and each drawing has
    its limits. A page that reaches one is drawn again alone, so the memory that earlier pages left
    behind does not count; if it still needs too much, smaller. The other pages go on in a new process.
    When the form fields are the cause, the page is drawn without their values."""
    end = time.monotonic() + float(os.environ.get("SHREW_RASTER_TIMEOUT_S", RASTER_TIMEOUT_S_DEFAULT))
    images, dims, notes, damaged, first, with_fields = {}, {}, [], set(), 1, True

    def draw(low, high, pages, fields=True):
        """The page at which the process was stopped, or None, and what it has told."""
        nonlocal with_fields
        watch, stopped = _PageWatch(), None
        try:
            found, total, sizes = _run_isolated("_raster_worker", pdf_path, pages_dir, low, high, page_range, pages,
                                                fields and with_fields, watch=watch, timeout=max(1.0, end - time.monotonic()))
        except (RuntimeError, _PageStopped) as e:
            if isinstance(e, RuntimeError):
                if not watch.form or time.monotonic() >= end:
                    raise
                logger.warning("the form fields of the document cannot be drawn%s: %s",
                               f" on page {watch.page}" if watch.page else "", str(e).splitlines()[0])
                if watch.page is None:
                    with_fields = False
                    return draw(low, high, pages)
                watch.crashed = True
            found, total, sizes, stopped = watch.images, watch.total, watch.dims, watch.page
            if stopped is None:                     # killed between two pages: go on after the last one
                following = max(watch.dims, default=pages[0] - 1) + 1
                stopped = following if following <= (pages[1] or total) else None
        images.update({n: (Path(d), Path(h)) for n, (d, h) in found.items()})
        dims.update(sizes)
        damaged.update(watch.damaged)
        return stopped, total, watch

    with RASTERIZE_LOCK:
        while True:
            stopped, total, watch = draw(low_dpi, high_dpi, (first, None))
            if stopped is None:
                break
            alone = stopped == first and not watch.killed or draw(low_dpi, high_dpi, (stopped, stopped))[0] is not None
            if alone:
                floor = min(_LOWEST_DPI, high_dpi)
                advised = None if watch.crashed else _advised_dpi(pdf_path, stopped, high_dpi, watch, end)
                tries = [] if watch.crashed else [(dpi, True) for dpi in dict.fromkeys((advised or floor, floor))]
                for dpi, fields in tries + [(high_dpi, False)] * watch.form:
                    if draw(min(low_dpi, dpi), dpi, (stopped, stopped), fields)[0] is None:
                        if not fields:
                            logger.warning("page %d is drawn without the values of its form fields", stopped)
                        elif stopped not in damaged:
                            notes.append(drawn_smaller(stopped, dpi, high_dpi))
                        break
                else:
                    images.pop(stopped, None)
                    dims[stopped] = _size_without_reading(pdf_path, stopped)
                    notes.append(_not_drawn(stopped, watch, floor))
            first = stopped + 1
            if first > total:
                break
    notes += [_damaged(page) for page in damaged - {note["page"] for note in notes}]
    named = {note["page"] for note in notes}
    for page in images:
        dpi = min(high_dpi, round(72 * RENDER_MAX_LONG_EDGE / max(*dims[page], 1)))
        if dpi < min(high_dpi, _READABLE_DPI) and page not in named:
            notes.append(drawn_smaller(page, dpi, high_dpi))
    return PageImages(sorted(images.items()), sorted(notes, key=lambda note: note["page"])), total, dict(sorted(dims.items()))


def _advised_dpi(pdf_path: str, page: int, dpi: int, watch: _PageWatch, end: float) -> int | None:
    """The largest dpi at which the page stays below the limits, or None when nobody can say it."""
    try:
        return _run_isolated("_cost_worker", pdf_path, page, dpi, watch.most_mb, watch.most_s,
                             timeout=min(15.0, max(1.0, end - time.monotonic())))
    except RuntimeError as e:
        logger.warning("page %d: no estimate of its cost: %s", page, str(e).splitlines()[0])
        return None


def _cost_worker(pdf_path: str, page: int, dpi: int, most_mb: float, most_s: float) -> int | None:
    """See page_cost.py. It never opens the page with PDFium, which would need the memory already."""
    import resource

    from . import page_cost
    resource.setrlimit(resource.RLIMIT_DATA, (_COST_MB * 2 ** 20,) * 2)
    try:
        facts = page_cost.look(pdf_path, page)
    except page_cost.Refused:
        return None
    if facts["unsure"]:
        return None

    def fits(at):
        at = min(at, 72 * RENDER_MAX_LONG_EDGE / max(facts["width"], facts["height"], 1))
        cost, pixels = page_cost.estimate(facts, at), facts["width"] * facts["height"] * (at / 72) ** 2
        mb = cost["mb"] + _PNG_BYTES_A_PIXEL * pixels / 2 ** 20
        return mb * page_cost.SAFETY_MB <= most_mb and cost["seconds"] * page_cost.SAFETY_SECONDS <= most_s
    return next((at for at in range(dpi - 1, _LOWEST_DPI - 1, -1) if fits(at)), None)


_COST_MB, _PNG_BYTES_A_PIXEL = 512, 9


_NO_SIZE = 612.0, 792.0


def _size_without_reading(pdf_path: str, page: int) -> tuple[float, float]:
    """The size of a page whose content is not read."""
    try:
        return _run_isolated("_size_worker", pdf_path, page, timeout=60.0)
    except RuntimeError:
        return _NO_SIZE


def _size_worker(pdf_path: str, page: int) -> tuple[float, float]:
    doc = pypdfium2.PdfDocument(pdf_path)
    try:
        return doc.get_page_size(page - 1)
    finally:
        doc.close()


def _open_pdf(path: str):
    """The document. The number of the error says for sure when the file is the cause."""
    try:
        return pypdfium2.PdfDocument(path)
    except pypdfium2.PdfiumError as e:
        if e.err_code == pypdfium2.raw.FPDF_ERR_PASSWORD:
            raise Refusal(PASSWORD, "password") from e
        if e.err_code == pypdfium2.raw.FPDF_ERR_FILE:       # the machine: the file is not there, or cannot be opened
            raise
        raise Refusal(NOT_READABLE, "not_readable") from e


NOT_READABLE = ("The file cannot be read, so it was not converted. It is damaged, or it is a file of another kind. "
                "Open it in its program, save it again, then send the new file.")


def _page_size(doc, index: int) -> tuple[float, float]:
    try:
        return doc.get_page_size(index)
    except pypdfium2.PdfiumError:       # a damaged page has no size
        return _NO_SIZE


def _raster_worker(
    pdf_path: str,
    pages_dir: str,
    low_dpi: int,
    high_dpi: int,
    page_range: tuple[int, int] | None,
    pages: tuple[int, int | None] = (1, None),
    fields: bool = True,
) -> tuple[dict[int, tuple[str, str]], int, dict[int, tuple[float, float]]]:
    """All PDFium work for one document: count, dims, and two-DPI renders.

    Runs inside the isolated worker (see _run_isolated). Native-object
    lifetime is strict here — every page and bitmap is closed before its
    parent, and nothing outlives doc.close(). The previous implementation
    left the final loop iteration's page/bitmap locals alive across
    doc.close(); their finalizers then touched a freed document — the
    production exit-139 segfault on large documents.

    ``pages``: the first and the last page of this process. It tells the
    server each page that it begins and ends (_PageWatch).

    Returns str paths (picklable across the process boundary).
    """
    if pages[0] == 1:
        check_file(pdf_path)
    doc = _open_pdf(pdf_path)
    kept = []
    try:
        form = _Form(doc, pdf_path, fields)
        total_pages = len(doc)
        _tell("pages", total_pages)
        logger.info(
            f"Rasterizing {total_pages} pages from {os.path.basename(pdf_path)}")
        start = (page_range[0] - 1) if page_range else 0
        end = min(page_range[1] if page_range else total_pages, total_pages)

        result: dict[int, tuple[str, str]] = {}
        dims: dict[int, tuple[float, float]] = {}
        for page_idx in range(pages[0] - 1, min(pages[1] or total_pages, total_pages)):
            page_no = page_idx + 1  # 1-indexed
            if not (start <= page_idx < end):
                dims[page_no] = _page_size(doc, page_idx)
                _tell("done", page_no, dims[page_no], None)
                continue
            _tell("drawing", page_no)
            _test_faults(page_no, kept)
            try:
                page = form.page(page_idx)
            except pypdfium2.PdfiumError as e:      # the entry of this page is damaged: the others must not be lost
                logger.warning("page %d: %s", page_no, e)
                dims[page_no] = _page_size(doc, page_idx)
                _tell("damaged", page_no)
                _tell("done", page_no, dims[page_no], None)
                continue
            try:
                w, h = page.get_size()
                dims[page_no] = (w, h)

                display_path = os.path.join(
                    pages_dir, f"page_{page_no:04d}_display.png")
                hires_path = os.path.join(
                    pages_dir, f"page_{page_no:04d}_hires.png")
                for out_path, dpi in ((display_path, low_dpi),
                                      (hires_path, high_dpi)):
                    _tell("drawing", page_no)
                    bitmap = page.render(scale=_clamped_scale(page, dpi))
                    try:
                        # to_pil() may return a VIEW over the PDFium-owned
                        # buffer (PIL.frombuffer doesn't copy RGB) — the PIL
                        # image must be fully consumed and closed before the
                        # bitmap it borrows from.
                        pil_img = bitmap.to_pil()
                        try:
                            pil_img.save(out_path)
                        finally:
                            pil_img.close()
                    finally:
                        bitmap.close()
                result[page_no] = (display_path, hires_path)

                if page_no % 10 == 0 or page_no == total_pages:
                    logger.info(f"  Rasterized page {page_no}/{total_pages}")
            finally:
                page.close()
            _tell("done", page_no, dims[page_no], result[page_no])
            _test_kill(f"{page_no}.5")
        return result, total_pages, dims
    finally:
        doc.close()


class _Form:
    """The form fields of a document. PDFium draws and reads their values only when the form is open, and only on pages
    that are opened after it. Make it directly after the document. ``doc``: the document of the last page()."""

    def __init__(self, doc, path: str, wanted: bool = True):
        self.doc, self.path, self.wanted = doc, path, wanted
        if wanted and doc.get_formtype() != pypdfium2.raw.FORMTYPE_NONE:
            self._open()

    def _open(self) -> None:
        self.wanted = False                 # one time
        _tell("form")
        _test_form_crash(0)
        try:
            self.doc.init_forms()
        except Exception as e:  # noqa: BLE001 - the pages are there without the values
            logger.warning("the form fields of the document cannot be opened: %s", type(e).__name__)

    def page(self, index: int):
        """A page. Its file can have lost the form, when a program took the page out of a longer file. pypdfium2 asks
        the file if there is a form; here the page has the answer. The document is opened again then: PDFium can draw
        a page in another way when the same document has opened it before."""
        page = self.doc[index]
        if self.wanted and _has_fields(page):
            page.close()
            self.doc = pypdfium2.PdfDocument(self.path)
            self.doc.get_formtype = lambda: pypdfium2.raw.FORMTYPE_ACRO_FORM
            self._open()
            page = self.doc[index]
        if self.doc.formenv:
            _test_form_crash(index + 1)
            _hide_passwords(self.doc, page)
        return page


def _hide_passwords(doc, page) -> None:
    """The drawing of a password field in the file can hold the password in plain letters. Only in memory."""
    raw = pypdfium2.raw
    for note in _notes(page):
        if raw.FPDFAnnot_GetSubtype(note) == raw.FPDF_ANNOT_WIDGET and _is_password(doc, note):
            raw.FPDFAnnot_SetFlags(note, raw.FPDFAnnot_GetFlags(note) | 2)


def _is_password(doc, note) -> bool:
    raw = pypdfium2.raw
    return (raw.FPDFAnnot_GetFormFieldType(doc.formenv, note) == raw.FPDF_FORMFIELD_TEXTFIELD
            and bool(raw.FPDFAnnot_GetFormFieldFlags(doc.formenv, note) & _PASSWORD))


def _notes(page):
    """The annotations of a page, one after the other."""
    raw = pypdfium2.raw
    for index in range(min(raw.FPDFPage_GetAnnotCount(page), _MOST_FIELDS)):
        note = raw.FPDFPage_GetAnnot(page, index)
        if note:
            try:
                yield note
            finally:
                raw.FPDFPage_CloseAnnot(note)


def _has_fields(page) -> bool:
    return any(pypdfium2.raw.FPDFAnnot_GetSubtype(note) == pypdfium2.raw.FPDF_ANNOT_WIDGET for note in _notes(page))


def _test_form_crash(page_no: int) -> None:
    """For tests only: the process breaks at the form fields of this page, or with 0 when the form is opened."""
    if os.environ.get("SHREW_RASTER_TEST_FORM_CRASH") == str(page_no):
        os.kill(os.getpid(), signal.SIGSEGV)


# Widget flags: hidden, not on the screen. Field flags: several lines, password.
_PASSWORD, _MOST_FIELDS = 1 << 13, 5000
def _test_faults(page_no: int, kept: list) -> None:
    """For tests only, like SHREW_RASTER_TEST_CRASH: memory that stays, a process that the system kills, a list of drawings."""
    if os.environ.get("SHREW_RASTER_TEST_LOG"):
        with open(os.environ["SHREW_RASTER_TEST_LOG"], "a") as f:
            f.write(f"{page_no}\n")
    kept.append(b"x" * (int(os.environ.get("SHREW_RASTER_TEST_KEEP_MB", 0)) * 2 ** 20))
    _test_kill(str(page_no))


def _test_kill(place: str) -> None:
    """For tests only. "2": while page 2 is drawn. "2.5": between the pages 2 and 3."""
    page, _, once = os.environ.get("SHREW_RASTER_TEST_KILL", "").partition(" ")
    if page == place and not os.path.exists(once):
        open(once, "w").close()
        time.sleep(0.2)                 # what was told is read
        os.kill(os.getpid(), signal.SIGKILL)


def _dims_worker(pdf_path: str) -> tuple[int, dict[int, tuple[float, float]]]:
    """Count + dims only (no rendering). Same lifetime rules as _raster_worker."""
    doc = pypdfium2.PdfDocument(pdf_path)
    try:
        dims = {}
        for i in range(len(doc)):
            page = doc[i]
            try:
                w, h = page.get_size()
            finally:
                page.close()
            dims[i + 1] = (w, h)
        return len(doc), dims
    finally:
        doc.close()


def rasterize_pages(
    pdf_path: str,
    output_dir: str,
    low_dpi: int = 100,
    high_dpi: int = 200,
    page_range: tuple[int, int] | None = None,
) -> dict[int, tuple[Path, Path]]:
    """Rasterize PDF pages at two resolutions (crash-isolated).

    Args:
        pdf_path: Path to the PDF file.
        output_dir: Directory to save page images.
        low_dpi: DPI for overview images.
        high_dpi: DPI for element crop source images.
        page_range: Optional (start, end) 1-indexed inclusive. None = all pages.

    Returns:
        Dict mapping page_no (1-indexed) to (display_image_path, hires_image_path).
    """
    pages_dir = os.path.join(output_dir, "pages")
    os.makedirs(pages_dir, exist_ok=True)
    page_images, _total, _dims = _draw_pages(pdf_path, pages_dir, low_dpi, high_dpi, page_range)
    logger.info(f"Rasterized {len(page_images)} pages to {pages_dir}")
    return page_images


def get_page_count_and_dims(pdf_path: str) -> tuple[int, dict[int, tuple[float, float]]]:
    """Get page count and dimensions from a PDF without rasterizing
    (crash-isolated).

    Returns:
        (total_pages, {page_no: (width_pts, height_pts)}) where page_no is 1-indexed
        and dimensions are in PDF points (1/72 inch).
    """
    return _run_isolated("_dims_worker", pdf_path)
