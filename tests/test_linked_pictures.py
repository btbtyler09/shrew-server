"""The linked pictures of a document are not loaded. With the real LibreOffice, and a listener in the test."""
import io
import shutil
import subprocess
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from app import rasterizer

NAMES = " ".join(f'xmlns:{name}="urn:oasis:names:tc:opendocument:xmlns:{kind}:1.0"' for name, kind in {
    "office": "office", "draw": "drawing", "text": "text", "svg": "svg-compatible"}.items()) + ' xmlns:xlink="http://www.w3.org/1999/xlink"'
PICTURE = ('<draw:frame {} svg:width="5cm" svg:height="5cm" svg:x="2cm" svg:y="2cm"><draw:image xlink:href="{}" xlink:type="simple" '
           'xlink:show="embed" xlink:actuate="onLoad"/></draw:frame>')
BODIES = {"text": ("text", '<text:p text:style-name="Standard">Pump P-101. {}</text:p>', 'text:anchor-type="as-char"'),
          "presentation": ("presentation", '<draw:page draw:name="a">{}</draw:page>', "")}


def _file(path, kind, address):
    name, body, place = BODIES[kind]
    content = f'<office:body><office:{name}>{body.format(PICTURE.format(place, address))}</office:{name}></office:body>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", f"application/vnd.oasis.opendocument.{kind}")
        z.writestr("META-INF/manifest.xml", '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
                   f'<manifest:file-entry manifest:full-path="/" manifest:media-type="application/vnd.oasis.opendocument.{kind}"/>'
                   '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/></manifest:manifest>')
        z.writestr("content.xml", f'<?xml version="1.0"?><office:document-content {NAMES} office:version="1.2">{content}</office:document-content>')


@pytest.mark.skipif(shutil.which("libreoffice") is None, reason="needs LibreOffice")
def test_no_request_goes_out(tmp_path):
    asked, red = [], io.BytesIO()
    Image.new("RGB", (50, 50), "red").save(red, format="PNG")

    class Listener(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(red.getvalue())
        do_HEAD = do_OPTIONS = do_PROPFIND = do_GET
    listener = HTTPServer(("127.0.0.1", 0), Listener)
    threading.Thread(target=listener.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{listener.server_port}/a.png"
    _file(tmp_path / "a.odt", "text", address)
    _file(tmp_path / "b.odp", "presentation", address)

    def without_the_settings(kind, name):
        subprocess.run(["libreoffice", "--headless", f"-env:UserInstallation=file://{tmp_path}/profile", "--convert-to", kind,
                        "--outdir", str(tmp_path), str(tmp_path / name)], check=True, capture_output=True, timeout=120)
    without_the_settings("doc", "a.odt")
    assert address.encode() in (tmp_path / "a.doc").read_bytes().replace(b"\0", b"")
    asked.clear()
    without_the_settings("pdf", "a.doc")
    assert asked                    # the listener hears a request
    asked.clear()
    for name in ("a.doc", "b.odp"):
        rasterizer.run_libreoffice("pdf", str(tmp_path / name), str(tmp_path), timeout=120, binary="libreoffice")
        asked.append(name)
    listener.shutdown()
    assert asked == ["a.doc", "b.odp"]
