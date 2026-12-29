"""Made-up PDF forms. A field is a tuple (kind, name, value, rectangle, more entries of its dictionary)."""

FONT = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"


def _pdf(objects: list[str | tuple[str, bytes]], root: int = 1) -> bytes:
    out, places = bytearray(b"%PDF-1.7\n"), []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        if isinstance(body, tuple):
            head, data = body
            out += f"{number} 0 obj\n<< {head} /Length {len(data)} >>\nstream\n".encode("latin-1") + data + b"\nendstream\nendobj\n"
        else:
            out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode() + b"".join(b"%010d 00000 n \n" % p for p in places)
    return bytes(out + f"trailer\n<< /Size {len(objects) + 1} /Root {root} 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())


def text_field(name, value, rect, flags=0, drawn=True, extra=""):
    x0, y0, x1, y1 = rect
    lines = value.split("\n")
    look = ("/Tx BMC q BT /F1 12 Tf 0 g 14 TL " + f"2 {y1 - y0 - 14} Td " + " T* ".join(f"({line}) Tj" for line in lines) + " ET Q EMC").encode("latin-1")
    shown = value.replace("\n", "\\n")
    return {"dict": f"/FT /Tx /T ({name}) /V ({shown}) /Ff {flags} /DA (/F1 12 Tf 0 g) {extra}", "rect": rect, "look": look if drawn else None}


def box(name, on, rect, flags=0, extra=""):
    """A check box, or with flags=32768 a radio button: the cross is there only when it is on."""
    x0, y0, x1, y1 = rect
    state = "Yes" if on else "Off"
    return {"dict": f"/FT /Btn /T ({name}) /V /{state} /AS /{state} /Ff {flags} {extra}", "rect": rect,
            "states": {"Yes": f"q 3 w 0 0 m {x1 - x0} {y1 - y0} l S 0 {y1 - y0} m {x1 - x0} 0 l S Q".encode(), "Off": b"q Q"}}


def choice(name, value, options, rect, flags=0, drawn=True, extra=""):
    field = text_field(name, value, rect, flags, drawn, extra + " /Opt [" + " ".join(f"({o})" for o in options) + "]")
    field["dict"] = field["dict"].replace("/FT /Tx", "/FT /Ch")
    return field


def form(*pages, need=False, page_extra="", acroform=None, extra_objects=()):
    """``pages``: (lines of the page, fields). ``acroform``: another value for the entry in the catalog."""
    objects: list = ["", "", FONT]
    kids, fields = [], []

    def add(body):
        objects.append(body)
        return len(objects)
    for lines, page_fields in pages:
        text = "BT /F1 12 Tf 72 740 Td 16 TL " + " ".join(f"({line}) Tj T*" for line in lines) + " ET"
        for f in page_fields:
            x0, y0, x1, y1 = f["rect"]
            text += f" {x0} {y0} {x1 - x0} {y1 - y0} re S"
        content = add(("", text.encode("latin-1")))
        page = add("")
        kids.append(page)
        notes = []
        for f in page_fields:
            x0, y0, x1, y1 = f["rect"]
            head = f"/Type /XObject /Subtype /Form /BBox [0 0 {x1 - x0} {y1 - y0}] /Resources << /Font << /F1 3 0 R >> >>"
            look = ""
            if f.get("states"):
                look = "/AP << /N << " + " ".join(f"/{s} {add((head, d))} 0 R" for s, d in f["states"].items()) + " >> >>"
            elif f.get("look"):
                look = f"/AP << /N {add((head, f['look']))} 0 R >>"
            hidden = f.get("f", 4)
            notes.append(add(f"<< /Type /Annot /Subtype /Widget /F {hidden} /Rect [{x0} {y0} {x1} {y1}] /P {page} 0 R {f['dict']} {look} >>"))
        fields += notes
        objects[page - 1] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
                             f"/Contents {content} 0 R /Annots [{' '.join(f'{n} 0 R' for n in notes)}] {page_extra} >>")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    good = (f"<< /Fields [{' '.join(f'{n} 0 R' for n in fields)}] /DA (/F1 12 Tf 0 g) /DR << /Font << /F1 3 0 R >> >> "
            f"/NeedAppearances {'true' if need else 'false'} >>")
    objects[0] = f"<< /Type /Catalog /Pages 2 0 R /AcroForm {good if acroform is None else acroform} >>"
    objects.extend(extra_objects)
    return _pdf(objects)
