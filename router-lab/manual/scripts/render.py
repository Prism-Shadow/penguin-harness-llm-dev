#!/usr/bin/env python3
"""Compile the bilingual Router Lab lab manual into an editable PowerPoint and a PDF per language."""

import argparse
from copy import deepcopy
from io import BytesIO
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from lxml import etree as ET

from localization import apply_translation, localize

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LANGUAGES = {"en": "EN", "zh-CN": "ZH-CN"}
STEM = "Router-Lab-Manual"
NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
    "src": "urn:prismshadow:pitch-source",
}
# The typeface tokens the text styles use, and the fonts.json key each one reads.
FONT_TOKENS = {
    "+sans": "sans",
    "+sans-bold": "sans_bold",
    "+cjk": "cjk",
    "+cjk-bold": "cjk_bold",
    "+mono": "mono",
}


def tag(q):
    prefix, name = q.split(":")
    return f"{{{NS[prefix]}}}{name}"


def read_xml(path):
    return ET.parse(str(path), ET.XMLParser(remove_blank_text=True)).getroot()


def xml(el):
    return ET.tostring(el, encoding="UTF-8", xml_declaration=True, standalone=True)


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive(parts):
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in sorted(parts.items()):
            info = ZipInfo(name, (2000, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data)
    return buf.getvalue()


def relationship(root, key, kind, target):
    ET.SubElement(
        root, tag("pr:Relationship"), Id=key, Type=NS["r"] + "/" + kind, Target=target
    )


def rels():
    return ET.Element(tag("pr:Relationships"), nsmap={None: NS["pr"]})


def package_parts(folder):
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    }


def path_id(value):
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value):
        raise ValueError(f"Invalid source ID: {value}")
    return value


def read_fonts(src=None):
    fonts = get_json((src or SRC) / "theme/fonts.json")
    missing = set(FONT_TOKENS.values()) - fonts.keys()
    if missing:
        raise ValueError(f"fonts.json lacks {sorted(missing)}")
    return fonts


def apply_fonts(tree, fonts):
    """Resolve every typeface token (+sans, +cjk, …) to the family fonts.json names."""
    for el in tree.xpath("//*[@typeface]"):
        face = el.get("typeface")
        if face in FONT_TOKENS:
            el.set("typeface", fonts[FONT_TOKENS[face]])


def png_size(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError("Pictures must be PNG files")
    return struct.unpack(">II", data[16:24])


def fit_picture(blip, data, mode):
    """Shrink the picture's frame to the image's aspect ratio inside the box the layout drew."""
    pic = blip.getparent().getparent()
    off = pic.find("p:spPr/a:xfrm/a:off", NS)
    ext = pic.find("p:spPr/a:xfrm/a:ext", NS)
    x, y, cx, cy = (int(v) for v in (off.get("x"), off.get("y"), ext.get("cx"), ext.get("cy")))
    width, height = png_size(data)
    scale = min(cx / width, cy / height)
    w, h = round(width * scale), round(height * scale)
    left = x if mode == "contain-left" else x + (cx - w) // 2
    off.set("x", str(left))
    off.set("y", str(y + (cy - h) // 2))
    ext.set("cx", str(w))
    ext.set("cy", str(h))


def set_paragraphs(body, value):
    """One paragraph per line, styled after the layout's paragraphs.

    A template paragraph with src:match styles the lines its pattern matches (a terminal's
    commands, say) and the lines that continue them: after a trailing backslash, or indented
    under them. The others style the remaining lines by position, and lines past the last
    one inherit its style.
    """
    source = body.findall("a:p", NS)
    if not source:
        raise ValueError("Text frame has no paragraph style")
    for p in source:
        body.remove(p)
    match_key = tag("src:match")
    matchers = [(re.compile(p.get(match_key)), p) for p in source if p.get(match_key)]
    plain = [p for p in source if not p.get(match_key)] or source
    carried, previous = None, ""
    for index, line in enumerate(value.split("\n")):
        chosen = next((p for pattern, p in matchers if pattern.search(line)), None)
        if chosen is None and carried is not None:
            if previous.endswith("\\") or line[:1].isspace():
                chosen = carried
        carried, previous = chosen, line
        p = deepcopy(chosen if chosen is not None else plain[min(index, len(plain) - 1)])
        p.attrib.pop(match_key, None)
        runs = p.findall("a:r/a:t", NS)
        if len(runs) == 1:
            runs[0].text = line
        elif not runs:
            r = ET.SubElement(p, tag("a:r"))
            ET.SubElement(r, tag("a:t")).text = line
        else:
            raise ValueError("Use a separate slot for mixed-style runs")
        body.append(p)


def slide_order(manifest):
    order = [slug for chapter in manifest["chapters"] for slug in chapter["slides"]]
    if len(set(order)) != len(order) or not order:
        raise ValueError("Every slide ID must appear exactly once")
    return order


def headers(manifest, language):
    """Each slide's chapter title, the start of its breadcrumb."""
    result = {}
    for chapter in manifest["chapters"]:
        for slug in chapter["slides"]:
            result[slug] = chapter["title"][language]
    return result


def load_slide(slug, language, src=None):
    src = src or SRC
    slide = get_json(src / "slides/en" / (slug + ".json"))
    if language == "zh-CN":
        apply_translation(slide, get_json(src / "slides" / language / (slug + ".json")))
    return slide


def compile_deck(language="en"):
    manifest = get_json(SRC / "deck.json")
    order = slide_order(manifest)
    crumbs = headers(manifest, language)
    numbers = {slug: i for i, slug in enumerate(order, 1)}
    fonts = read_fonts()
    styles = {e.get("id"): e[0] for e in read_xml(SRC / "theme/text-styles.xml")}
    parts = package_parts(SRC / "theme/package")
    presentation = ET.fromstring(parts["ppt/presentation.xml"])
    ids = presentation.find("p:sldIdLst", NS)
    links = ET.fromstring(parts["ppt/_rels/presentation.xml.rels"])
    types = ET.fromstring(parts["[Content_Types].xml"])
    type_names = get_json(SRC / "theme/content-types.json")

    def overr(name, kind):
        ET.SubElement(
            types, tag("ct:Override"), PartName="/" + name, ContentType=type_names[kind]
        )

    def resolve(text):
        return re.sub(
            r"\{\{page:([a-z0-9-]+)\}\}", lambda m: str(numbers[m.group(1)]), text
        )

    for i, slug in enumerate(order, 1):
        path_id(slug)
        slide = load_slide(slug, language)
        crumb = crumbs[slug] + (f"  /  {slide['crumb']}" if slide.get("crumb") else "")
        slide["copy"]["section"] = crumb.upper() if language == "en" else crumb
        lay = read_xml(SRC / "layouts" / (path_id(slide["layout"]) + ".xml"))
        linkset = rels()
        relationship(
            linkset,
            "layout",
            "slideLayout",
            "/ppt/slideLayouts/" + lay.attrib.pop(tag("src:master")),
        )
        relationship(
            linkset, "notes", "notesSlide", f"/ppt/notesSlides/notesSlide{i}.xml"
        )
        for ref in lay.xpath("//src:style", namespaces=NS):
            ref.getparent().replace(ref, deepcopy(styles[ref.get("ref")]))
        used = set()
        for body in lay.xpath("//*[@src:copy]", namespaces=NS):
            key = body.attrib.pop(tag("src:copy"))
            if key == "@page":
                value = f"{i:02}"
            else:
                if key not in slide["copy"]:
                    raise ValueError(f"{slug}: the layout's slot {key!r} has no copy")
                used.add(key)
                value = resolve(slide["copy"][key])
            set_paragraphs(body, value)
            if key in slide.get("font_points", {}):
                for style in body.xpath(".//a:rPr | .//a:defRPr", namespaces=NS):
                    style.set("sz", str(round(slide["font_points"][key] * 100)))
        if used != set(slide["copy"]):
            raise ValueError(f"{slug}: unused copy slots {set(slide['copy']) - used}")
        for tbl in lay.xpath("//*[@src:table]", namespaces=NS):
            key = tbl.attrib.pop(tag("src:table"))
            table = slide["tables"][key]
            rows = tbl.findall("a:tr", NS)
            if len(rows) != len(table):
                raise ValueError(
                    f"{slug}/{key}: configure a layout row for every table row"
                )
            for row, data in zip(rows, table):
                cells = row.findall("a:tc/a:txBody", NS)
                if len(cells) != len(data):
                    raise ValueError(f"{slug}/{key}: mismatched table columns")
                for cell, val in zip(cells, data):
                    set_paragraphs(cell, resolve(val))
        pictures = set()
        for img in lay.xpath("//*[@src:asset]", namespaces=NS):
            key = img.attrib.pop(tag("src:asset"))
            if key not in slide.get("images", {}):
                raise ValueError(f"{slug}: the layout's picture {key!r} has no image")
            pictures.add(key)
            asset = slide["images"][key]
            if Path(asset).name != asset:
                raise ValueError(f"Invalid asset name: {asset}")
            data = (ROOT / "assets" / asset).read_bytes()
            fit = img.attrib.pop(tag("src:fit"), None)
            if fit:
                fit_picture(img, data, fit)
            rid = "img-" + key
            img.set(tag("r:embed"), rid)
            if not any(x.get("Id") == rid for x in linkset):
                relationship(linkset, rid, "image", "/ppt/media/" + asset)
            parts["ppt/media/" + asset] = data
        if pictures != set(slide.get("images", {})):
            raise ValueError(f"{slug}: unused images {set(slide['images']) - pictures}")
        apply_fonts(lay, fonts)
        if language == "zh-CN":
            localize(lay, NS)
        ET.cleanup_namespaces(lay)
        parts[f"ppt/slides/slide{i}.xml"] = xml(lay)
        parts[f"ppt/slides/_rels/slide{i}.xml.rels"] = xml(linkset)
        notes = read_xml(SRC / "theme/notes.xml")
        nb = notes.xpath(
            '//p:sp[p:nvSpPr/p:nvPr/p:ph[@type="body"]]/p:txBody', namespaces=NS
        )[0]
        set_paragraphs(nb, resolve(slide["speaker_notes"]))
        if language == "zh-CN":
            localize(notes, NS)
        parts[f"ppt/notesSlides/notesSlide{i}.xml"] = xml(notes)
        nl = rels()
        relationship(nl, "master", "notesMaster", "/ppt/notesMasters/notesMaster1.xml")
        relationship(nl, "slide", "slide", f"/ppt/slides/slide{i}.xml")
        parts[f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels"] = xml(nl)
        rid = f"slide-{slug}"
        ET.SubElement(ids, tag("p:sldId"), {"id": str(255 + i), tag("r:id"): rid})
        relationship(links, rid, "slide", f"/ppt/slides/slide{i}.xml")
        overr(f"ppt/slides/slide{i}.xml", "slide")
        overr(f"ppt/notesSlides/notesSlide{i}.xml", "notes")
    parts["ppt/presentation.xml"] = xml(presentation)
    parts["ppt/_rels/presentation.xml.rels"] = xml(links)
    parts["[Content_Types].xml"] = xml(types)
    for name in ("ppt/theme/theme1.xml", "ppt/slideMasters/theme/theme2.xml"):
        theme = ET.fromstring(parts[name])
        for scheme in theme.xpath("//a:majorFont | //a:minorFont", namespaces=NS):
            scheme.find("a:latin", NS).set("typeface", fonts["sans"])
            scheme.find("a:ea", NS).set("typeface", fonts["cjk"])
        parts[name] = xml(theme)
    app = ET.fromstring(parts["docProps/app.xml"])
    for k in ["Slides", "Notes"]:
        app.xpath(f'//*[local-name()="{k}"]')[0].text = str(len(order))
    parts["docProps/app.xml"] = xml(app)
    core = ET.fromstring(parts["docProps/core.xml"])
    for title in core.xpath('//*[local-name()="title"]'):
        title.text = manifest["title"][language]
    parts["docProps/core.xml"] = xml(core)
    return archive(parts), len(order)


def office_environment(tmp):
    env = os.environ.copy()
    if sys.platform == "darwin" and not env.get("FONTCONFIG_FILE"):
        # Headless LibreOffice distributions may omit the macOS system font paths.
        config = ET.Element("fontconfig")
        for directory in (
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path.home() / "Library/Fonts",
        ):
            ET.SubElement(config, "dir").text = str(directory)
        ET.SubElement(config, "cachedir").text = str(tmp / "font-cache")
        config_path = tmp / "fonts.conf"
        config_path.write_bytes(xml(config))
        env["FONTCONFIG_FILE"] = str(config_path)
    return env


def render(out_dir, pptx_only, office, language="en"):
    stem = f"{STEM}-{LANGUAGES[language]}"
    manifest = get_json(SRC / "deck.json")
    data, total = compile_deck(language)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as temp:
        tmp = Path(temp)
        ppt = tmp / (stem + ".pptx")
        ppt.write_bytes(data)
        products = [ppt]
        if not pptx_only:
            from pypdf import PdfReader, PdfWriter

            binary = office or shutil.which("soffice") or shutil.which("libreoffice")
            if not binary:
                raise SystemExit(
                    "Install LibreOffice or pass --office /path/to/soffice."
                )
            subprocess.run(
                [
                    binary,
                    "-env:UserInstallation=" + (tmp / "profile").resolve().as_uri(),
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(tmp / "pdf"),
                    str(ppt),
                ],
                check=True,
                env=office_environment(tmp),
            )
            reader = PdfReader(BytesIO((tmp / "pdf" / (stem + ".pdf")).read_bytes()))
            if len(reader.pages) != total:
                raise RuntimeError(
                    f"PDF contains {len(reader.pages)} pages; expected {total}"
                )
            pdf = tmp / (stem + ".pdf")
            w = PdfWriter()
            w.append(reader, import_outline=False)
            w.add_metadata(
                {"/Title": manifest["title"][language], "/Author": manifest["author"]}
            )
            with pdf.open("wb") as out:
                w.write(out)
            products.append(pdf)
        for f in products:
            f.replace(out_dir / f.name)
    print(f"{language}: {total} slides. Output: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["all", *LANGUAGES], default="all")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pptx-only", action="store_true")
    parser.add_argument("--office", help="LibreOffice executable")
    args = parser.parse_args()
    output = (args.out or ROOT / "dist").resolve()
    for language in LANGUAGES if args.lang == "all" else [args.lang]:
        render(output, args.pptx_only, args.office, language)
