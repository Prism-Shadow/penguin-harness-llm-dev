#!/usr/bin/env python3
"""Turn a compiled deck into a PDF with LibreOffice, without its Asian/Latin auto-spacing.

LibreOffice adds a gap wherever Latin text meets CJK text, full-width punctuation included, so
"交给 hy4。" prints as "交给 hy4 。". The Chinese text already carries its own spaces between
CJK and Latin words, and never one before or after full-width punctuation, so the auto-spacing
is switched off on every paragraph before export. PPTX has no setting for it, so this goes
through LibreOffice's Python (UNO). Without one, the plain converter is used and a warning says
the Chinese PDF will show those gaps.

render.py imports export_pdf(); LibreOffice's Python runs this file as a script.
"""

from pathlib import Path
import subprocess
import sys
import time

UNO_CHECK = "import uno"


def uno_python(office):
    """The first interpreter that can import uno: LibreOffice's own, then python3 on PATH."""
    program = Path(office).resolve().parent
    candidates = [
        program / "python",
        program / "python.exe",
        program.parent / "Resources" / "python",  # macOS app bundle
        Path(sys.executable),
        Path("/usr/bin/python3"),
    ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        check = subprocess.run(
            [str(candidate), "-I", "-c", UNO_CHECK], capture_output=True
        )
        if check.returncode == 0:
            return candidate
    return None


def export_pdf(office, pptx, pdf, profile, env):
    """Write pdf from pptx; profile is a fresh LibreOffice user directory."""
    python = uno_python(office)
    if python:
        subprocess.run(
            [str(python), "-I", __file__, office, str(pptx), str(pdf), str(profile)],
            check=True,
            env=env,
        )
        return
    print(
        "warning: no Python with LibreOffice's uno module (python3-uno); the Chinese PDF "
        "will show LibreOffice's gaps between Latin text and full-width punctuation",
        file=sys.stderr,
    )
    subprocess.run(
        [
            office,
            "-env:UserInstallation=" + profile.resolve().as_uri(),
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(pdf.parent),
            str(pptx),
        ],
        check=True,
        env=env,
    )
    produced = pdf.parent / (pptx.stem + ".pdf")
    if produced != pdf:
        produced.replace(pdf)


def _no_autospace(text):
    paragraphs = text.createEnumeration()
    while paragraphs.hasMoreElements():
        paragraph = paragraphs.nextElement()
        if paragraph.getPropertySetInfo().hasPropertyByName("ParaIsCharacterDistance"):
            paragraph.ParaIsCharacterDistance = False


def _fix_shape(shape):
    if shape.ShapeType == "com.sun.star.drawing.GroupShape":
        for index in range(shape.getCount()):
            _fix_shape(shape.getByIndex(index))
    elif shape.ShapeType == "com.sun.star.drawing.TableShape":
        model = shape.Model
        for row in range(model.Rows.Count):
            for column in range(model.Columns.Count):
                _no_autospace(model.getCellByPosition(column, row).getText())
    else:
        try:
            text = shape.getText()
        except AttributeError:  # pictures and lines carry no text
            return
        if text is not None:
            _no_autospace(text)


def _convert(office, pptx, pdf, profile):
    import uno
    from com.sun.star.beans import PropertyValue

    def prop(name, value):
        item = PropertyValue()
        item.Name, item.Value = name, value
        return item

    pipe = f"routerlab{time.time_ns()}"
    process = subprocess.Popen(
        [
            office,
            "-env:UserInstallation=" + Path(profile).resolve().as_uri(),
            "--headless",
            "--invisible",
            "--norestore",
            f"--accept=pipe,name={pipe};urp;",
        ]
    )
    desktop = None
    try:
        local = uno.getComponentContext()
        resolver = local.ServiceManager.createInstanceWithContext(
            "com.sun.star.bridge.UnoUrlResolver", local
        )
        for _ in range(240):
            try:
                context = resolver.resolve(
                    f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext"
                )
                break
            except Exception:
                if process.poll() is not None:
                    raise SystemExit("LibreOffice exited before accepting a connection")
                time.sleep(0.5)
        else:
            raise SystemExit("LibreOffice did not accept a connection within 2 minutes")
        desktop = context.ServiceManager.createInstanceWithContext(
            "com.sun.star.frame.Desktop", context
        )
        document = desktop.loadComponentFromURL(
            Path(pptx).resolve().as_uri(), "_blank", 0, (prop("Hidden", True),)
        )
        for pages in (document.DrawPages, document.MasterPages):
            for index in range(pages.Count):
                page = pages.getByIndex(index)
                for shape_index in range(page.Count):
                    _fix_shape(page.getByIndex(shape_index))
        document.storeToURL(
            Path(pdf).resolve().as_uri(), (prop("FilterName", "impress_pdf_Export"),)
        )
        document.close(True)
    finally:
        if desktop is not None:
            try:
                desktop.terminate()
            except Exception:
                pass  # the bridge drops as LibreOffice quits
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    _convert(*sys.argv[1:5])
