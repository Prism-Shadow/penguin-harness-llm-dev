"""What the build promises: both languages, editable text, notes on every slide, fitted pictures, one font setting."""

from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from lxml import etree as ET

import render

EMU = 9525
CJK = "㐀-䶿一-鿿"
FULL_WIDTH_PUNCTUATION = "，。、；：！？）」』》】（「『《【"


def compiled(language):
    content, total = render.compile_deck(language)
    return ZipFile(BytesIO(content)), total


def texts(tree):
    return tree.xpath("//a:t/text()", namespaces=render.NS)


def shape_texts(slide, name):
    return slide.xpath(
        f'//p:sp[p:nvSpPr/p:cNvPr[@name="{name}"]]/p:txBody//a:t/text()',
        namespaces=render.NS,
    )


def all_strings(slide):
    """Every string a reader sees in a slide's source: copy, notes, table cells, crumb."""
    yield from slide["copy"].values()
    yield slide["speaker_notes"]
    for table in slide.get("tables", {}).values():
        for row in table:
            yield from row
    if slide.get("crumb"):
        yield slide["crumb"]


class ManualBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = render.get_json(render.SRC / "deck.json")
        cls.order = render.slide_order(cls.manifest)

    def test_bilingual_builds_share_one_output_directory(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for language in ("en", "zh-CN"):
                render.render(out, pptx_only=True, office=None, language=language)
            self.assertEqual(
                {p.name for p in out.iterdir()},
                {"Router-Lab-Manual-EN.pptx", "Router-Lab-Manual-ZH-CN.pptx"},
            )

    def test_breadcrumbs_name_the_chapter_in_the_template_header_style(self):
        for language in ("en", "zh-CN"):
            with self.subTest(language=language):
                deck, total = compiled(language)
                self.assertEqual(total, len(self.order))
                for i, slug in enumerate(self.order, 1):
                    chapter = next(
                        c for c in self.manifest["chapters"] if slug in c["slides"]
                    )
                    title = chapter["title"][language]
                    slide = ET.fromstring(deck.read(f"ppt/slides/slide{i}.xml"))
                    [crumb] = shape_texts(slide, "section")
                    expected = title.upper() if language == "en" else title
                    self.assertTrue(crumb.startswith(expected), (slug, crumb))
                    header = slide.xpath(
                        '//p:sp[p:nvSpPr/p:cNvPr[@name="section"]]//a:rPr',
                        namespaces=render.NS,
                    )[0]
                    self.assertEqual(header.get("sz"), "1125")
                    if i > 1:
                        self.assertEqual(shape_texts(slide, "@page"), [f"{i:02}"])

    def test_every_slide_carries_its_speaker_notes_in_both_languages(self):
        for language in ("en", "zh-CN"):
            with self.subTest(language=language):
                deck, _ = compiled(language)
                for i, slug in enumerate(self.order, 1):
                    source = render.load_slide(slug, language)
                    self.assertGreater(len(source["speaker_notes"]), 40, slug)
                    notes = ET.fromstring(deck.read(f"ppt/notesSlides/notesSlide{i}.xml"))
                    self.assertEqual(
                        "\n".join(texts(notes)),
                        re.sub(
                            r"\{\{page:([a-z0-9-]+)\}\}",
                            lambda m: str(self.order.index(m.group(1)) + 1),
                            source["speaker_notes"],
                        ),
                    )

    def test_every_english_slide_has_a_chinese_translation_of_the_same_shape(self):
        for slug in self.order:
            with self.subTest(slug=slug):
                english = render.get_json(render.SRC / "slides/en" / f"{slug}.json")
                chinese = render.get_json(render.SRC / "slides/zh-CN" / f"{slug}.json")
                self.assertEqual(english["copy"].keys(), chinese["copy"].keys())
                self.assertEqual(
                    english.get("tables", {}).keys(), chinese.get("tables", {}).keys()
                )
                self.assertNotEqual(english["speaker_notes"], chinese["speaker_notes"])

    def test_chinese_text_spaces_latin_words_and_uses_full_width_punctuation(self):
        between = re.compile(f"[{CJK}][A-Za-z0-9]|[A-Za-z0-9][{CJK}]")
        half_width = re.compile(f"[{CJK}][,;:?!]|[{CJK}]\\(|\\)[{CJK}]")
        for slug in self.order:
            slide = render.load_slide(slug, "zh-CN")
            for text in all_strings(slide):
                with self.subTest(slug=slug, text=text[:40]):
                    self.assertIsNone(between.search(text))
                    self.assertIsNone(half_width.search(text))

    def test_chinese_text_never_spaces_latin_away_from_full_width_punctuation(self):
        gap = re.compile(
            f"[A-Za-z0-9%] +[{FULL_WIDTH_PUNCTUATION}]|[{FULL_WIDTH_PUNCTUATION}] +[A-Za-z0-9]"
        )
        for slug in self.order:
            for text in all_strings(render.load_slide(slug, "zh-CN")):
                with self.subTest(slug=slug, text=text[:40]):
                    self.assertIsNone(gap.search(text))
        deck, total = compiled("zh-CN")
        for i in range(1, total + 1):
            for part in (f"ppt/slides/slide{i}.xml", f"ppt/notesSlides/notesSlide{i}.xml"):
                tree = ET.fromstring(deck.read(part))
                for paragraph in tree.xpath("//a:p", namespaces=render.NS):
                    text = "".join(paragraph.xpath(".//a:t/text()", namespaces=render.NS))
                    with self.subTest(part=part, text=text[:40]):
                        self.assertIsNone(gap.search(text))

    def test_the_chinese_build_marks_its_text_as_chinese(self):
        deck, _ = compiled("zh-CN")
        slide = ET.fromstring(deck.read("ppt/slides/slide2.xml"))
        langs = set(slide.xpath("//a:rPr/@lang", namespaces=render.NS))
        self.assertEqual(langs, {"zh-CN"})

    def test_typefaces_come_from_the_one_font_setting(self):
        fonts = render.read_fonts()
        deck, _ = compiled("zh-CN")
        faces = set()
        for i in range(1, len(self.order) + 1):
            slide = ET.fromstring(deck.read(f"ppt/slides/slide{i}.xml"))
            faces |= set(slide.xpath("//@typeface"))
        self.assertFalse({f for f in faces if f.startswith("+")})
        self.assertTrue(faces <= set(fonts.values()), faces - set(fonts.values()))
        theme = ET.fromstring(deck.read("ppt/theme/theme1.xml"))
        self.assertEqual(
            theme.find(".//a:minorFont/a:latin", render.NS).get("typeface"), fonts["sans"]
        )

    def test_pictures_keep_their_aspect_ratio_inside_the_layout_box(self):
        deck, _ = compiled("en")
        for i, slug in enumerate(self.order, 1):
            slide = render.load_slide(slug, "en")
            layout = render.read_xml(render.SRC / "layouts" / f"{slide['layout']}.xml")
            boxes = {}
            for blip in layout.xpath("//*[@src:asset]", namespaces=render.NS):
                if blip.get(render.tag("src:fit")):
                    pic = blip.getparent().getparent()
                    off = pic.find("p:spPr/a:xfrm/a:off", render.NS)
                    ext = pic.find("p:spPr/a:xfrm/a:ext", render.NS)
                    boxes[blip.get(render.tag("src:asset"))] = [
                        int(v) for v in (off.get("x"), off.get("y"), ext.get("cx"), ext.get("cy"))
                    ]
            built = ET.fromstring(deck.read(f"ppt/slides/slide{i}.xml"))
            for key, (x, y, cx, cy) in boxes.items():
                with self.subTest(slug=slug, picture=key):
                    data = (render.ROOT / "assets" / slide["images"][key]).read_bytes()
                    width, height = struct.unpack(">II", data[16:24])
                    pic = built.xpath(
                        f'//p:pic[p:blipFill/a:blip/@r:embed="img-{key}"]', namespaces=render.NS
                    )[0]
                    off = pic.find("p:spPr/a:xfrm/a:off", render.NS)
                    ext = pic.find("p:spPr/a:xfrm/a:ext", render.NS)
                    px, py, pw, ph = (
                        int(v) for v in (off.get("x"), off.get("y"), ext.get("cx"), ext.get("cy"))
                    )
                    self.assertAlmostEqual(pw / ph, width / height, delta=0.01)
                    self.assertTrue(x <= px and y <= py, (key, px, py))
                    self.assertTrue(px + pw <= x + cx + 1 and py + ph <= y + cy + 1)

    def test_everything_the_reader_types_in_a_terminal_takes_the_command_style(self):
        deck, _ = compiled("en")
        styles = {e.get("id"): e[0] for e in render.read_xml(render.SRC / "theme/text-styles.xml")}
        command = styles["term-cmd.run"].find("a:solidFill/a:srgbClr", render.NS).get("val")
        plain = styles["term.run"].find("a:solidFill/a:srgbClr", render.NS).get("val")
        typed = 0
        for i, slug in enumerate(self.order, 1):
            if not render.load_slide(slug, "en")["layout"].startswith("terminal"):
                continue
            slide = ET.fromstring(deck.read(f"ppt/slides/slide{i}.xml"))
            previous, previous_typed = "", False
            for p in slide.xpath(
                '//p:sp[p:nvSpPr/p:cNvPr[@name="terminal"]]/p:txBody/a:p', namespaces=render.NS
            ):
                text = "".join(p.xpath(".//a:t/text()", namespaces=render.NS))
                color = p.find("a:r/a:rPr/a:solidFill/a:srgbClr", render.NS).get("val")
                continues = previous.endswith("\\") or (text[:1] == " " and text.strip()[:1] != "·")
                is_typed = text.startswith(("$ ", "> ")) or (previous_typed and continues)
                with self.subTest(slug=slug, line=text[:40]):
                    if is_typed:
                        self.assertEqual(color, command)
                        typed += 1
                    elif text[:1] not in ("", " ", "#", "["):
                        self.assertEqual(color, plain)
                previous, previous_typed = text, is_typed
        self.assertGreater(typed, 20)

    def test_every_layout_and_asset_in_the_source_is_used(self):
        layouts, assets = set(), set()
        for slug in self.order:
            for language in ("en", "zh-CN"):
                slide = render.load_slide(slug, language)
                layouts.add(slide["layout"])
                assets |= set(slide.get("images", {}).values())
        self.assertEqual(layouts, {p.stem for p in (render.SRC / "layouts").glob("*.xml")})
        self.assertEqual(assets, {p.name for p in (render.ROOT / "assets").glob("*.png")})

    def test_no_real_api_key_appears_in_the_source(self):
        key = re.compile(r"sk-[A-Za-z0-9]{12,}")
        for path in (render.SRC / "slides").rglob("*.json"):
            with self.subTest(path=path.name):
                self.assertIsNone(key.search(path.read_text(encoding="utf-8")))

    def test_edited_source_reaches_slides_notes_and_page_references(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            shutil.copytree(render.SRC, src)
            shutil.copytree(render.ROOT / "assets", Path(tmp) / "assets")
            manifest = render.get_json(src / "deck.json")
            first, second = manifest["chapters"][0]["slides"][1:3]
            manifest["chapters"][0]["slides"][1:3] = [second, first]
            (src / "deck.json").write_text(json.dumps(manifest), encoding="utf-8")
            path = src / "slides/en" / f"{first}.json"
            slide = render.get_json(path)
            slide["copy"]["headline"] = "An edited headline"
            slide["speaker_notes"] = "See slide {{page:" + second + "}} first."
            path.write_text(json.dumps(slide), encoding="utf-8")
            with patch.object(render, "SRC", src), patch.object(render, "ROOT", Path(tmp)):
                content, _ = render.compile_deck("en")
            with ZipFile(BytesIO(content)) as deck:
                moved = ET.fromstring(deck.read("ppt/slides/slide3.xml"))
                self.assertIn("An edited headline", texts(moved))
                self.assertEqual(shape_texts(moved, "@page"), ["03"])
                notes = ET.fromstring(deck.read("ppt/notesSlides/notesSlide3.xml"))
                self.assertEqual(texts(notes), ["See slide 2 first."])

    def test_a_slide_with_a_missing_slot_is_refused(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            shutil.copytree(render.SRC, src)
            slug = self.order[1]
            path = src / "slides/en" / f"{slug}.json"
            slide = render.get_json(path)
            slide["copy"].pop("headline")
            path.write_text(json.dumps(slide), encoding="utf-8")
            with patch.object(render, "SRC", src), patch.object(render, "ROOT", render.ROOT):
                with self.assertRaisesRegex(ValueError, "headline"):
                    render.compile_deck("en")


if __name__ == "__main__":
    unittest.main()
