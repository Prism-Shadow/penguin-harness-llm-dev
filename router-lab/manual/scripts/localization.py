"""Apply a translation to a slide's source and mark the compiled text with its language."""


def apply_translation(slide, localized):
    """Copy, notes, table cells, crumbs and screenshots come from the translation; the slots must match."""
    if slide["copy"].keys() != localized["copy"].keys():
        raise ValueError(
            f"{slide['layout']}: translated copy slots differ from English"
        )
    slide["copy"] = localized["copy"]
    slide["speaker_notes"] = localized["speaker_notes"]
    slide["font_points"] = localized.get("font_points", {})
    if not slide["font_points"].keys() <= slide["copy"].keys():
        raise ValueError(f"{slide['layout']}: unknown font override")
    if slide.get("tables", {}).keys() != localized.get("tables", {}).keys():
        raise ValueError(
            f"{slide['layout']}: translated table set differs from English"
        )
    for key, table in localized.get("tables", {}).items():
        if [len(row) for row in table] != [len(row) for row in slide["tables"][key]]:
            raise ValueError(f"{slide['layout']}/{key}: translated table shape differs")
        slide["tables"][key] = table
    if "crumb" in slide or "crumb" in localized:
        slide["crumb"] = localized.get("crumb")
    images = localized.get("images", {})
    if not images.keys() <= slide.get("images", {}).keys():
        raise ValueError(f"{slide['layout']}: unknown translated image")
    slide.setdefault("images", {}).update(images)


def localize(tree, ns):
    """Mark every run as Chinese so line breaking and proofing follow zh-CN."""
    for style in tree.xpath(".//a:rPr | .//a:defRPr | .//a:endParaRPr", namespaces=ns):
        style.set("lang", "zh-CN")
