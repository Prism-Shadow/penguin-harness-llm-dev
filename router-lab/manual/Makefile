PYTHON ?= $(if $(wildcard .venv/bin/python),$(abspath .venv/bin/python),python3)
OFFICE ?=

.PHONY: build pptx test preview

# PPTX and PDF, both languages, into dist/ (the PDF needs LibreOffice).
build:
	"$(PYTHON)" scripts/render.py $(if $(OFFICE),--office "$(OFFICE)")

pptx:
	"$(PYTHON)" scripts/render.py --pptx-only

test:
	PYTHONPATH=scripts "$(PYTHON)" -m unittest discover -s tests

# Every PDF page as a 1280-pixel PNG, for review (needs pdftoppm from poppler-utils).
preview: build
	for pdf in dist/*.pdf; do \
		rm -rf "$${pdf%.pdf}"; mkdir -p "$${pdf%.pdf}"; \
		pdftoppm -r 96 -png "$$pdf" "$${pdf%.pdf}/page"; \
	done
