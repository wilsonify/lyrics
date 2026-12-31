PYTHON ?= python3
JUPYTER_BOOK ?= jupyter-book
BOOK_DIR := docs/book/lyrics
BUILD_DIR := $(BOOK_DIR)/_build

.PHONY: all build check clean

all: build

build:
	$(JUPYTER_BOOK) build $(BOOK_DIR)

check:
	$(PYTHON) -m pytest

clean:
	rm -rf $(BUILD_DIR) .jupyter_cache docs/_build build dist
