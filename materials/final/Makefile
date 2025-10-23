# Makefile for LaTeX document compilation

# Main document name (without .tex extension)
MAIN = main

# Output PDF name (customize this!)
OUTPUT = Group1_Final_Report

# Compiler
LATEX = pdflatex
BIBTEX = bibtex
BIBLATEX = biber

# Build directory
BUILD_DIR = build

# Flags
LATEX_FLAGS = -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD_DIR) -jobname=$(MAIN)

.PHONY: all clean cleanall view

all: $(OUTPUT).pdf

$(OUTPUT).pdf: $(MAIN).tex
	@mkdir -p $(BUILD_DIR)
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex
	$(BIBLATEX) $(BUILD_DIR)/$(MAIN)
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex
	@cp $(BUILD_DIR)/$(MAIN).pdf $(OUTPUT).pdf
	@echo "PDF created: $(OUTPUT).pdf"

clean:
	@rm -rf $(BUILD_DIR)

cleanall: clean
	@rm -f $(OUTPUT).pdf

view: $(OUTPUT).pdf
	@open $(OUTPUT).pdf || xdg-open $(OUTPUT).pdf || evince $(OUTPUT).pdf

# Quick compile (single pass, no bibliography)
quick:
	@mkdir -p $(BUILD_DIR)
	$(LATEX) $(LATEX_FLAGS) $(MAIN).tex
	@cp $(BUILD_DIR)/$(MAIN).pdf .
