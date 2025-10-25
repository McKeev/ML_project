# Final Report LaTeX Project

This directory contains the LaTeX source files for the Machine Learning project final report.

**IMPORTANT! Don't commit PDFs please, it creates needless diffs.**

## Guidelines

- **Content:** Comprehensive write-up of the full project.
- **Page limit:** 8–12 pages (excluding cover page, table of content, and reference list; including all other content) .
- **Formatting:** Times New Roman, size 11 font, 1.5 line spacing, 1-inch margins on all sides
- **File name:** Group#_Final_Report (replace # with your group number)
- **File format:** PDF
- **Due date:** 23:59, Wed, 29 Oct 2025
- **Policy:** Late submission policy applies

## Structure

```
final/
├── main.tex              # Main LaTeX document
├── includes/
│   └── commands.tex      # Custom commands for figures and tables
├── figures/              # Directory for figure files (PDF, PNG, etc.)
├── references.bib        # Bibliography file
├── Makefile             # Build automation
└── README.md            # This file
```

## Requirements

- LaTeX distribution (TeX Live, MacTeX, or MiKTeX)
- `pdflatex` compiler
- `biber` for bibliography management

## Compiling the Document

### Using Make (Recommended)

```bash
# Full compilation with bibliography
make

# Quick compilation (single pass, no bibliography)
make quick

# View the PDF
make view

# Clean auxiliary files
make clean

# Clean everything including PDF
make cleanall
```

### Manual Compilation

```bash
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex
```

## Custom Commands

The `includes/commands.tex` file provides several custom commands for working with figures and tables:

### Figure Commands

- `\insertfigure{filename}{caption}{label}` - Insert a single figure from `/figures`
- `\insertfigurepos{position}{path}{width}{caption}{label}` - Insert figure with custom positioning
- `\sidefigures{path1}{path2}{caption1}{caption2}{width}{mainlabel}` - Side-by-side figures

### Table Commands

- `\inserttable{filename}{caption}{label}` - Insert a single table from `/tables`
- `\resultstable{caption}{label}{header}{data}` - Basic results table
- `\metricstable{label}{content}` - Performance metrics table
- `\summarytable{label}{content}` - Statistical summary table

### Reference Shortcuts

- `\figref{label}` - Reference to a figure
- `\tabref{label}` - Reference to a table
- `\secref{label}` - Reference to a section

## Usage Examples

### Insert a Figure from `\figures`

```latex
\insertfigure{my_plot.pdf}{Description of the plot}{fig:myplot}
```

### Create a Table from `\tables`
```latex
\inserttable{my_table.tex}{Description of table}{tab:mytable}
```

```latex
\metricstable{tab:metrics}{
    HMM & 0.85 & 0.82 & 0.88 & 0.85 \\
    LSTM & 0.87 & 0.84 & 0.89 & 0.86 \\
}
```

### Side-by-Side Figures

```latex
\sidefigures{figures/plot1.pdf}{figures/plot2.pdf}
    {First plot}{Second plot}{0.45}{fig:comparison}
```

## Adding Figures

Place your figure files (PDF, PNG, JPG) in the `figures/` directory and reference them using the commands above.

## Adding References

Add your bibliography entries to `references.bib` and cite them in the document using `\cite{key}`.
