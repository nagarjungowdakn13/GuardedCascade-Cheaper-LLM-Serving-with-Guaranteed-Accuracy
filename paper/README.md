# Paper

`main.tex` contains **no typed numbers**. Every number is a `\gcnum{key}` macro, and every
table is a generated file. Both come from saved results:

```bash
uv run python paper/make_numbers.py      # -> paper/generated/numbers.tex + table_*.tex
cd paper && latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main ×2
```

`make_numbers.py` takes the latest non-mock run of each experiment under `results/`
(override with `--main/--shift/--overhead/--synthetic DIR`) and lists the run directories
and git commits it used at the top of `numbers.tex`. It refuses mock runs. Experiments
that haven't run expand to **[not run]**, so a draft can't show a number that doesn't
exist.

Figures: use the PNGs under `results/<exp>/<UTC>/figures/` (each has a CSV of the plotted
values next to it).
