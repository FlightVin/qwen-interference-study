# Build of the intermediate Phase A report

Run from the study folder (research/Dec-06-2026-03-vineeth-babel-optimizer-interference/):

    ~/.venvs/qis-analysis/bin/python reports/intermediate/build/make_all.py --export artifacts/results/boi-A-export3/export
    ~/.venvs/qis-analysis/bin/python reports/intermediate/build/test_analysis.py

- Environment: ~/.venvs/qis-analysis (Python 3.14; numpy, matplotlib, pypandoc-binary).
- Export: a read-only copy of the compact training logs of every Phase A run (rounds, steps, groups, evals, checkpoint log), made by `code/boi/export.py` on the cluster and harvested to artifacts/results/<export job>/export.
- Validity: `validity.json` lists, for runs that are not training at export time, the last round covered by a committed checkpoint. Later logged rounds are dropped (they are repeated on resume).
- Outputs: tables in out/ (Markdown + JSON), figures in figures/ (PNG + PDF).

PDF (in reports/intermediate/), pandoc from pypandoc-binary:

    PANDOC=$(~/.venvs/qis-analysis/bin/python -c "import pypandoc; print(pypandoc.get_pandoc_path())")
    $PANDOC report.md -o report.pdf --pdf-engine=xelatex -H build/pdf-header.tex -V geometry:margin=1in -V mainfont="Helvetica Neue"

Report drafts and their data:
- Drafts 1–3: export of 9 Dec 2026 20:28 UTC (boi-A-export3).
