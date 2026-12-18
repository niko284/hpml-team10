# Report and presentation sources

The [report and presentation PDFs](../../deliverables/) are the submission copies. The [editable slides](Team10_HPML_Final_Presentation.pptx) and [supplement](supplement.pdf) are supporting files.

## Compile the paper

Use this directory as the project root in Overleaf. Select `conference_101719.tex` as the main document. Select `supplement.tex` for the separate measurements appendix. Both documents use the standard IEEEtran conference class and the same `figures/` directory. Citations are included in the main source. The archived PDFs were built with Tectonic.

```bash
tectonic conference_101719.tex
tectonic supplement.tex
```

## Check the measurements

Run `python scripts/rebuild.py` from the repository root. The [figure directory](../../results/dashboard/figures/) includes the nine quantitative plots used in the main report and supplement. The [four table fragments](../../results/dashboard/tables/) contain the reported means, normalized sweep, earlier scheduler results and detailed sweep. The paper sources include the typeset tables so that both documents compile independently of Python. The original protocol diagram and two supplementary plots with names beginning with `policy-` are preserved as vector PDFs here.

[Replay index](../../results/studies/) · [Workload and controls](../MATCHED.md) · [Concurrency sweep](../SCALING32.md)
