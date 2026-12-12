# Author checklist — steps that need a human account

Everything below is outside what a script in this repository can do. The archive itself is
complete and self-consistent; only the publication steps remain.

## 1. Add to the existing repository (done, no new repository needed)

The material is published in the **existing** public repository
`https://github.com/BruceLeeLotus/immunity-sentiment-features` on branch `main`, on top of the
2026-10 snapshot `cf35c66`. Do **not** create a second repository: the name is taken and the
newspaper-style duplicate is what the GitHub form rejects.

Future updates from this directory:

```bash
git clone https://github.com/BruceLeeLotus/immunity-sentiment-features
# copy the changed files in, then
git add -A
git commit -m "Release 2026-12 revision: <what changed>"
git push origin main
```

Then tag the revision that matches the submitted manuscript:

```bash
git tag -a v1.1 -m "2026-12 revision release" && git push origin v1.1
```

## 2. Mint the Zenodo DOI

1. In Zenodo → Settings → GitHub, enable the repository (the switch appears only after the
   GitHub account is connected).
2. Create the GitHub release `v1.1`; Zenodo archives it automatically and mints the DOI.
3. Metadata: title, full author list with ORCIDs, licence `MIT` (code) **and** `CC BY 4.0`
   (data), keywords, and the relation to the manuscript.
4. Copy the DOI, in the form `10.5281/zenodo.XXXXXXX`.

## 3. Put the DOI back — three places in paper 1

1. `Manuscript_Revised_Anonymized.tex`, Data availability: replace
   ~~`10.5281/zenodo.XXXXXXX`~~ done — DOI `10.5281/zenodo.25110906`, record
   <https://zenodo.org/records/25110906>.
2. `01_Title_Page/Title_Page.tex`, Data availability line: same replacement.
3. `00_Cover_Letter/Cover_Letter_Neurocomputing.docx` (and its `.md`): same replacement in the
   closing paragraph.
4. Rebuild: `xelatex` twice on the manuscript, `xelatex` once on the title page; confirm 37
   pages total, 21 pages of main text, and no `??` in the log.
5. Update `README.md` (last section) with the assigned DOI, commit and push.

## 4. Licence and data-ethics check

- `LICENSE` (MIT) is already in the repository; the data licence CC BY 4.0 is stated in
  `README.md`. Add a second licence file only if the journal asks for a split file.
- Confirm that `data/*.csv` may be redistributed under CC BY 4.0. If the platform terms forbid
  redistribution of post text, replace the CSVs with row indices plus hashes and say so in
  `README.md`.
- The external irony corpus is **not** included; keep it that way and cite its source.
- The annotation sheets contain no user names or URLs; re-check before publishing.

## 5. Optional but recommended

- Add `CITATION.cff` so GitHub shows a "Cite this repository" button.
- Archive the figure PDFs next to the script that draws them.
- Record the environment: `pip freeze > requirements.txt` in `code/`, and note the 8 GB GPU
  used for the encoder runs (two jobs are not run concurrently).

## 6. Known open item carried by the manuscripts

- Paper 2: the BERT-base row of its Table 5 is a superseded artefact (77.43 %); the re-run
  gives 72.33, 76.44 and 74.71 % at seeds 42, 7 and 2024, two of five seeds still missing. To
  complete it, run `python run_revision_encoder_seeds.py "BERT-base"` (5 seeds, 64 tokens),
  then update the row. The current text marks the row as superseded, so paper 2 is consistent
  without this run.
- Paper 1: the four probes' Holm table and the 18-pattern bootstrap are final; no open run.
