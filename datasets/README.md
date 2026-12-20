# Training and supplementary validation data

The files in this directory are the author-supplied training datasets and supplementary peripheral blood validation inputs. Their contents are preserved without additional filtering or deduplication during upload preparation.

## Training datasets

| File | Total records | Positive (`Label = 1`) | Negative (`Label = 0`) | Positive-to-negative ratio |
| --- | ---: | ---: | ---: | --- |
| `train_TRTCRi.xlsx` | 3,616 | 1,808 | 1,808 | 1:1 |
| `train_Tumori.csv` | 20,460 | 1,808 | 18,652 | Approximately 1:10 |

Both files contain the six paired-chain input fields `TRAV`, `CDR3a`, `TRAJ`, `TRBV`, `CDR3b`, and `TRBJ`, plus `Label`. Column order differs between the files; the training loader selects fields by name. `train_Tumori.csv` replaces the previously published `train_Tumori.xlsx`; the README training command and training-script default use the CSV file.

## Figure 13 data review

This branch preserves the supplied processed CSV contents and row order. The sample labels and read counts are provisional. Do not use these files as verified clinical validation data until the study team has reconciled them with the source records. The training files are unchanged.

| Source | Supplied group | Files |
| --- | --- | ---: |
| [GSE270387](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE270387) | Prostate cancer | 37 |
| GSE270387 | Healthy control | 16 |
| [GSE161918](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE161918) | Healthy control | 13 |
| [GSE267639](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE267639) | Healthy control | 3 |
| [GSE243905](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243905) | HIV, descriptive cohort | 8 |
| **Total** | | **77** |

Each CSV in `validation/` contains paired TCR records for one sample. The fields include the six sequence segments, `reads_A`, `reads_B`, `frequency` and `Tumori_probability`. The group labels follow the supplied files. Numbered filenames are local to this version. Avoid linking individuals across versions by file number.

### Reproduction and limitations

Ranking by total reads per pair with ties in file order, retaining the top 5% rounded up, and using the manuscript scale of 31.92 and threshold above 0.5 gives 23 of 37 supplied case samples above threshold. All 32 supplied healthy controls and all eight HIV samples fall below threshold. These calculations use the supplied predictions.

- Compared with [the preceding snapshot](https://github.com/XieBioLab/TRTCRi-Tumori/tree/360a3ae8c13600986999714b6830fbeb8a48c9dc/datasets), 14 of the 53 GSE270387 files have different group assignments and 52 have differences in read counts after matching on the six sequence fields with multiplicities.
- Six supplied group labels require review against [GEO metadata](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE270nnn/GSE270387/matrix/). Three supplied controls have a lethal or nonlethal prostate cancer classification. Three supplied cases have no such classification. A missing classification alone does not establish control status.
- In 47 of the 53 samples, 406 paired records in total exceed the sum of the largest TRA and largest TRB read counts in the corresponding public filtered contig annotations. The stated one-contig-per-chain rule cannot explain those values. The source files and any transformations need verification.

## File manifest

[`manifest.csv`](manifest.csv) covers two training files and 77 processed samples. Each entry includes the repository path, role, accession and group where applicable, data row count excluding the header, file size in bytes and SHA-256 checksum.
