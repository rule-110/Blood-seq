# Demultiplexing MULTI-seq barcode triplets

Each 10x lane holds nuclei from up to 96 donors. Before pooling, the nuclei in each
well were labelled with **3 of 288 MULTI-seq barcodes** (lipid-anchored oligos
OL478–OL765). This folder turns the sequenced barcode library into a donor-well call
for every nucleus: **singlet** (one well), **doublet** (two wells in one droplet) or
**unassigned**.

```
MULTI-seq barcode FASTQs (R1: 10x cell barcode + UMI, R2: MULTI-seq barcode)
  └─ 1. filter_fastq/          keep reads from called cells, fix 1-mismatch cell barcodes
      └─ 2. CITE-seq-Count     count UMIs per MULTI-seq barcode per cell
          └─ 3. multiseq_triplet_demux.R   call the well (3-barcode combination) per cell
```

The calls are then matched to donors with the plate map, and checked against
genotype-based demultiplexing (Vireo). That step is not in this folder yet.

## Files

| File | What it is |
|---|---|
| `filter_fastq/filter_fastq.cpp` | Read filter used for the paper (written by Jilong, Macosko lab) |
| `filter_fastq/filter_fastq_exactmatch.cpp` | Same, exact matches only (used when the distance is 0) |
| `filter_fastq/filter_fastq.py` | Python port of the two above; same output, also reads/writes `.gz` |
| `filter_fastq/run_filter.sh` | Compiles the C++ filter if needed and runs it with the paper's settings |
| `barcodes/bloodRxiv_oligos.csv` | All oligos to order (full sequences, modifications, well of each barcode) |
| `barcodes/tag_list_OL478_OL765.csv` | The 288 MULTI-seq barcode sequences (`sequence,name`), for CITE-seq-Count |
| `barcodes/well_combinations_NL9_1_1009.csv` | The 3 barcodes in each well: row 1 = A1, row 2 = A2 … row 96 = H12 |
| `select_cell_barcodes.R` | Optional: makes the cell barcode list of step 1 from a UMI cut-off |
| `multiseq_triplet_demux.R` | Calls singlets, doublets and wells from the CITE-seq-Count matrix |

Well *n* carries barcodes *n*, *n* + 96 and *n* + 192 of the tag list (A1 = OL478, OL574,
OL670; H12 = OL573, OL669, OL765).

## Ordering the oligos

`barcodes/bloodRxiv_oligos.csv` lists every oligo of the protocol, 5'→3', with a short
name (`bRx-…`) and the Macosko-lab oligo ID (`OL…`):

| Name | Oligo | Use |
|---|---|---|
| `bRx-ANC` | 5' cholesterol-TEG anchor (OL277) | Labelling, mixed 1:1 with the barcodes |
| `bRx-COANC` | 3' TEG-cholesterol co-anchor (OL278) | Labelling, added after the anchor/barcode mix |
| `bRx-BC001` … `bRx-BC288` | Sample barcodes OL478–OL765: `CCTTGGCACCCGAGAATTCCA` + 12-nt barcode + A30 | Labelling; the `well` column gives the well each one goes to |
| `bRx-cDNA-ADD` | MULTI-seq additive primer (OL290) | cDNA amplification |
| `bRx-RPI-D703` … `bRx-RPI-D712` | TruSeq RPI index primers with the MULTI-seq handle | Barcode library PCR, one index per lane |
| `bRx-P5-SI` | 10x P5 hybrid primer (OL421) | Not used (the protocol takes the SI primer from the 10x kit); listed as an untested in-house substitute |

The barcode columns of this file match `tag_list_OL478_OL765.csv` and
`well_combinations_NL9_1_1009.csv`: the same 288 sequences in the same order, and each
barcode in the well the key gives it. So a plate made from the `well` column can be
demultiplexed with the well key as it is.

## Requirements

- `g++` (C++11) for the filter, or Python 3 + numpy for `filter_fastq.py`
- [CITE-seq-Count](https://github.com/Hoohm/CITE-seq-Count) (`pip install CITE-seq-Count`)
- R with the `Matrix` package
- Cell Ranger output for the gene-expression library of the same lane (for the cell barcode list)

## 1. Filter reads to called cells

Keeps the read pairs whose 10x cell barcode (first 16 bases of R1) is within Hamming
distance 1 of a barcode in the cell list below. The barcode is replaced by the matched one,
and barcodes with two equally close matches are dropped. This removes reads from empty
droplets and fixes sequencing errors in the cell barcode, so the MULTI-seq counts line up
with the gene-expression cells.

### Input: the cell barcode list (one per 10x lane)

A plain-text file with the 10x cell barcodes of the nuclei called in the gene-expression
library of the **same lane**, one per line. The `-1` suffix may be left in (everything
after `-` is ignored):

```
AAACCCAAGAAGCTCG-1
AAACCCAAGATCCAAA-1
AAACCCAAGATTTGCC-1
```

Make it from the Cell Ranger output of that lane, either:

- **Cell Ranger's own cell calls**: `zcat outs/filtered_feature_bc_matrix/barcodes.tsv.gz > LIB_cells.txt`
- **a UMI cut-off**: keep the barcodes with more than a chosen number of UMIs (for example
  1,000) in the gene-expression matrix:

  ```bash
  Rscript select_cell_barcodes.R outs/filtered_feature_bc_matrix 1000 LIB_cells.txt
  ```

The number of lines in this file (`wc -l LIB_cells.txt`) is the `-cells` value for step 2.

### Run

```bash
filter_fastq/run_filter.sh  LIB_R1.fastq LIB_R2.fastq  LIB_cells.txt  LIB_filtered_R1.fastq LIB_filtered_R2.fastq
gzip LIB_filtered_R1.fastq LIB_filtered_R2.fastq
```

`LIB_R1.fastq` / `LIB_R2.fastq` are the MULTI-seq barcode library reads of that lane
(uncompressed: `gunzip -k` them first).

Arguments of the program itself, in order: R1, R2, barcode list, output R1, output R2,
distance (paper: `1`), correct barcode (`true`), unique match only (`true`). The C++
program reads uncompressed FASTQ only. `filter_fastq.py` takes the same arguments and
accepts `.gz`. On test data its output is byte-identical to the C++ program.

The program prints the number of reads kept and, at the end, how many distinct cell
barcodes were at each Hamming distance from the list.

## 2. Count MULTI-seq barcodes per cell

```bash
CITE-seq-Count \
  -R1 LIB_filtered_R1.fastq.gz -R2 LIB_filtered_R2.fastq.gz \
  -t barcodes/tag_list_OL478_OL765.csv \
  -cbf 1 -cbl 16 -umif 17 -umil 28 \
  -cells N_CELLS \
  -o LIB.tsv
```

- `-cbf 1 -cbl 16`: 10x cell barcode = R1 bases 1–16; `-umif 17 -umil 28`: 12-base UMI (10x v3 chemistry).
- `-cells`: the number of cells in the cell barcode list of step 1 (`wc -l LIB_cells.txt`),
  for example 17,047 for library NL9.1.1608 C1.
- Output: `LIB.tsv/umi_count/` with `matrix.mtx.gz`, `features.tsv.gz` (`tag1-ATGCAATAGACG`
  … `tag288-…`, `unmapped`) and `barcodes.tsv.gz`.

## 3. Call wells, singlets and doublets

```bash
Rscript multiseq_triplet_demux.R \
  --umi_dir LIB.tsv/umi_count \
  --combo barcodes/well_combinations_NL9_1_1009.csv \
  --out LIB
```

For each cell, the 288 barcodes are ranked by UMI count:

1. **Labelled**: all 3 barcodes of one well are among the cell's top 5, and the 3rd best
   barcode has at least 1 UMI.
2. **Doublet**: all 3 barcodes of 2 or more wells are among the top 8, and the 8th best
   barcode has at least 1 UMI. Cells whose 3rd and 4th best barcodes have equal counts are
   not tested here.
3. **Singlet** = labelled and not a doublet.

Outputs:

| File | Content |
|---|---|
| `LIB_cell_calls.tsv` | One line per cell: status, well, doublet wells, total and top-4 barcode UMIs |
| `LIB_singlets_by_well.tsv` | One column per well (A1…H12) listing its singlet cell barcodes |
| `LIB_well_summary.tsv` | Per well: barcodes, labelled cells, doublets, singlets, % doublets |
| `LIB_summary.txt` | Labelling, singlet, doublet and unassigned rates (% of all cells) |
| `LIB_plots.pdf` | Labelled cells, % doublets and singlets per well |

Cell barcodes in the outputs have no `-1` suffix (CITE-seq-Count drops it).

This script is a cleaned-up version of the one used for the paper and gives identical
calls on the libraries tested (for example NL9.1.1608 C4: 17,024 cells, 91.8 % labelled,
66.6 % singlets, 26.7 % doublets).
