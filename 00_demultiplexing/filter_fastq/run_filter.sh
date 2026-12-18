#!/bin/bash
# Keep only the MULTI-seq read pairs whose 10x cell barcode belongs to a cell
# called in the gene-expression library, correcting 1-mismatch barcode errors.
#
# usage: run_filter.sh R1.fastq R2.fastq cell_barcodes.tsv out_R1.fastq out_R2.fastq
#
# Parameters used for bloodRxiv: Hamming distance 1, correct the barcode in the
# output (true), keep only barcodes with a single closest match (true).
# Inputs must be uncompressed FASTQ (the C++ program does not read .gz).
# filter_fastq.py takes the same arguments and also reads/writes .gz.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
if [[ ! -x "$here/filter_fastq" ]]; then
    g++ -O2 -std=c++11 -o "$here/filter_fastq" "$here/filter_fastq.cpp"
fi

"$here/filter_fastq" "$1" "$2" "$3" "$4" "$5" 1 true true
