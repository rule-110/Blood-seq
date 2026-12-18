#!/usr/bin/env Rscript
# Write the cell barcodes with more than MIN_UMIS gene-expression UMIs, one per line.
# This list is the input of step 1 (filter_fastq) and its length is -cells in step 2.
#
# usage: Rscript select_cell_barcodes.R MATRIX_DIR MIN_UMIS OUT.txt
#   MATRIX_DIR  Cell Ranger matrix folder (matrix.mtx.gz, features.tsv.gz, barcodes.tsv.gz)
#   MIN_UMIS    keep barcodes with more than this many UMIs (e.g. 1000)
suppressPackageStartupMessages(library(Matrix))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("usage: Rscript select_cell_barcodes.R MATRIX_DIR MIN_UMIS OUT.txt")
matrix_dir <- args[1]; min_umis <- as.numeric(args[2]); out_file <- args[3]

counts   <- readMM(file.path(matrix_dir, "matrix.mtx.gz"))
barcodes <- readLines(file.path(matrix_dir, "barcodes.tsv.gz"))
umis     <- colSums(counts)

keep <- barcodes[umis > min_umis]
writeLines(keep, out_file)
cat(sprintf("%d of %d barcodes have more than %g UMIs; median UMIs of kept cells: %g\n",
            length(keep), length(barcodes), min_umis, median(umis[umis > min_umis])))
