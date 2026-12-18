#!/usr/bin/env Rscript
# =============================================================================
# multiseq_triplet_demux.R
#
# Assign each nucleus to its sample well from MULTI-seq barcode counts, when
# every well was labelled with a COMBINATION OF 3 barcodes (288 barcodes,
# 96 wells). Also flags doublets (two wells in one droplet).
#
# Cleaned-up, documented version of "Multi_seq_barcodes_288bc_2.txt"
# (bloodRxiv / Blood-seq). The calling rules are unchanged, so the calls are
# identical to the original script (checked on library 1608_C4).
#
# -----------------------------------------------------------------------------
# INPUTS
#   --umi_dir  Folder written by CITE-seq-Count (the "umi_count" folder) with
#              matrix.mtx.gz, features.tsv.gz, barcodes.tsv.gz.
#              Rows = barcodes ("tag1-ATGCAATAGACG", ... plus "unmapped"),
#              columns = 10x cell barcodes.
#   --combo    CSV, no header, one row per well, 3 columns = the 3 barcode
#              sequences that went into that well. Row 1 = well A1, row 2 = A2,
#              ... row 12 = A12, row 13 = B1, ... row 96 = H12.
#              For bloodRxiv: barcodes/well_combinations_NL9_1_1009.csv
#              (well n = tags n, n+96, n+192).
#   --out      Prefix for the output files (default "multiseq").
#
# OUTPUTS
#   <out>_cell_calls.tsv       one line per cell: singlet / doublet / unassigned,
#                              well, and counts of the top barcodes
#   <out>_singlets_by_well.tsv same layout as the original script's output:
#                              one column per well (A1..H12), singlet cell
#                              barcodes listed below, padded with NA
#   <out>_well_summary.tsv     per well: labelled cells, doublets, singlets
#   <out>_summary.txt          labelling, singlet and doublet rates
#   <out>_plots.pdf            cells per well, % doublets per well, singlets per well
#
# USAGE
#   Rscript multiseq_triplet_demux.R --umi_dir path/to/umi_count \
#       --combo barcodes/well_combinations_NL9_1_1009.csv --out 1608_C4
#
# Needs only the R package "Matrix".
#
# -----------------------------------------------------------------------------
# HOW THE CALLING WORKS
#   For each cell, rank the 288 barcodes by UMI count (highest first).
#
#   Step 1, labelling: look at the top 5 barcodes. If all 3 barcodes of one well
#     are among them, the cell is labelled with that well. The 3rd best barcode
#     must have at least 1 UMI. (If 2 wells qualified, the one with the higher
#     mean count of its 3 barcodes would win; with a window of 5 this cannot
#     happen.)
#
#   Step 2, doublets: look at the top 8 barcodes. If all 3 barcodes of 2 or more
#     wells are among them, the cell is a doublet. The 8th best barcode must
#     have at least 1 UMI. Cells whose 3rd and 4th best barcodes have the same
#     count are ambiguous and are not tested in this step.
#
#   Singlet = labelled in step 1 and not a doublet in step 2.
#
#   Ties: when barcodes have equal counts, the barcode that comes later in the
#   barcode list ranks higher (this is what R's order() gives when read from
#   the end, as in the original script).
# =============================================================================

suppressPackageStartupMessages(library(Matrix))

# ---------------------------------------------------------------- parameters
# Values used for bloodRxiv; same as in the original script.
N_PER_WELL      <- 3   # barcodes per well
LABEL_WINDOW    <- 5   # step 1: top-N barcodes searched for a complete triplet
DOUBLET_WINDOW  <- 8   # step 2: top-N barcodes searched for 2+ complete triplets
PLATE_ROWS      <- LETTERS[1:8]
PLATE_COLS      <- 1:12

# ------------------------------------------------------- command-line options
parse_args <- function(args) {
  opts <- list(umi_dir = "./umi_count", combo = NULL, out = "multiseq")
  i <- 1
  while (i <= length(args)) {
    key <- sub("^--", "", args[i])
    if (!key %in% names(opts)) stop("Unknown option: ", args[i])
    opts[[key]] <- args[i + 1]
    i <- i + 2
  }
  if (is.null(opts$combo)) stop("Please give --combo (the well -> 3 barcodes CSV).")
  opts
}
opts <- parse_args(commandArgs(trailingOnly = TRUE))

# ---------------------------------------------------------------- load data
read_umi_counts <- function(umi_dir) {
  counts   <- readMM(file.path(umi_dir, "matrix.mtx.gz"))
  features <- read.delim(file.path(umi_dir, "features.tsv.gz"), header = FALSE,
                         stringsAsFactors = FALSE)$V1
  cells    <- read.delim(file.path(umi_dir, "barcodes.tsv.gz"), header = FALSE,
                         stringsAsFactors = FALSE)$V1
  counts <- as.matrix(counts)
  dimnames(counts) <- list(features, cells)
  # Drop the "unmapped" row; keep only real barcodes ("tagN-SEQUENCE").
  counts[grepl("-[ACGTN]+$", features), , drop = FALSE]
}

counts <- read_umi_counts(opts$umi_dir)          # barcodes x cells
tag_seq <- sub("^.*-", "", rownames(counts))      # "tag1-ATGC..." -> "ATGC..."
n_tags  <- nrow(counts)
n_cells <- ncol(counts)

combo <- as.matrix(read.csv(opts$combo, header = FALSE, stringsAsFactors = FALSE,
                            fileEncoding = "UTF-8-BOM"))
n_wells    <- nrow(combo)
well_names <- paste0(rep(PLATE_ROWS, each = length(PLATE_COLS)), PLATE_COLS)[1:n_wells]

# For each barcode (row of the count matrix), which well it belongs to.
well_of_tag <- rep(NA_integer_, n_tags)
for (w in 1:n_wells) {
  rows <- match(combo[w, ], tag_seq)
  if (anyNA(rows)) stop("Well ", well_names[w], ": barcode not found in the count matrix: ",
                        paste(combo[w, is.na(rows)], collapse = ", "))
  well_of_tag[rows] <- w
}
if (anyDuplicated(c(combo))) stop("A barcode is used in more than one well.")

cat(sprintf("%d cells, %d barcodes, %d wells\n", n_cells, n_tags, n_wells))

# -------------------------------------------------- rank barcodes in each cell
# top_tags[k, cell] = row index of the k-th best barcode in that cell
# top_umis[k, cell] = its UMI count
n_rank   <- DOUBLET_WINDOW + 1
top_tags <- apply(counts, 2, function(x) rev(order(x))[1:n_rank])
top_umis <- matrix(counts[cbind(c(top_tags), rep(1:n_cells, each = n_rank))],
                   nrow = n_rank)
top_wells <- matrix(well_of_tag[top_tags], nrow = n_rank)

# Wells that have all their barcodes inside the top-N window of a cell.
complete_wells <- function(wells_in_window) {
  tab <- table(wells_in_window)
  as.integer(names(tab)[tab >= N_PER_WELL])
}

# ------------------------------------------------------------- step 1: label
label_well <- rep(NA_integer_, n_cells)
for (cell in 1:n_cells) {
  hits <- complete_wells(top_wells[1:LABEL_WINDOW, cell])
  if (length(hits) == 0) next
  if (length(hits) > 1) {   # keep the well with the highest mean count
    mean_umis <- sapply(hits, function(w) mean(counts[well_of_tag == w, cell]))
    hits <- hits[which.max(mean_umis)]
  }
  label_well[cell] <- hits
}
# The 3rd best barcode must have at least 1 UMI.
label_well[top_umis[N_PER_WELL, ] == 0] <- NA
labelled <- !is.na(label_well)

# ----------------------------------------------------------- step 2: doublets
is_doublet    <- rep(FALSE, n_cells)
doublet_wells <- rep(NA_character_, n_cells)
ambiguous     <- top_umis[N_PER_WELL, ] == top_umis[N_PER_WELL + 1, ]
for (cell in which(!ambiguous)) {
  hits <- complete_wells(top_wells[1:DOUBLET_WINDOW, cell])
  if (length(hits) >= 2 && top_umis[DOUBLET_WINDOW, cell] > 0) {
    is_doublet[cell]    <- TRUE
    doublet_wells[cell] <- paste(well_names[sort(hits)], collapse = ";")
  }
}

# ------------------------------------------------------------- final status
status <- ifelse(is_doublet, "doublet", ifelse(labelled, "singlet", "unassigned"))

cell_calls <- data.frame(
  cell_barcode  = colnames(counts),
  status        = status,
  well          = ifelse(status == "singlet", well_names[label_well], NA),
  labelled_well = well_names[label_well],   # step-1 call, also for doublets
  doublet_wells = doublet_wells,
  total_umis    = colSums(counts),
  umis_1st      = top_umis[1, ],
  umis_2nd      = top_umis[2, ],
  umis_3rd      = top_umis[3, ],
  umis_4th      = top_umis[4, ],
  stringsAsFactors = FALSE
)
write.table(cell_calls, paste0(opts$out, "_cell_calls.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# Singlets listed per well (layout of the original script's output).
singlets_per_well <- lapply(1:n_wells, function(w)
  cell_calls$cell_barcode[cell_calls$status == "singlet" & label_well == w])
max_len <- max(lengths(singlets_per_well), 1)
by_well <- sapply(singlets_per_well, function(x) { length(x) <- max_len; x })
by_well <- matrix(by_well, ncol = n_wells, dimnames = list(NULL, well_names))
write.table(by_well, paste0(opts$out, "_singlets_by_well.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# Per-well summary. "labelled" includes cells later called doublets.
well_summary <- data.frame(
  well       = well_names,
  barcodes   = apply(combo, 1, paste, collapse = ";"),
  labelled   = tabulate(label_well[labelled], n_wells),
  doublets   = tabulate(label_well[labelled & is_doublet], n_wells),
  singlets   = lengths(singlets_per_well)
)
well_summary$pct_doublets <- round(100 * well_summary$doublets / well_summary$labelled, 1)
write.table(well_summary, paste0(opts$out, "_well_summary.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# Rates, as percentages of all cells in the count matrix.
rates <- c(
  cells             = n_cells,
  labelling_rate    = round(100 * mean(labelled), 2),
  singlet_rate      = round(100 * mean(status == "singlet"), 2),
  doublet_rate      = round(100 * mean(is_doublet), 2),
  unassigned_rate   = round(100 * mean(status == "unassigned"), 2)
)
writeLines(paste(names(rates), rates, sep = "\t"), paste0(opts$out, "_summary.txt"))
print(rates)

# ------------------------------------------------------------------- plots
pdf(paste0(opts$out, "_plots.pdf"), width = 14, height = 5)
barplot(well_summary$labelled, names.arg = well_names, las = 2, cex.names = 0.6,
        ylab = "Cells", main = "Labelled cells per well (including doublets)")
barplot(well_summary$pct_doublets, names.arg = well_names, las = 2, cex.names = 0.6,
        ylab = "% doublets", main = "Doublets among labelled cells, per well")
barplot(well_summary$singlets, names.arg = well_names, las = 2, cex.names = 0.6,
        ylab = "Cells", main = "Singlets per well")
invisible(dev.off())
