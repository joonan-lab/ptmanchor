#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(data.table))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Usage: fit_official_methods.R INPUT.tsv OUTPUT.tsv MSQROB2_MAXIT_ROB")
input_file <- args[[1L]]
output_file <- args[[2L]]
maxit_rob <- as.integer(args[[3L]])
if (is.na(maxit_rob) || maxit_rob < 1L) stop("MSQROB2_MAXIT_ROB must be a positive integer")
suppressPackageStartupMessages({
  library(MSstatsPTM)
  library(msqrob2)
  library(SummarizedExperiment)
  library(S4Vectors)
})
stopifnot(as.character(packageVersion("MSstatsPTM")) == "2.4.4",
          as.character(packageVersion("msqrob2")) == "1.10.0")

tab <- fread(input_file)
tab[, GROUP := factor(condition, levels = c("Control", "Treatment"))]
parent <- unique(tab[, .(parent_id, subject, sample_id, GROUP, protein_log2)])
stopifnot(!anyDuplicated(parent[, .(parent_id, sample_id)]))

level_data <- function(d, id, value) {
  data.table(
    RUN = d$sample_id, Protein = id, LogIntensities = value,
    originalRUN = d$sample_id, GROUP = d$GROUP, SUBJECT = d$subject,
    TotalGroupMeasurements = as.integer(ave(seq_along(id), id,
                                             as.character(d$GROUP), FUN = length)),
    NumMeasuredFeature = 1L, MissingPercentage = 0,
    more50missing = FALSE, NumImputedFeature = 0L
  )
}
feature_data <- function(d, id, value) {
  data.table(
    PROTEIN = id, PEPTIDE = paste0(id, "_pep"), TRANSITION = "precursor",
    FEATURE = paste0(id, "_feat"), LABEL = factor("L"), GROUP = d$GROUP,
    RUN = d$sample_id, SUBJECT = d$subject, FRACTION = 1L,
    originalRUN = d$sample_id, censored = FALSE, INTENSITY = 2^value,
    ABUNDANCE = value, newABUNDANCE = value, predicted = value
  )
}

msstats_data <- list(
  PTM = list(ProteinLevelData = level_data(tab, tab$site_id, tab$ptm_log2),
             FeatureLevelData = feature_data(tab, tab$site_id, tab$ptm_log2),
             SummaryMethod = "TMP"),
  PROTEIN = list(ProteinLevelData = level_data(parent, parent$parent_id, parent$protein_log2),
                 FeatureLevelData = feature_data(parent, parent$parent_id, parent$protein_log2),
                 SummaryMethod = "TMP")
)
contrast <- matrix(c(-1, 1), nrow = 1,
                   dimnames = list("Treatment-Control", c("Control", "Treatment")))
msstats_fit <- MSstatsPTM::groupComparisonPTM(
  msstats_data, data.type = "LabelFree", contrast.matrix = contrast,
  moderated = FALSE, use_log_file = FALSE, verbose = FALSE
)
msstats <- as.data.table(msstats_fit$ADJUSTED.Model)
msstats <- msstats[, .(
  site_id = as.character(Protein), method = "MSstatsPTM 2.4.4",
  effect = as.numeric(log2FC), p_two_sided = as.numeric(pvalue)
)]
msstats[, p_greater := ifelse(is.finite(p_two_sided),
                              ifelse(effect >= 0, p_two_sided / 2,
                                     1 - p_two_sided / 2), NA_real_)]

wide <- dcast(tab, site_id + subject ~ condition,
              value.var = c("ptm_log2", "protein_log2"))
wide[, dpu_delta := (ptm_log2_Treatment - protein_log2_Treatment) -
                       (ptm_log2_Control - protein_log2_Control)]
sites <- sort(unique(wide$site_id))
subjects <- sort(unique(wide$subject))
d <- dcast(wide, site_id ~ subject, value.var = "dpu_delta")
setkey(d, site_id)
d <- d[sites]
assay <- as.matrix(d[, subjects, with = FALSE])
rownames(assay) <- sites
colnames(assay) <- subjects

col_data <- DataFrame(dummy = factor(rep("paired_delta", length(subjects))),
                      row.names = subjects)
se <- SummarizedExperiment(assays = list(logintensities = assay), colData = col_data)
se <- msqrob2::msqrob(se, formula = ~1, robust = TRUE, ridge = FALSE,
                      maxitRob = maxit_rob)
models <- rowData(se)[["msqrobModels"]]
valid_models <- which(!vapply(models, is.null, logical(1)))
if (!length(valid_models)) stop("msqrob2 returned no estimable site model")
parameters <- names(msqrob2::getCoef(models[[valid_models[[1L]]]]))
contrast <- msqrob2::makeContrast("(Intercept) = 0", parameterNames = parameters)
se <- msqrob2::hypothesisTest(se, contrast = contrast)
result_column <- colnames(contrast)
msqrob <- as.data.table(as.data.frame(rowData(se)[[result_column]]),
                         keep.rownames = "site_id")
msqrob <- msqrob[, .(
  site_id = as.character(site_id), method = "msqrob2 1.10.0",
  effect = as.numeric(logFC), p_two_sided = as.numeric(pval)
)]
msqrob[, p_greater := ifelse(is.finite(p_two_sided),
                             ifelse(effect >= 0, p_two_sided / 2,
                                    1 - p_two_sided / 2), NA_real_)]

out <- rbindlist(list(msstats, msqrob), use.names = TRUE, fill = TRUE)
fwrite(out[, .(site_id, method, effect, p_greater)], output_file, sep = "\t")
