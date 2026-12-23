# Synthetic tests for hr2.R (HR-2, design doc 2026-11-28 sections 5 and 6).
# Run from any folder:  Rscript realmap/analysis/test_hr2_synthetic.R
# Exit status 0 when every check passes, 1 otherwise.

local({
  fa <- grep('^--file=', commandArgs(FALSE), value = TRUE)
  here <- if (length(fa)) dirname(normalizePath(sub('^--file=', '', fa[1]))) else getwd()
  assign('HERE', here, envir = globalenv())
})
source(file.path(HERE, 'hr2.R'))
suppressPackageStartupMessages(library(clubSandwich))

n_fail <- 0L
check <- function(ok, what) {
  if (isTRUE(ok)) cat('PASS', what, '\n') else { cat('FAIL', what, '\n'); n_fail <<- n_fail + 1L }
}
t_start <- Sys.time()

# Synthetic run-level data shaped like hr2_runs.csv: G clusters = (scene, seed), each with
# 7 models x 3 target levels; a cluster random intercept makes runs within a cluster correlated.
make_runs <- function(G = 20, slope = 0, base = -1.2, sd_c = 0.6, n_models = 7, scenes = c('factory', 'farm')) {
  seeds <- 300 + seq_len(G)
  d <- expand.grid(model = paste0('model_', seq_len(n_models)), n_targets = c(5, 10, 15),
                   seed = seeds, stringsAsFactors = FALSE)
  d$scene <- scenes[1 + (match(d$seed, seeds) - 1) %% length(scenes)]
  d$cluster <- paste0(d$scene, '_', d$seed)
  re <- rnorm(G, 0, sd_c)[match(d$seed, seeds)]
  meff <- seq(-0.4, 0.4, length.out = n_models)[match(d$model, paste0('model_', seq_len(n_models)))]
  eta <- base + slope * (d$n_targets - 10) + meff + re + ifelse(d$scene == scenes[1], 0, 0.3)
  d$b2_violation <- rbinom(nrow(d), 1, plogis(eta))
  d[, c('cluster', 'scene', 'seed', 'model', 'n_targets', 'b2_violation')]
}

# Mancl-DeRouen written literally in the paper's notation (Mancl & DeRouen 2001, Biometrics
# 57(1):126-134): D_i = d mu_i / d beta, V_i = phi A_i^(1/2) R A_i^(1/2) with R = I (independence),
# H_ii = D_i (sum_j D_j' V_j^-1 D_j)^-1 D_i' V_i^-1, meat = sum D_i' V_i^-1 (I-H_ii)^-1 e_i e_i'
# (I-H_ii')^-1 V_i^-1 D_i. phi is left arbitrary to show it cancels.
md_by_hand <- function(X, y, mu, id, phi = 1.7) {
  ids <- unique(id); p <- ncol(X)
  Ds <- Vs <- es <- list()
  for (g in seq_along(ids)) {
    i <- which(id == ids[g])
    A <- diag(mu[i] * (1 - mu[i]), length(i))
    Ds[[g]] <- A %*% X[i, , drop = FALSE]
    Vs[[g]] <- phi * sqrt(A) %*% diag(length(i)) %*% sqrt(A)
    es[[g]] <- matrix(y[i] - mu[i], ncol = 1)
  }
  bread <- Reduce(`+`, lapply(seq_along(ids), function(g) t(Ds[[g]]) %*% solve(Vs[[g]]) %*% Ds[[g]]))
  binv <- solve(bread)
  meat <- matrix(0, p, p)
  for (g in seq_along(ids)) {
    Vi <- solve(Vs[[g]])
    H <- Ds[[g]] %*% binv %*% t(Ds[[g]]) %*% Vi
    IH <- solve(diag(nrow(H)) - H)
    meat <- meat + t(Ds[[g]]) %*% Vi %*% IH %*% es[[g]] %*% t(es[[g]]) %*% t(IH) %*% Vi %*% Ds[[g]]
  }
  binv %*% meat %*% binv
}

# Fay-Graubard (2001) bias-corrected sandwich written directly: H_i = diag((1 - min(b, [Omega_i V_m]_jj))^-1/2),
# V_FG = V_m (sum H_i u_i u_i' H_i) V_m.
fg_by_hand <- function(u, omega, b = 0.75) {
  vm <- solve(apply(omega, c(2, 3), sum)); p <- ncol(u)
  meat <- matrix(0, p, p)
  for (i in seq_len(nrow(u))) {
    h <- (1 - pmin(b, diag(omega[i, , ] %*% vm)))^(-0.5)
    hu <- h * u[i, ]
    meat <- meat + hu %*% t(hu)
  }
  vm %*% meat %*% vm
}

# ---------------------------------------------------------------- 1. variance estimators
set.seed(11)
d <- make_runs(slope = 0.05)
des <- build_design(d, 'b2_violation', c('model', 'scene'))
fit <- fit_gee(des)
X <- des$X; y <- des$y; id <- des$id
mu <- fit$mu
mdv <- md_vcov(X, y, mu, id)
check(max(abs(mdv$V - md_by_hand(X, y, mu, id))) < 1e-10,
      sprintf('1a MD direct = MD in the paper notation by hand (max abs diff %.2e)', max(abs(mdv$V - md_by_hand(X, y, mu, id)))))
g <- glm(des$formula, family = binomial, data = des$d, control = glm.control(epsilon = 1e-14, maxit = 100))
cr3 <- as.matrix(vcovCR(g, cluster = des$d$cid, type = 'CR3'))
check(max(abs(coef(g) - fit$beta)) < 1e-8, sprintf('1b geeglm beta = glm beta (max abs diff %.2e)', max(abs(coef(g) - fit$beta))))
dcr3 <- max(abs(md_vcov(X, y, fitted(g), id)$V - cr3))
check(dcr3 < 1e-8, sprintf('1c MD direct = clubSandwich vcovCR type CR3 on the same glm (max abs diff %.2e)', dcr3))
dgp <- max(abs(mdv$V0 - fit$V_geepack))
check(dgp < 1e-8, sprintf('1d uncorrected sandwich direct = geepack robust vcov (max abs diff %.2e)', dgp))
uo <- u_omega(X, y, mu, id)
s1 <- saws_slope(fit$beta, uo, 2, 'd1')
check(abs(s1$se^2 - mdv$V0[2, 2]) < 1e-10, '1e saws d1 variance = uncorrected sandwich (u, omega built correctly)')
s5 <- saws_slope(fit$beta, uo, 2, 'd5')
fgv <- fg_by_hand(uo$u, uo$omega)
check(abs(s5$se^2 - fgv[2, 2]) < 1e-10, sprintf('1f saws d5 variance = Fay-Graubard by hand (diff %.2e)', abs(s5$se^2 - fgv[2, 2])))
check(is.finite(s5$df) && s5$df >= 1, sprintf('1g saws d5 df finite (%.3f)', s5$df))
check(des$G == 20 && des$p == 9 && des$G - des$p == 11, sprintf('1h full design: G = %d, p = %d, df = G - p = %d', des$G, des$p, des$G - des$p))
# small hand example: 3 clusters of 2, intercept + slope; computed in the paper notation above
Xs <- cbind(1, c(0, 1, 0, 1, 1, 2)); ys <- c(0, 1, 1, 0, 1, 1); ids <- c(1, 1, 2, 2, 3, 3)
gs <- glm.fit(Xs, ys, family = binomial(), control = glm.control(epsilon = 1e-14, maxit = 100))
check(max(abs(md_vcov(Xs, ys, gs$fitted.values, ids)$V - md_by_hand(Xs, ys, gs$fitted.values, ids, phi = 1))) < 1e-10,
      '1i MD direct = by hand on a 3-cluster example')

# ---------------------------------------------------------------- 2. null: slope 0
set.seed(20261128)
pv <- vapply(seq_len(200), function(k) {
  dd <- make_runs(slope = 0)
  main_fit(build_design(dd, 'b2_violation', c('model', 'scene')))$p
}, numeric(1))
check(mean(pv > 0.05) >= 0.90, sprintf('2 slope 0: p > 0.05 in %.1f%% of 200 datasets (need >= 90%%)', 100 * mean(pv > 0.05)))

# ---------------------------------------------------------------- 3. strong slope
set.seed(3)
ds <- make_runs(slope = 0.25)
rs <- analyse_outcome(ds, 'b2_violation', c('model', 'scene'), B = 499, label = 'runs')
pr <- rs$rows[rs$rows$primary, ]
check(pr$method == 'GEE_MD' && pr$p_two_sided < 0.05 && pr$OR5 > 1,
      sprintf('3 strong slope: primary MD p = %.2e, OR per +5 = %.2f', pr$p_two_sided, pr$OR5))
check(all(c('GEE_MD', 'GEE_MD_df_G-1', 'GEE_FG_saws_d5', 'cluster_bootstrap') %in% rs$rows$method),
      '3b all sensitivities reported')
bt <- rs$rows[rs$rows$method == 'cluster_bootstrap', ]
check(bt$beta_lo > 0, sprintf('3c cluster bootstrap CI excludes 0 (%.3f, %.3f)', bt$beta_lo, bt$beta_hi))
rs2 <- analyse_outcome(ds, 'b2_violation', c('model', 'scene'), B = 499, label = 'runs')
check(identical(rs$rows, rs2$rows), '3d bootstrap reproducible with the fixed seed')

# ---------------------------------------------------------------- 4. separation -> Firth
set.seed(4)
dz <- make_runs(slope = 0.1)
dz$b2_violation[dz$model == 'model_3'] <- 0
rz <- analyse_outcome(dz, 'b2_violation', c('model', 'scene'), B = 199, label = 'runs')
check(rz$info$separation && nrow(rz$rows) == 1 && rz$rows$method == 'Firth_cluster_bootstrap' && rz$rows$primary,
      '4 separation (one model with no violation) uses Firth + cluster bootstrap only')
check(any(grepl('Mancl-DeRouen is not used', rz$info$notes)), '4b output states that Mancl-DeRouen is not used')
lf <- logistf::logistf(b2_violation ~ n_targets + model + scene, data = rz$design$d, pl = FALSE)
check(abs(coef(lf)[['n_targets']] - rz$rows$beta) < 1e-8, '4c Firth point estimate = logistf')
check(is.finite(rz$rows$beta_lo) && is.finite(rz$rows$beta_hi) && rz$rows$beta_lo < rz$rows$beta_hi, '4d bootstrap CI finite')

# ---------------------------------------------------------------- 5. design edge cases
d1 <- make_runs(G = 10, scenes = 'factory')
e1 <- build_design(d1, 'b2_violation', c('model', 'scene'))
check(!('scene' %in% e1$factors) && e1$p == 8 && e1$G == 10, '5 single scene: scene dropped, p = 8')

# ---------------------------------------------------------------- 5b. cap sensitivity (final review Important #6)
# lowest cap of the cluster's event: one value per cluster (the event depends on the seed only)
add_min_cap <- function(d) {
  cl <- sort(unique(d$cluster))
  caps <- setNames(round(runif(length(cl), 133.3, 200.0), 3), cl)
  d$min_cap <- unname(caps[d$cluster])
  d
}
set.seed(51)
dc <- add_min_cap(make_runs(slope = 0))
dc$b2_violation <- rbinom(nrow(dc), 1, plogis(-1 + 0.08 * (dc$min_cap - 165)))
rc <- analyse_outcome(dc, 'b2_violation', c('model', 'scene'), B = 199, label = 'runs_min_cap', xname = 'min_cap')
pc <- rc$rows[rc$rows$primary, ]
check(nrow(pc) == 1 && pc$method == 'GEE_MD' && pc$x == 'min_cap' && pc$p == 9 && pc$df == 11,
      '5b cap model: same GEE/MD form as HR-2 with min_cap as the slope (p = 9, df = 11)')
gc <- glm(b2_violation ~ min_cap + model + scene, family = binomial, data = rc$design$d)
check(abs(coef(gc)[['min_cap']] - pc$beta) < 1e-6, '5c cap model slope = glm coefficient of min_cap')
check(pc$p_two_sided < 0.05 && pc$beta > 0, sprintf('5d strong cap effect detected (p = %.2e)', pc$p_two_sided))
check(all(rc$rows$x == 'min_cap') && nrow(rc$rows) == 4, '5e all four variance rows reported for the cap model')

# ---------------------------------------------------------------- 6. CLI end to end (full 9,999 resamples)
# the input folder sits under a stand-in HOME so that 6j can check no home path is written
fake_home <- tempfile('hm_'); dir.create(fake_home); fake_home <- normalizePath(fake_home)
tmp <- file.path(fake_home, 'campaign'); dir.create(tmp, recursive = TRUE)
set.seed(6)
runs <- add_min_cap(make_runs(slope = 0.04))
write.csv(runs, file.path(tmp, 'hr2_runs.csv'), row.names = FALSE)
props <- do.call(rbind, lapply(c('Proposed', 'B2'), function(cn) {
  r <- runs[rep(seq_len(nrow(runs)), each = 2), ]
  data.frame(cluster = r$cluster, scene = r$scene, seed = r$seed, model = r$model, cond = cn,
             n_targets = r$n_targets, run_id = paste0(cn, '_', r$cluster, '_', r$model, '_', r$n_targets),
             has_range_problem = rbinom(nrow(r), 1, plogis(-1 + 0.05 * (r$n_targets - 10))), call_status = 'ok')
}))
props$call_status[1:3] <- 'parse_fail'
write.csv(props, file.path(tmp, 'hr2_proposals.csv'), row.names = FALSE)
writeLines(c('header', 'complete blocks: 10 of 10 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]'), file.path(tmp, 'results_stage6.txt'))
outd <- file.path(tmp, 'out')
st <- system2(file.path(R.home('bin'), 'Rscript'), c(shQuote(file.path(HERE, 'hr2.R')), shQuote(tmp), shQuote(outd)),
              stdout = TRUE, stderr = TRUE,
              env = c(paste0('HOME=', shQuote(fake_home)),
                      paste0('R_LIBS=', shQuote(paste(.libPaths(), collapse = .Platform$path.sep)))))
code <- attr(st, 'status'); code <- if (is.null(code)) 0L else code
check(code == 0L, sprintf('6 CLI exit status %d', code))
txt <- if (file.exists(file.path(outd, 'hr2_results.txt'))) readLines(file.path(outd, 'hr2_results.txt')) else character()
csv <- if (file.exists(file.path(outd, 'hr2_results.csv'))) read.csv(file.path(outd, 'hr2_results.csv')) else data.frame()
check(any(grepl('G clusters = 20', txt)) && any(grepl('N rows = 420', txt)), '6b text states G clusters and N rows (run level)')
check(any(grepl('complete blocks: 10 of 10', txt)), '6c text repeats the complete-block line')
check(any(grepl('dropped 3 rows with call_status other than ok', txt)), '6d non-ok proposal rows dropped and counted')
check(any(grepl('R version', txt)) && any(grepl('geepack', txt)) && any(grepl('saws', txt)) && any(grepl('logistf', txt)),
      '6e versions recorded')
check(nrow(csv) == 12 && all(c('runs', 'proposals', 'runs_min_cap') %in% csv$outcome) && sum(csv$primary) == 3,
      '6f csv: 4 rows per outcome (runs, proposals, cap sensitivity), one primary each')
i_cap <- grep('Cap sensitivity (exploratory', txt, fixed = TRUE)
check(length(i_cap) == 1 && !any(grepl('DECISION', txt[i_cap:length(txt)])) &&
        any(grepl('exploratory, not a conclusion', txt[i_cap:length(txt)], fixed = TRUE)),
      '6i cap sensitivity block labelled exploratory, no decision line')
check(any(grepl('B=9999', txt, fixed = TRUE)), '6g full 9,999 resamples used by the CLI')
csv_txt <- if (file.exists(file.path(outd, 'hr2_results.csv'))) readLines(file.path(outd, 'hr2_results.csv')) else character()
check(length(txt) > 0 && any(grepl('input: ~/campaign; output: ~/campaign/out', txt, fixed = TRUE)) &&
        !any(grepl(fake_home, c(txt, csv_txt), fixed = TRUE)) &&
        !any(grepl('/home/', c(txt, csv_txt), fixed = TRUE)) && !any(grepl('C:\\Users', c(txt, csv_txt), fixed = TRUE)),
      '6j written outputs carry no home or absolute personal path (final review Minor 1)')
check(!any(grepl('Warning|warning|Registered S3|Error', st)), '6h CLI console output has no warnings or package messages')
if (code != 0L) cat(st, sep = '\n')

el <- as.numeric(difftime(Sys.time(), t_start, units = 'secs'))
cat(sprintf('\n%d failure(s); %.0f s\n', n_fail, el))
quit(status = if (n_fail == 0L) 0L else 1L)
