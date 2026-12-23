# HR-2 (secondary): does the B2 run-level violation rate change with the number of targets
# (5, 10, 15), and does the proposal-level range-problem rate change likewise?
# Design doc realmap/docs/2026-11-28-realmap-experiment-design.md sections 2, 5 "HR-2", 6, 16.
#
# Usage:  Rscript hr2.R <input_dir> [<out_dir>]
#   <input_dir> holds hr2_runs.csv and hr2_proposals.csv written by stage6_analysis.py
#   (and results_stage6.txt, whose complete-block line is repeated). Output: hr2_results.txt and
#   hr2_results.csv in <out_dir> (default <input_dir>).
#
# Model: logistic GEE, independence working correlation (geepack::geeglm, id = cluster =
# (scene, seed)), y ~ n_targets (numeric) + model + scene [+ cond for proposals].
# Primary variance: Mancl-DeRouen (2001) bias-corrected sandwich, implemented directly below
# (saws has no Mancl-DeRouen estimator; clubSandwich CR3 on the same glm is printed as a
# cross-check). Wald t with df = G - p; sensitivity df = G - 1; Fay-Graubard (2001) via
# saws method d5 (bias correction bound 0.75, df dtildeH); cluster bootstrap percentile CI
# (9,999 resamples of clusters, set.seed(20261128)). If a factor level has all-0 or all-1
# outcomes: Firth logistic (logistf) point estimate + cluster bootstrap of Firth refits only.
# The run-level model decides (section 6); the proposal-level model is interpretive only.
# Cap sensitivity (section 2, exploratory, not a conclusion): the same run-level model with the
# lowest cap among the capped drones (min_cap, from plan.json) in place of n_targets; OR per +5 m.

suppressPackageStartupMessages({
  library(geepack)
  library(logistf)
  library(saws)
})

BOOT_B <- 9999L
BOOT_SEED <- 20261128L
STEP <- 5            # OR per +5 targets
ALPHA <- 0.05
FG_BOUND <- 0.75     # Fay & Graubard (2001) b

# ------------------------------------------------------------------ design
build_design <- function(d, yname, factors, xname = 'n_targets') {
  d <- d[!is.na(d[[yname]]) & !is.na(d[[xname]]) & !is.na(d$cluster), , drop = FALSE]
  d <- d[order(as.character(d$cluster)), , drop = FALSE]
  d$cid <- as.integer(factor(as.character(d$cluster)))
  d[[xname]] <- as.numeric(d[[xname]])
  d[[yname]] <- as.integer(d[[yname]])
  used <- character(); dropped <- character()
  for (f in factors) {
    lv <- if (f == 'cond') intersect(c('B2', 'Proposed'), unique(d[[f]])) else sort(unique(as.character(d[[f]])))
    if (f == 'cond') lv <- c(lv, sort(setdiff(unique(as.character(d[[f]])), lv)))
    d[[f]] <- factor(as.character(d[[f]]), levels = lv)
    if (nlevels(d[[f]]) >= 2) used <- c(used, f) else dropped <- c(dropped, f)
  }
  fml <- as.formula(paste(yname, '~', paste(c(xname, used), collapse = ' + ')))
  X <- model.matrix(fml, d)
  list(d = d, yname = yname, xname = xname, formula = fml, factors = used, dropped = dropped, X = X, y = d[[yname]],
       id = d$cid, N = nrow(d), G = length(unique(d$cid)), p = ncol(X), j = which(colnames(X) == xname),
       n_levels = length(unique(d[[xname]])))
}

# factor levels (and the whole outcome) with all-0 or all-1 outcomes
separation <- function(des) {
  out <- character()
  y <- des$y
  if (length(unique(y)) < 2) out <- c(out, sprintf('all outcomes = %d', y[1]))
  for (f in des$factors) {
    for (lv in levels(des$d[[f]])) {
      yy <- y[des$d[[f]] == lv]
      if (length(yy) && (all(yy == 0) || all(yy == 1))) out <- c(out, sprintf('%s = %s: all %d (%d rows)', f, lv, yy[1], length(yy)))
    }
  }
  out
}

# ------------------------------------------------------------------ fit
fit_gee <- function(des) {
  fit <- geeglm(des$formula, family = binomial('logit'), data = des$d, id = cid, corstr = 'independence',
                scale.fix = TRUE, control = geese.control(epsilon = 1e-12, maxit = 200))
  beta <- coef(fit)
  stopifnot(identical(names(beta), colnames(des$X)))
  mu <- as.vector(plogis(des$X %*% beta))
  list(fit = fit, beta = beta, mu = mu, V_geepack = unname(as.matrix(vcov(fit))),
       converged = isTRUE(fit$geese$error == 0))
}

# Mancl & DeRouen (2001), Biometrics 57(1):126-134, logistic link, independence working
# correlation: D_i = W_i X_i, V_i = phi W_i, so D_i' V_i^-1 = X_i' / phi and
# H_ii = D_i M^-1 D_i' V_i^-1 = W_i X_i M0^-1 X_i' with M0 = X' W X (phi cancels throughout).
# V_MD = M0^-1 [sum_i X_i' (I - H_ii)^-1 e_i e_i' (I - H_ii)'^-1 X_i] M0^-1.
# V0 is the uncorrected sandwich (same with H_ii = 0).
md_vcov <- function(X, y, mu, id) {
  w <- mu * (1 - mu); e <- y - mu
  Minv <- solve(crossprod(X, w * X))
  p <- ncol(X); meat <- meat0 <- matrix(0, p, p)
  maxlev <- 0
  for (g in unique(id)) {
    i <- which(id == g)
    Xi <- X[i, , drop = FALSE]
    H <- (w[i] * Xi) %*% Minv %*% t(Xi)
    maxlev <- max(maxlev, max(Re(eigen(H, only.values = TRUE)$values)))
    ui <- crossprod(Xi, solve(diag(length(i)) - H, e[i]))
    u0 <- crossprod(Xi, e[i])
    meat <- meat + ui %*% t(ui)
    meat0 <- meat0 + u0 %*% t(u0)
  }
  list(V = Minv %*% meat %*% Minv, V0 = Minv %*% meat0 %*% Minv, max_leverage = maxlev)
}

# saws input: u[i, ] = cluster score X_i'(y_i - mu_i), omega[i, , ] = X_i' W_i X_i (phi = 1)
u_omega <- function(X, y, mu, id) {
  ids <- unique(id); p <- ncol(X)
  u <- matrix(NA_real_, length(ids), p); om <- array(NA_real_, c(length(ids), p, p))
  w <- mu * (1 - mu)
  for (k in seq_along(ids)) {
    i <- which(id == ids[k]); Xi <- X[i, , drop = FALSE]
    u[k, ] <- crossprod(Xi, y[i] - mu[i])
    om[k, , ] <- crossprod(Xi, w[i] * Xi)
  }
  list(u = u, omega = om)
}

saws_slope <- function(beta, uo, j, method) {
  tm <- matrix(0, 1, length(beta)); tm[1, j] <- 1
  r <- withCallingHandlers(
    saws(list(coefficients = unname(beta), u = uo$u, omega = uo$omega), test = tm, method = method, bound = FG_BOUND),
    warning = function(w) if (grepl('test not identity', conditionMessage(w))) invokeRestart('muffleWarning'))
  list(se = as.numeric(r$se), df = as.numeric(r$df), t = as.numeric(r$t.val), p = as.numeric(r$p.value),
       lo = r$conf.int[1, 1], hi = r$conf.int[1, 2])
}

wald_t <- function(b, se, df) {
  if (!is.finite(df) || df < 1) return(list(p = NA_real_, lo = NA_real_, hi = NA_real_))
  q <- qt(1 - ALPHA / 2, df)
  list(p = 2 * pt(-abs(b / se), df), lo = b - q * se, hi = b + q * se)
}

# primary fit only (used by the simulation test)
main_fit <- function(des) {
  f <- fit_gee(des)
  v <- md_vcov(des$X, des$y, f$mu, des$id)
  b <- f$beta[[des$j]]; se <- sqrt(v$V[des$j, des$j]); df <- des$G - des$p
  w <- wald_t(b, se, df)
  list(beta = b, se = se, df = df, p = w$p, lo = w$lo, hi = w$hi, fit = f, md = v)
}

# ------------------------------------------------------------------ cluster bootstrap
firth_coef <- function(X, y) {
  dd <- list(y = y, X = X)
  r <- logistf(y ~ 0 + X, data = dd, pl = FALSE)
  coef(r)
}

boot_slope <- function(des, B, seed, firth = FALSE) {
  set.seed(seed)
  ids <- sort(unique(des$id)); G <- length(ids)
  rows_of <- split(seq_along(des$id), factor(des$id, levels = ids))
  j <- des$j; out <- rep(NA_real_, B); nonconv <- 0L; failed <- 0L
  for (b in seq_len(B)) {
    s <- sample.int(G, G, replace = TRUE)
    rows <- unlist(rows_of[s], use.names = FALSE)
    Xb <- des$X[rows, , drop = FALSE]; yb <- des$y[rows]
    if (firth) {
      cf <- tryCatch(suppressWarnings(firth_coef(Xb, yb)), error = function(e) NULL)
      if (is.null(cf) || !is.finite(cf[j])) { failed <- failed + 1L; next }
      out[b] <- cf[j]
    } else {
      g <- tryCatch(suppressWarnings(glm.fit(Xb, yb, family = binomial(), control = glm.control(epsilon = 1e-10, maxit = 100))),
                    error = function(e) NULL)
      if (is.null(g) || !is.finite(g$coefficients[j])) { failed <- failed + 1L; next }
      if (!g$converged) nonconv <- nonconv + 1L
      out[b] <- g$coefficients[j]
    }
  }
  ok <- out[is.finite(out)]
  nb <- length(ok)
  q <- if (nb) quantile(ok, c(ALPHA / 2, 1 - ALPHA / 2), type = 6, names = FALSE) else c(NA, NA)
  pb <- if (nb) min(1, 2 * min((1 + sum(ok <= 0)) / (nb + 1), (1 + sum(ok >= 0)) / (nb + 1))) else NA_real_
  list(lo = q[1], hi = q[2], p = pb, B = B, n_ok = nb, failed = failed, nonconv = nonconv, se = if (nb > 1) sd(ok) else NA_real_)
}

# ------------------------------------------------------------------ one outcome
result_row <- function(label, method, variance, des, df, b, se, lo, hi, p, primary) {
  data.frame(outcome = label, x = des$xname, method = method, variance = variance, N = des$N, G = des$G, p = des$p, df = df,
             beta = b, se = se, t = if (is.finite(se) && se > 0) b / se else NA_real_, beta_lo = lo, beta_hi = hi,
             OR5 = exp(STEP * b), OR5_lo = exp(STEP * lo), OR5_hi = exp(STEP * hi), p_two_sided = p,
             primary = primary, stringsAsFactors = FALSE)
}

analyse_outcome <- function(d, yname, factors, B = BOOT_B, seed = BOOT_SEED, label = yname, xname = 'n_targets') {
  des <- build_design(d, yname, factors, xname)
  notes <- character(); info <- list(separation = FALSE)
  if (length(des$dropped)) notes <- c(notes, sprintf('factor(s) with one level dropped from the model: %s', paste(des$dropped, collapse = ', ')))
  if (des$n_levels < 2 || des$N == 0) {
    notes <- c(notes, sprintf('%s has fewer than two levels: slope not estimable', des$xname))
    return(list(rows = result_row(label, 'not_estimable', 'none', des, NA, NA, NA, NA, NA, NA, TRUE)[0, ],
                info = c(info, list(notes = notes)), design = des))
  }
  sep <- separation(des)
  if (length(sep)) {
    info$separation <- TRUE
    notes <- c(notes, sprintf('separation: %s', paste(sep, collapse = '; ')),
               'Firth logistic regression (logistf, no clustering) gives the point estimate; the 95% CI and p come from the cluster bootstrap of Firth refits; Mancl-DeRouen is not used (and neither Fay-Graubard), because the GEE estimate is not finite under separation')
    lf <- logistf(des$formula, data = des$d, pl = FALSE)
    b <- coef(lf)[[des$xname]]
    bt <- boot_slope(des, B, seed, firth = TRUE)
    notes <- c(notes, sprintf('cluster bootstrap (Firth refits): B=%d, set.seed(%d), %d usable resamples, %d failed fits',
                              bt$B, seed, bt$n_ok, bt$failed),
               'bootstrap p = 2 x min share of resampled slopes on either side of 0 ((1 + count)/(B_ok + 1)); p < 0.05 matches the 95% percentile CI excluding 0 up to the discreteness of the resamples')
    rows <- result_row(label, 'Firth_cluster_bootstrap', 'cluster bootstrap percentile (Firth refits)', des, NA,
                       b, bt$se, bt$lo, bt$hi, bt$p, TRUE)
    return(list(rows = rows, info = c(info, list(notes = notes, boot = bt)), design = des))
  }
  mf <- main_fit(des)
  f <- mf$fit
  if (!f$converged) notes <- c(notes, 'WARNING: geeglm reported a convergence problem')
  b <- f$beta; j <- des$j
  dfm <- des$G - des$p
  if (dfm < 1) notes <- c(notes, sprintf('WARNING: df = G - p = %d < 1, primary t test not available', dfm))
  # cross-check of the direct Mancl-DeRouen against clubSandwich CR3 when that package is present
  if (suppressMessages(requireNamespace('clubSandwich', quietly = TRUE))) {
    g <- glm(des$formula, family = binomial, data = des$d, control = glm.control(epsilon = 1e-14, maxit = 100))
    cr3 <- as.matrix(clubSandwich::vcovCR(g, cluster = des$d$cid, type = 'CR3'))
    vg <- md_vcov(des$X, des$y, fitted(g), des$id)$V
    info$cr3_diff <- max(abs(vg - cr3))
    info$glm_diff <- max(abs(coef(g) - b))
    notes <- c(notes, sprintf('check: direct Mancl-DeRouen vs clubSandwich vcovCR(type = "CR3") on the same glm, max abs diff %.2e; geeglm vs glm coefficients max abs diff %.2e',
                              info$cr3_diff, info$glm_diff))
  }
  notes <- c(notes, sprintf('largest eigenvalue of a cluster leverage block H_ii = %.3f', mf$md$max_leverage))
  w1 <- wald_t(b[[j]], mf$se, des$G - 1)
  uo <- u_omega(des$X, des$y, f$mu, des$id)
  fg <- saws_slope(b, uo, j, 'd5')
  bt <- boot_slope(des, B, seed, firth = FALSE)
  notes <- c(notes, sprintf('cluster bootstrap (glm refits): B=%d, set.seed(%d), %d usable resamples, %d failed fits, %d not converged (kept)',
                            bt$B, seed, bt$n_ok, bt$failed, bt$nonconv),
             'bootstrap p = 2 x min share of resampled slopes on either side of 0 ((1 + count)/(B_ok + 1)); bootstrap row: beta is the GEE estimate, se is the SD of the resampled slopes')
  rows <- rbind(
    result_row(label, 'GEE_MD', 'Mancl-DeRouen (direct), t df = G - p', des, dfm, b[[j]], mf$se, mf$lo, mf$hi, mf$p, TRUE),
    result_row(label, 'GEE_MD_df_G-1', 'Mancl-DeRouen (direct), t df = G - 1', des, des$G - 1, b[[j]], mf$se, w1$lo, w1$hi, w1$p, FALSE),
    result_row(label, 'GEE_FG_saws_d5', sprintf('Fay-Graubard (saws d5, b = %.2f), df dtildeH', FG_BOUND), des, fg$df, b[[j]], fg$se, fg$lo, fg$hi, fg$p, FALSE),
    result_row(label, 'cluster_bootstrap', 'cluster bootstrap percentile (glm refits)', des, NA, b[[j]], bt$se, bt$lo, bt$hi, bt$p, FALSE))
  list(rows = rows, info = c(info, list(notes = notes, boot = bt)), design = des)
}

# ------------------------------------------------------------------ report
rate_table <- function(d, yname, by) {
  a <- aggregate(d[[yname]], by = d[by], FUN = function(v) c(k = sum(v), n = length(v)))
  m <- a$x; a$x <- NULL
  a$events <- m[, 'k']; a$rows <- m[, 'n']; a$rate <- round(m[, 'k'] / m[, 'n'], 3)
  a
}

fmt <- function(x, d = 4) ifelse(is.na(x), 'NA', trimws(formatC(x, digits = d, format = 'g')))

describe <- function(res, say) {
  des <- res$design
  say(sprintf('N rows = %d; G clusters = %d; p coefficients = %d (%s); df = G - p = %d; df sensitivity = G - 1 = %d',
              des$N, des$G, des$p, paste(colnames(des$X), collapse = ', '), des$G - des$p, des$G - 1))
  if (des$G != 20 || des$p - length(grep('^cond', colnames(des$X))) != 9)
    say('  note: the design doc expects G = 20 and 9 coefficients (intercept, slope, scene 1, model 6) at full data')
  say(sprintf('model: %s, logistic, GEE independence, id = cluster (scene, seed)', deparse(des$formula)))
  for (n in res$info$notes) say(paste0('  ', n))
  unit <- if (des$xname == 'n_targets') c('target', 'targets') else c(sprintf('m of %s', des$xname), sprintf('m of %s', des$xname))
  if (nrow(res$rows)) {
    for (k in seq_len(nrow(res$rows))) {
      r <- res$rows[k, ]
      say(sprintf('  [%s]%s variance = %s', r$method, if (r$primary) ' PRIMARY' else '', r$variance))
      say(sprintf('     beta (per %s) = %s; SE = %s; t = %s; df = %s; OR per +%d %s = %s (95%% CI %s to %s); beta 95%% CI %s to %s; two-sided p = %s',
                  unit[1], fmt(r$beta), fmt(r$se), fmt(r$t), fmt(r$df), STEP, unit[2], fmt(r$OR5), fmt(r$OR5_lo), fmt(r$OR5_hi),
                  fmt(r$beta_lo), fmt(r$beta_hi), fmt(r$p_two_sided)))
    }
  }
}

versions <- function() {
  pk <- c('geepack', 'logistf', 'saws', 'gee', 'clubSandwich')
  v <- vapply(pk, function(p) tryCatch(as.character(packageVersion(p)), error = function(e) 'not installed'), '')
  c(R.version.string, paste(sprintf('%s %s', pk, v), collapse = '; '))
}

# Path string written to a deposited output: relative to root (the repository) when inside it,
# else with the home directory replaced by '~', else unchanged (final review Minor 1).
public_path <- function(p, root = NULL, home = path.expand('~')) {
  np <- normalizePath(p, winslash = '/', mustWork = FALSE)
  inside <- function(r) {
    r <- sub('/+$', '', normalizePath(r, winslash = '/', mustWork = FALSE))
    if (nzchar(r) && (np == r || startsWith(np, paste0(r, '/')))) substring(np, nchar(r) + 2) else NA_character_
  }
  if (!is.null(root)) { rel <- inside(root); if (!is.na(rel)) return(if (nzchar(rel)) rel else '.') }
  rel <- inside(home)
  if (!is.na(rel)) return(if (nzchar(rel)) paste0('~/', rel) else '~')
  np
}

repo_root <- function() {
  fa <- grep('^--file=', commandArgs(FALSE), value = TRUE)
  if (length(fa)) normalizePath(file.path(dirname(sub('^--file=', '', fa[1])), '..', '..'), winslash = '/', mustWork = FALSE) else NULL
}

main <- function(args = commandArgs(trailingOnly = TRUE)) {
  if (length(args) < 1 || length(args) > 2) {
    cat('usage: Rscript hr2.R <input_dir> [<out_dir>]\n'); quit(status = 2)
  }
  ind <- path.expand(args[1]); outd <- if (length(args) == 2) path.expand(args[2]) else ind
  dir.create(outd, showWarnings = FALSE, recursive = TRUE)
  lines <- character()
  say <- function(...) { s <- paste0(...); cat(s, '\n', sep = ''); lines <<- c(lines, s) }
  fr <- file.path(ind, 'hr2_runs.csv'); fp <- file.path(ind, 'hr2_proposals.csv')
  for (f in c(fr, fp)) if (!file.exists(f)) { cat('ERROR: ', f, ' not found\n', sep = ''); quit(status = 2) }

  say('HR-2 (secondary), design doc 2026-11-28-realmap-experiment-design.md sections 5 and 6')
  for (v in versions()) say('software: ', v)
  say('Mancl-DeRouen: direct matrix implementation in hr2.R (primary); saws 0.9.7.0 has no Mancl-DeRouen estimator (its d4/d5 are the Fay-Graubard correction); clubSandwich CR3 on the same glm is reported as a cross-check')
  root <- repo_root()
  say(sprintf('input: %s; output: %s', public_path(ind, root), public_path(outd, root)))
  rs6 <- file.path(ind, 'results_stage6.txt')
  if (file.exists(rs6)) {
    cb <- grep('^complete blocks:', readLines(rs6, warn = FALSE), value = TRUE)
    say('from results_stage6.txt: ', if (length(cb)) cb[1] else 'no complete-block line found')
  } else say('results_stage6.txt not found in the input folder: complete-block count not shown')

  runs <- read.csv(fr, stringsAsFactors = FALSE)
  props <- read.csv(fp, stringsAsFactors = FALSE)
  nonok <- sum(props$call_status != 'ok' | is.na(props$call_status))
  props <- props[!is.na(props$call_status) & props$call_status == 'ok', , drop = FALSE]
  na_r <- sum(is.na(runs$b2_violation)); na_p <- sum(is.na(props$has_range_problem))

  say('\n== Run level (decision): b2_violation of usable B2 first attempts ==')
  say(sprintf('hr2_runs.csv rows read = %d (missing outcome dropped: %d)', nrow(runs), na_r))
  out <- list()
  if (nrow(runs) - na_r > 0) {
    r1 <- analyse_outcome(runs, 'b2_violation', c('model', 'scene'), label = 'runs')
    describe(r1, say)
    say('  violation rate by n_targets:')
    for (l in capture.output(print(rate_table(r1$design$d, 'b2_violation', 'n_targets'), row.names = FALSE))) say('    ', l)
    say('  violation rate by model x n_targets (exploratory, not tested):')
    for (l in capture.output(print(rate_table(r1$design$d, 'b2_violation', c('model', 'n_targets')), row.names = FALSE))) say('    ', l)
    pr <- r1$rows[r1$rows$primary, ]
    if (nrow(pr) && is.finite(pr$p_two_sided)) {
      if (pr$p_two_sided < ALPHA)
        say(sprintf('DECISION (section 6): trend in the B2 run-level violation rate with the number of targets (%s, two-sided p = %s < 0.05; OR per +5 targets = %s, %s)',
                    pr$method, fmt(pr$p_two_sided), fmt(pr$OR5), if (pr$beta > 0) 'rate rises with targets' else 'rate falls with targets'))
      else
        say(sprintf('DECISION (section 6): no evidence of a trend in the B2 run-level violation rate with the number of targets (%s, two-sided p = %s >= 0.05); this does not show that there is no trend',
                    pr$method, fmt(pr$p_two_sided)))
    } else say('DECISION (section 6): not available (primary p not computable)')
    out[['runs']] <- r1$rows
  } else say('no usable rows: run-level model not fitted')

  say('\n== Proposal level (interpretive only, section 6): has_range_problem of ok PROPOSALs in an opportunity snapshot, Proposed and B2 ==')
  say(sprintf('hr2_proposals.csv rows with call_status ok = %d; dropped %d rows with call_status other than ok; missing outcome dropped: %d',
              nrow(props), nonok, na_p))
  if (nrow(props) - na_p > 0) {
    r2 <- analyse_outcome(props, 'has_range_problem', c('model', 'scene', 'cond'), label = 'proposals')
    describe(r2, say)
    say('  range-problem rate by cond x n_targets:')
    for (l in capture.output(print(rate_table(r2$design$d, 'has_range_problem', c('cond', 'n_targets')), row.names = FALSE))) say('    ', l)
    say('  not a decision: read with the run-level result to judge whether a trend comes from more opportunity or from LLM errors')
    out[['proposals']] <- r2$rows
  } else say('no usable rows: proposal-level model not fitted')

  say('\n== Cap sensitivity (exploratory, section 2): b2_violation of usable B2 first attempts against min_cap, the lowest cap among the drones the event caps (plan.json), same model form as the run level ==')
  if (!('min_cap' %in% names(runs))) {
    say('hr2_runs.csv has no min_cap column: cap sensitivity not fitted')
  } else {
    na_c <- sum(is.na(runs$min_cap) & !is.na(runs$b2_violation))
    say(sprintf('rows with an outcome but no min_cap dropped: %d', na_c))
    if (sum(!is.na(runs$b2_violation) & !is.na(runs$min_cap)) > 0) {
      r3 <- analyse_outcome(runs, 'b2_violation', c('model', 'scene'), label = 'runs_min_cap', xname = 'min_cap')
      describe(r3, say)
      say('  violation rate by min_cap (one value per cluster):')
      for (l in capture.output(print(rate_table(r3$design$d, 'b2_violation', 'min_cap'), row.names = FALSE))) say('    ', l)
      say('  exploratory, not a conclusion (section 2): min_cap is the authors\' choice of variable, and it varies between clusters only')
      out[['runs_min_cap']] <- r3$rows
    } else say('no usable rows: cap sensitivity not fitted')
  }

  res <- if (length(out)) do.call(rbind, out) else data.frame()
  write.csv(res, file.path(outd, 'hr2_results.csv'), row.names = FALSE)
  writeLines(lines, file.path(outd, 'hr2_results.txt'))
  cat('wrote ', file.path(outd, 'hr2_results.txt'), ' and hr2_results.csv\n', sep = '')
  invisible(0)
}

if (sys.nframe() == 0L) main()
