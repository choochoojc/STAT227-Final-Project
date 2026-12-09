library(ranger)
library(glmnet)
library(ggplot2)

# Figure 1 replication
set.seed(1101)

n_rep = 100
n = 500
p = 20
theta0 = 0.5
theta_nonorth = theta_orth = theta_dml = se_nonorth = se_orth = se_dml = rep(NA_real_, n_rep)

fit_nuisance = function(X_train, D_train, Y_train, X_test) {
    n_train = length(Y_train)
    inner_fold = sample(rep(1:2, length.out = n_train))
    l_inner = m_inner = rep(NA_real_, n_train)
    for (k in 1:2) {
        train = which(inner_fold != k)
        test = which(inner_fold == k)
        model_l <- ranger(x = X_train[train, ], y = Y_train[train], num.trees = 132, max.depth = 5, mtry = 12,
            min.node.size = 1, num.threads = 1)
        model_m <- ranger(x = X_train[train, ], y = D_train[train], num.trees = 378, max.depth = 3, mtry = 20,
            min.node.size = 6, num.threads = 1)
        l_inner[test] = predict(model_l, data = X_train[test, ])$predictions
        m_inner[test] = predict(model_m, data = X_train[test, ])$predictions
    }
    v = D_train - m_inner
    theta_initial = sum(v * (Y_train - l_inner))/sum(v^2)
    model_m <- ranger(x = X_train, y = D_train, num.trees = 378, max.depth = 3, mtry = 20, min.node.size = 6,
        num.threads = 1)
    model_g <- ranger(x = X_train, y = Y_train - theta_initial * D_train, num.trees = 132, max.depth = 4,
        mtry = 12, min.node.size = 1, num.threads = 1)
    m_hat = predict(model_m, data = X_test)$predictions
    g_hat = predict(model_g, data = X_test)$predictions
    list(m_hat = m_hat, g_hat = g_hat)
}

for (r in 1:n_rep) {
    X <- matrix(rnorm(n * p), nrow = n)
    colnames(X) <- paste0("X", 1:p)
    m0 <- X[, 1] + 0.25 * plogis(X[, 3])
    g0 <- plogis(X[, 1]) + 0.25 * X[, 3]
    D <- m0 + rnorm(n)
    Y <- theta0 * D + g0 + rnorm(n)
    fold <- sample(rep(1:2, each = n/2))
    train <- which(fold == 1)
    test <- which(fold == 2)
    nuisance = fit_nuisance(X[train, ], D[train], Y[train], X[test, ])
    m_hat = nuisance$m_hat
    g_hat = nuisance$g_hat
    theta_nonorth[r] = sum(D[test] * (Y[test] - g_hat))/sum(D[test]^2)
    psi = D[test] * (Y[test] - g_hat - theta_nonorth[r] * D[test])
    se_nonorth[r] = sqrt(mean(psi^2)/(length(test) * mean(D[test]^2)^2))
    v = D[test] - m_hat
    theta_orth[r] = sum(v * (Y[test] - g_hat))/sum(v * D[test])
    psi = v * (Y[test] - g_hat - theta_orth[r] * D[test])
    se_orth[r] = sqrt(mean(psi^2)/(length(test) * mean(v * D[test])^2))
    m_cf = g_cf = rep(NA_real_, n)
    m_cf[test] = m_hat
    g_cf[test] = g_hat
    train <- which(fold == 2)
    test <- which(fold == 1)
    nuisance = fit_nuisance(X[train, ], D[train], Y[train], X[test, ])
    m_cf[test] = nuisance$m_hat
    g_cf[test] = nuisance$g_hat
    v = D - m_cf
    theta_dml[r] = sum(v * (Y - g_cf))/sum(v * D)
    psi = v * (Y - g_cf - theta_dml[r] * D)
    se_dml[r] = sqrt(mean(psi^2)/(n * mean(v * D)^2))
    if (r%%10 == 0)
        cat("Completed", r, "of", n_rep, "\n")
}

methods = c("Non-orthogonal: single split", "Orthogonal: single split", "Orthogonal: cross-fitted")
theta_results = list(theta_nonorth, theta_orth, theta_dml)
se_results = list(se_nonorth, se_orth, se_dml)
summary_results = data.frame()

for (j in 1:3) {
    estimates = theta_results[[j]]
    ses = se_results[[j]]
    coverage = mean(abs(estimates - theta0) <= qnorm(0.975) * ses)
    summary_results = rbind(summary_results, data.frame(method = methods[j], bias = mean(estimates -
        theta0), rmse = sqrt(mean((estimates - theta0)^2)), empirical_sd = sd(estimates), mean_se = mean(ses),
        coverage = coverage, coverage_mcse = sqrt(coverage * (1 - coverage)/n_rep), mean_ci_length = mean(2 *
            qnorm(0.975) * ses)))
}

print(summary_results, digits = 3)

z_nonorth = (theta_nonorth - theta0)/se_nonorth
z_orth = (theta_orth - theta0)/se_orth
z_dml = (theta_dml - theta0)/se_dml
plot_data = data.frame(z = c(z_nonorth, z_orth, z_dml), method = factor(rep(methods, each = n_rep), levels = methods))
figure1 = ggplot(plot_data, aes(x = z)) + geom_histogram(aes(y = after_stat(density)), binwidth = 0.25,
    fill = "steelblue", colour = "white", alpha = 0.6) + stat_function(fun = dnorm, colour = "red", linewidth = 1,
    xlim = c(-10, 10)) + geom_vline(xintercept = 0, linetype = "dashed") + facet_wrap(~method, nrow = 1) +
    coord_cartesian(xlim = c(-10, 10)) + labs(x = "Standardized Estimation Error", y = "Density") + theme_minimal()

figure1

# Exogeneity
set.seed(1101)

n_rep = getOption("simulations.n_rep", 1000L)
n = 500
p = 20
theta0 = 0.5
gammas = c(0, 0.1, 0.25, 0.5, 1)

forest_cf = function(X, y, fold) {
    pred = rep(NA_real_, length(y))
    for (k in sort(unique(fold))) {
        train = which(fold != k)
        test = which(fold == k)
        fit = ranger(x = X[train, , drop = FALSE], y = y[train], num.trees = 300, mtry = min(10, ncol(X)),
            min.node.size = 5, num.threads = 1)
        pred[test] = predict(fit, data = X[test, , drop = FALSE])$predictions
    }
    pred
}

estimate_theta = function(D, Y, m_hat, l_hat) {
    v = D - m_hat
    y_resid = Y - l_hat
    theta = sum(v * y_resid)/sum(v^2)
    c(theta = theta)
}

results_list = list()
idx = 0

for (r in seq_len(n_rep)) {
    X = matrix(rnorm(n * p), nrow = n)
    colnames(X) = paste0("X", seq_len(p))
    W = rnorm(n)
    V = rnorm(n)
    U = rnorm(n)
    m0 = X[, 1] + 0.25 * plogis(X[, 3])
    g0 = plogis(X[, 1]) + 0.25 * X[, 3]
    X_full = cbind(X, W = W)
    fold = sample(rep(1:2, length.out = n))
    for (gamma in gammas) {
        D = m0 + gamma * W + V
        Y = theta0 * D + g0 + gamma * W + U
        m_full = m0 + gamma * W
        l_full = theta0 * m_full + g0 + gamma * W
        m_observed = m0
        l_observed = theta0 * m0 + g0
        m_rf_full = forest_cf(X_full, D, fold)
        l_rf_full = forest_cf(X_full, Y, fold)
        m_rf_observed = forest_cf(X, D, fold)
        l_rf_observed = forest_cf(X, Y, fold)
        estimates = list(`Exact nuisances: W observed` = estimate_theta(D, Y, m_full, l_full), `Exact nuisances: W unobserved` = estimate_theta(D,
            Y, m_observed, l_observed), `Forest: W observed` = estimate_theta(D, Y, m_rf_full, l_rf_full),
            `Forest: W unobserved` = estimate_theta(D, Y, m_rf_observed, l_rf_observed))
        for (method in names(estimates)) {
            est = estimates[[method]]
            idx = idx + 1
            results_list[[idx]] = data.frame(repetition = r, gamma = gamma, method = method, theta = unname(est["theta"]))
        }
    }
    if (r%%10 == 0) {
        cat("Completed", r, "of", n_rep, "\n")
    }
}

results = do.call(rbind, results_list)
groups = split(results, list(results$gamma, results$method), drop = TRUE)

summary_results = do.call(rbind, lapply(groups, function(a) {
    gamma = a$gamma[1]
    method = a$method[1]
    W_unobserved = grepl("unobserved", method, fixed = TRUE)
    data.frame(gamma = gamma, method = method, bias = mean(a$theta) - theta0, bias_mcse = sd(a$theta)/sqrt(nrow(a)),
        rmse = sqrt(mean((a$theta - theta0)^2)), empirical_sd = sd(a$theta), bias_benchmark = if (W_unobserved) {
            gamma^2/(1 + gamma^2)
        }
        else {
            0
        })
}))

rownames(summary_results) = NULL

summary_results = summary_results[order(summary_results$method, summary_results$gamma), ]

print(summary_results, digits = 3)

bias_plot = ggplot(summary_results, aes(x = gamma)) + geom_line(aes(y = bias_benchmark), linetype = "dashed") +
    geom_point(aes(y = bias), colour = "steelblue", size = 2.5) + geom_errorbar(aes(ymin = bias - 1.96 *
    bias_mcse, ymax = bias + 1.96 * bias_mcse), width = 0.03, colour = "steelblue") + facet_wrap(~method) +
    labs(x = "Confounding strength", y = "Bias", caption = paste("Dashed lines: population bias with exact nuisance functions.",
        "Error bars: approximate Monte Carlo uncertainty.")) + theme_minimal()

print(bias_plot)

rmse_plot = ggplot(summary_results, aes(x = gamma, y = rmse)) + geom_line() + geom_point(size = 2.5) +
    facet_wrap(~method) + labs(x = "Confounding strength", y = "Treatment-effect RMSE") + theme_minimal()

print(rmse_plot)

write.csv(results, "exogeneity_results.csv", row.names = FALSE)

write.csv(summary_results, "exogeneity_summary.csv", row.names = FALSE)

# Easy versus hard nuisance functions
set.seed(1101)

n_rep = getOption("simulations.n_rep", 1000L)
output_dir = getOption("easy_hard.output_dir", "easy_hard_exact_output")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

stopifnot(n_rep >= 2)

n = 500
p = 20
theta0 = 0.5
Xbig = matrix(rnorm(1e+06 * 3), ncol = 3)

standardize = function(f) {
    z = f(Xbig)
    mu = mean(z)
    s = sd(z)
    function(X) (f(X) - mu)/s
}

m_easy = standardize(function(X) X[, 1] + X[, 2] + X[, 3])

m_hard = standardize(function(X) X[, 1] * X[, 2] + abs(X[, 3]) + (X[, 1] > 0))

g_easy = standardize(function(X) X[, 1] - X[, 2] + X[, 3])

g_hard = standardize(function(X) X[, 1] * X[, 3] + pmax(X[, 2], 0) + (X[, 3] > 0.5))

dgps = data.frame(dgp = c("easy m, easy g", "easy m, hard g", "hard m, easy g", "hard m, hard g"), m_is_hard = c(FALSE,
    FALSE, TRUE, TRUE), g_is_hard = c(FALSE, TRUE, FALSE, TRUE))

learners = c("lasso", "forest")
pairs = expand.grid(m_learner = learners, g_learner = learners, stringsAsFactors = FALSE)

fit_predict = function(Xtr, ytr, Xte, learner, foldid) {
    if (learner == "lasso") {
        fit = cv.glmnet(Xtr, ytr, foldid = foldid)
        as.numeric(predict(fit, newx = Xte, s = "lambda.min"))
    }
    else {
        fit = ranger(x = Xtr, y = ytr, num.trees = 300, max.depth = NULL, mtry = 10, min.node.size = 5,
            num.threads = 1)
        predict(fit, data = Xte)$predictions
    }
}

balanced_folds = function(size, k) sample(rep(seq_len(k), length.out = size))

fit_outer_training = function(Xtr, Dtr, Ytr, Xte, inner, cv, inner_cv) {
    m_inner = l_inner = m_test = list()
    for (L in learners) {
        m_inner[[L]] = l_inner[[L]] = rep(NA_real_, length(Ytr))
        for (h in 1:2) {
            train = which(inner != h)
            test = which(inner == h)
            m_inner[[L]][test] = fit_predict(Xtr[train, , drop = FALSE], Dtr[train], Xtr[test, , drop = FALSE],
                L, inner_cv[[h]])
            l_inner[[L]][test] = fit_predict(Xtr[train, , drop = FALSE], Ytr[train], Xtr[test, , drop = FALSE],
                L, inner_cv[[h]])
        }
        m_test[[L]] = fit_predict(Xtr, Dtr, Xte, L, cv)
    }
    g_test = vector("list", nrow(pairs))
    pilots = numeric(nrow(pairs))
    for (q in seq_len(nrow(pairs))) {
        Lm = pairs$m_learner[q]
        Lg = pairs$g_learner[q]
        v = Dtr - m_inner[[Lm]]
        pilots[q] = sum(v * (Ytr - l_inner[[Lg]]))/sum(v^2)
        g_test[[q]] = fit_predict(Xtr, Ytr - pilots[q] * Dtr, Xte, Lg, cv)
    }
    list(m = m_test, g = g_test, pilots = pilots)
}

variants = c("Both estimated", "Exact m", "Exact g", "Both exact")

estimate_theta = function(D, Y, m_used, g_used, m0, g0, theta0) {
    v = D - m_used
    jacobian = mean(v * D)
    theta = mean(v * (Y - g_used))/jacobian
    error_m = m_used - m0
    error_g = g_used - g0
    error_cor = if (sd(error_m) > 0 && sd(error_g) > 0) {
        cor(error_m, error_g)
    }
    else NA_real_
    data.frame(theta = theta, rmse_m = sqrt(mean(error_m^2)), rmse_g = sqrt(mean(error_g^2)), error_product = mean(error_m *
        error_g), error_cor = error_cor, jacobian = jacobian)
}

results_list = list()
idx = 0

for (r in 1:n_rep) {
    X = matrix(rnorm(n * p), nrow = n)
    colnames(X) = paste0("X", 1:p)
    U = rnorm(n)
    V = rnorm(n)
    fold = sample(rep(1:2, each = n/2))
    split_plan = lapply(1:2, function(k) {
        train = which(fold != k)
        inner = balanced_folds(length(train), 2)
        list(train = train, test = which(fold == k), inner = inner, cv = balanced_folds(length(train),
            10), inner_cv = lapply(1:2, function(h) balanced_folds(sum(inner != h), 10)))
    })
    for (i in 1:nrow(dgps)) {
        m0 = if (dgps$m_is_hard[i])
            m_hard(X)
        else m_easy(X)
        g0 = if (dgps$g_is_hard[i])
            g_hard(X)
        else g_easy(X)
        D = m0 + V
        Y = theta0 * D + g0 + U
        m_hat = setNames(lapply(learners, function(L) rep(NA_real_, n)), learners)
        g_by_pair = lapply(seq_len(nrow(pairs)), function(q) rep(NA_real_, n))
        pilot_by_fold = matrix(NA_real_, nrow = 2, ncol = nrow(pairs))
        for (k in 1:2) {
            plan = split_plan[[k]]
            fit = fit_outer_training(X[plan$train, , drop = FALSE], D[plan$train], Y[plan$train], X[plan$test,
                , drop = FALSE], plan$inner, plan$cv, plan$inner_cv)
            for (L in learners) m_hat[[L]][plan$test] = fit$m[[L]]
            for (q in seq_len(nrow(pairs))) g_by_pair[[q]][plan$test] = fit$g[[q]]
            pilot_by_fold[k, ] = fit$pilots
        }
        for (q in 1:nrow(pairs)) {
            Lm = pairs$m_learner[q]
            Lg = pairs$g_learner[q]
            g_hat = g_by_pair[[q]]
            m_final = m_hat[[Lm]]
            for (variant in variants) {
                m_used = if (variant %in% c("Exact m", "Both exact"))
                  m0
                else m_final
                g_used = if (variant %in% c("Exact g", "Both exact"))
                  g0
                else g_hat
                idx = idx + 1
                results_list[[idx]] = cbind(data.frame(repetition = r, dgp = dgps$dgp[i], m_is_hard = dgps$m_is_hard[i],
                  g_is_hard = dgps$g_is_hard[i], m_learner = Lm, g_learner = Lg, variant = variant, pilot_fold1 = pilot_by_fold[1,
                    q], pilot_fold2 = pilot_by_fold[2, q]), estimate_theta(D, Y, m_used, g_used, m0,
                  g0, theta0))
            }
        }
    }
    if (r%%10 == 0)
        cat("Completed", r, "of", n_rep, "\n")
}

results = do.call(rbind, results_list)
summary_list = list()
idx = 0

for (d in dgps$dgp) {
    for (q in seq_len(nrow(pairs))) {
        for (variant in variants) {
            a = results[results$dgp == d & results$m_learner == pairs$m_learner[q] & results$g_learner ==
                pairs$g_learner[q] & results$variant == variant, ]
            empirical_sd = sd(a$theta)
            idx = idx + 1
            summary_list[[idx]] = data.frame(dgp = d, m_is_hard = a$m_is_hard[1], g_is_hard = a$g_is_hard[1],
                m_learner = pairs$m_learner[q], g_learner = pairs$g_learner[q], variant = variant, n_repetitions = nrow(a),
                bias = mean(a$theta - theta0), bias_mcse = empirical_sd/sqrt(nrow(a)), rmse = sqrt(mean((a$theta -
                  theta0)^2)), empirical_sd = empirical_sd, mean_rmse_m = mean(a$rmse_m), mean_rmse_g = mean(a$rmse_g),
                mean_rmse_product = mean(a$rmse_m * a$rmse_g), mean_error_product = mean(a$error_product),
                mean_error_cor = if (all(is.na(a$error_cor)))
                  NA_real_
                else mean(a$error_cor, na.rm = TRUE), mean_jacobian = mean(a$jacobian))
        }
    }
}

summary_results = do.call(rbind, summary_list)
summary_results$dgp = factor(summary_results$dgp, levels = dgps$dgp)
summary_results$m_learner = factor(summary_results$m_learner, levels = learners)
summary_results$g_learner = factor(summary_results$g_learner, levels = learners)
summary_results$variant = factor(summary_results$variant, levels = variants)
summary_results$learner_pair = factor(paste(summary_results$m_learner, summary_results$g_learner, sep = " / "),
    levels = paste(pairs$m_learner, pairs$g_learner, sep = " / "))

print(summary_results, digits = 3)

estimated_summary = subset(summary_results, variant == "Both estimated")
plots = list()
plots$estimated_bias = ggplot(estimated_summary, aes(x = m_learner, y = g_learner, fill = bias)) + geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.2f", bias)), size = 4) + scale_fill_gradient2(low = "steelblue",
    mid = "white", high = "firebrick", midpoint = 0) + facet_wrap(~dgp, ncol = 2) + labs(x = "Learner for m",
    y = "Learner for g", fill = "Bias") + theme_minimal()

m_rmse = aggregate(mean_rmse_m ~ m_is_hard + m_learner, data = estimated_summary, FUN = mean)

names(m_rmse) = c("is_hard", "learner", "rmse")

m_rmse$nuisance = "m"
g_rmse = aggregate(mean_rmse_g ~ g_is_hard + g_learner, data = estimated_summary, FUN = mean)

names(g_rmse) = c("is_hard", "learner", "rmse")

g_rmse$nuisance = "g"
fit_quality = rbind(m_rmse, g_rmse)
fit_quality$difficulty = ifelse(fit_quality$is_hard, "hard", "easy")
fit_quality$difficulty = factor(fit_quality$difficulty, levels = c("easy", "hard"))
plots$nuisance_rmse = ggplot(fit_quality, aes(x = difficulty, y = rmse, fill = learner)) + geom_col(position = "dodge") +
    facet_wrap(~nuisance, labeller = label_both) + labs(x = "Nuisance function", y = "Out-of-fold RMSE",
    caption = "Functions are approximately centered with variance 1; predicting zero has population RMSE about 1.") +
    theme_minimal()

pd = position_dodge(width = 0.6)
plots$exact_bias = ggplot(summary_results, aes(x = learner_pair, y = bias, colour = variant)) + geom_hline(yintercept = 0,
    linetype = "dashed", colour = "grey40") + geom_point(position = pd, size = 2) + geom_errorbar(aes(ymin = bias -
    1.96 * bias_mcse, ymax = bias + 1.96 * bias_mcse), position = pd, width = 0.15) + facet_wrap(~dgp,
    ncol = 2) + labs(x = "Original learner pair: m / g", y = "Treatment-effect bias", colour = NULL,
    caption = "Bars show Monte Carlo uncertainty in estimated bias.") + theme_minimal() + theme(axis.text.x = element_text(angle = 25,
    hjust = 1))

plots$exact_rmse = ggplot(summary_results, aes(x = learner_pair, y = rmse, colour = variant)) + geom_point(position = pd,
    size = 2) + facet_wrap(~dgp, ncol = 2) + labs(x = "Original learner pair: m / g", y = "Treatment-effect RMSE",
    colour = NULL) + theme_minimal() + theme(axis.text.x = element_text(angle = 25, hjust = 1))

for (name in names(plots)) {
    print(plots[[name]])
}

write.csv(results, file.path(output_dir, "easy_hard_exact_results.csv"), row.names = FALSE)

write.csv(summary_results, file.path(output_dir, "easy_hard_exact_summary.csv"), row.names = FALSE)

# Sparse versus dense predictors
set.seed(1101)

n_rep = getOption("simulations.n_rep", 1000L)
output_dir = getOption("sparse_dense.output_dir", "sparse_dense_exact_output")
n = 500L
p = 1000L
s_sparse = 3L
s_dense = 30L
theta0 = 0.5
cv_folds = 5L

stopifnot(n_rep >= 2, n%%2 == 0, 2 * s_dense <= p, s_sparse > 0, s_sparse < s_dense)

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

designs = expand.grid(m_structure = c("sparse", "dense"), g_structure = c("sparse", "dense"), support = c("Shared/nested",
    "Disjoint"), stringsAsFactors = FALSE)

designs$design_id = seq_len(nrow(designs))
designs$s_m = ifelse(designs$m_structure == "sparse", s_sparse, s_dense)
designs$s_g = ifelse(designs$g_structure == "sparse", s_sparse, s_dense)
designs$dgp = paste0(designs$m_structure, " m, ", designs$g_structure, " g")

betas = lapply(seq_len(nrow(designs)), function(j) {
    s_m = designs$s_m[j]
    s_g = designs$s_g[j]
    active_m = seq_len(s_m)
    active_g = if (designs$support[j] == "Disjoint") {
        s_dense + seq_len(s_g)
    }
    else seq_len(s_g)
    bm = bg = numeric(p)
    bm[active_m] = 1/sqrt(s_m)
    bg[active_g] = 1/sqrt(s_g)
    list(m = bm, g = bg)
})

designs$true_nuisance_correlation = vapply(betas, function(b) sum(b$m * b$g), numeric(1))

stopifnot(all(vapply(betas, function(b) abs(sum(b$m^2) - 1) < 1e-12 && abs(sum(b$g^2) - 1) < 1e-12, logical(1))))

balanced_folds = function(size, k) sample(rep(seq_len(k), length.out = size))

lasso_predict = function(Xtr, ytr, Xte, foldid) {
    model = cv.glmnet(Xtr, ytr, family = "gaussian", alpha = 1, foldid = foldid, type.measure = "mse",
        standardize = TRUE, intercept = TRUE)
    as.numeric(predict(model, newx = Xte, s = "lambda.min"))
}

fit_nuisances = function(X, D, Y, split_plan) {
    m_hat = g_hat = rep(NA_real_, length(Y))
    pilots = numeric(2)
    for (k in 1:2) {
        plan = split_plan[[k]]
        train = plan$train
        test = plan$test
        Xt = X[train, , drop = FALSE]
        Dt = D[train]
        Yt = Y[train]
        m_inner = l_inner = rep(NA_real_, length(train))
        for (h in 1:2) {
            inner_train = which(plan$inner != h)
            inner_test = which(plan$inner == h)
            m_inner[inner_test] = lasso_predict(Xt[inner_train, , drop = FALSE], Dt[inner_train], Xt[inner_test,
                , drop = FALSE], plan$inner_cv[[h]])
            l_inner[inner_test] = lasso_predict(Xt[inner_train, , drop = FALSE], Yt[inner_train], Xt[inner_test,
                , drop = FALSE], plan$inner_cv[[h]])
        }
        residual = Dt - m_inner
        pilots[k] = sum(residual * (Yt - l_inner))/sum(residual^2)
        m_hat[test] = lasso_predict(Xt, Dt, X[test, , drop = FALSE], plan$cv)
        g_hat[test] = lasso_predict(Xt, Yt - pilots[k] * Dt, X[test, , drop = FALSE], plan$cv)
    }
    list(m = m_hat, g = g_hat, pilots = pilots)
}

variants = c("Both estimated", "Exact m", "Exact g", "Both exact")

estimate_theta = function(D, Y, m_used, g_used, m0, g0) {
    v = D - m_used
    jacobian = mean(v * D)
    theta = mean(v * (Y - g_used))/jacobian
    em = m_used - m0
    eg = g_used - g0
    error_product = mean(em * eg)
    data.frame(theta = theta, rmse_m = sqrt(mean(em^2)), rmse_g = sqrt(mean(eg^2)), mean_error_m = mean(em),
        mean_error_g = mean(eg), error_product = error_product, error_cor = if (sd(em) > 0 && sd(eg) >
            0)
            cor(em, eg)
        else NA_real_, jacobian = jacobian, error_product_over_jacobian = error_product/jacobian)
}

results_list = vector("list", n_rep * nrow(designs) * length(variants))
idx = 0L

for (r in seq_len(n_rep)) {
    X = matrix(rnorm(n * p), nrow = n)
    colnames(X) = paste0("X", seq_len(p))
    U = rnorm(n)
    V = rnorm(n)
    outer = balanced_folds(n, 2)
    split_plan = lapply(1:2, function(k) {
        train = which(outer != k)
        inner = balanced_folds(length(train), 2)
        list(train = train, test = which(outer == k), inner = inner, cv = balanced_folds(length(train),
            cv_folds), inner_cv = lapply(1:2, function(h) balanced_folds(sum(inner != h), cv_folds)))
    })
    for (j in seq_len(nrow(designs))) {
        m0 = as.numeric(X %*% betas[[j]]$m)
        g0 = as.numeric(X %*% betas[[j]]$g)
        D = m0 + V
        Y = theta0 * D + g0 + U
        fitted = fit_nuisances(X, D, Y, split_plan)
        for (variant in variants) {
            m_used = if (variant %in% c("Exact m", "Both exact"))
                m0
            else fitted$m
            g_used = if (variant %in% c("Exact g", "Both exact"))
                g0
            else fitted$g
            idx = idx + 1L
            results_list[[idx]] = cbind(data.frame(repetition = r, design_id = j, variant = variant,
                pilot_fold1 = fitted$pilots[1], pilot_fold2 = fitted$pilots[2]), estimate_theta(D, Y,
                m_used, g_used, m0, g0))
        }
    }
    if (r%%10 == 0 || r == n_rep)
        cat("Completed", r, "of", n_rep, "repetitions\n")
}

results = merge(do.call(rbind, results_list), designs, by = "design_id", sort = FALSE)
summary_list = list()
idx = 0L

for (j in seq_len(nrow(designs))) for (variant in variants) {
    a = results[results$design_id == j & results$variant == variant, ]
    empirical_sd = sd(a$theta)
    idx = idx + 1L
    summary_list[[idx]] = cbind(designs[j, ], data.frame(variant = variant, n_repetitions = nrow(a),
        bias = mean(a$theta - theta0), bias_mcse = empirical_sd/sqrt(nrow(a)), rmse = sqrt(mean((a$theta -
            theta0)^2)), empirical_sd = empirical_sd, mean_rmse_m = mean(a$rmse_m), mean_rmse_g = mean(a$rmse_g),
        mean_rmse_product = mean(a$rmse_m * a$rmse_g), mean_error_product = mean(a$error_product), mean_abs_error_product = mean(abs(a$error_product)),
        mean_error_cor = if (all(is.na(a$error_cor)))
            NA_real_
        else mean(a$error_cor, na.rm = TRUE), mean_jacobian = mean(a$jacobian), mean_error_product_over_jacobian = mean(a$error_product_over_jacobian)))
}

summary_results = do.call(rbind, summary_list)
summary_results$variant = factor(summary_results$variant, levels = variants)
summary_results$dgp = factor(summary_results$dgp, levels = unique(designs$dgp))
estimated_summary = subset(summary_results, variant == "Both estimated")

print(summary_results, digits = 3)

write.csv(results, file.path(output_dir, "sparse_dense_results.csv"), row.names = FALSE)

write.csv(summary_results, file.path(output_dir, "sparse_dense_summary.csv"), row.names = FALSE)

write.csv(designs, file.path(output_dir, "sparse_dense_designs.csv"), row.names = FALSE)

pd = position_dodge(width = 0.65)
base_theme = theme_minimal() + theme(axis.text.x = element_text(angle = 20, hjust = 1), legend.position = "bottom")
plots = list()
plots$bias = ggplot(summary_results, aes(dgp, bias, colour = variant)) + geom_hline(yintercept = 0, linetype = "dashed") +
    geom_point(position = pd) + geom_errorbar(aes(ymin = bias - 1.96 * bias_mcse, ymax = bias + 1.96 *
    bias_mcse), position = pd, width = 0.15) + facet_wrap(~support) + labs(x = NULL, y = "Treatment-effect bias",
    colour = NULL, caption = "Error bars show approximate Monte Carlo uncertainty in bias.") + base_theme

plots$rmse = ggplot(summary_results, aes(dgp, rmse, colour = variant)) + geom_point(position = pd) +
    facet_wrap(~support) + labs(x = NULL, y = "Treatment-effect RMSE", colour = NULL) + base_theme

quality = rbind(data.frame(estimated_summary[c("dgp", "support")], nuisance = "m", rmse = estimated_summary$mean_rmse_m),
    data.frame(estimated_summary[c("dgp", "support")], nuisance = "g", rmse = estimated_summary$mean_rmse_g))

plots$nuisance_rmse = ggplot(quality, aes(dgp, rmse, fill = nuisance)) + geom_col(position = "dodge") +
    facet_wrap(~support) + labs(x = NULL, y = "Mean out-of-fold nuisance RMSE", fill = "Nuisance", caption = "Lasso in every condition. Each true nuisance has population variance 1.") +
    base_theme

for (name in names(plots)) {
    print(plots[[name]])
}

# Controlled nuisance errors
set.seed(1101)

n_rep = getOption("simulations.n_rep", 1000L)
n = 500
theta0 = 0.5
deltas = c(0, 0.1, 0.2, 0.4, 0.8)
rhos = c(-1, -0.5, 0, 0.5, 1)
grid = expand.grid(delta_m = deltas, delta_g = deltas, rho = rhos)
G = nrow(grid)

hermite = function(x) (x^2 - 1)/sqrt(2)

theta_mat = ep_mat = rmse_m_mat = rmse_g_mat = matrix(NA_real_, nrow = n_rep, ncol = G)

for (r in 1:n_rep) {
    X = matrix(rnorm(n * 4), nrow = n)
    m0 = X[, 1] + 0.25 * plogis(X[, 3])
    g0 = plogis(X[, 1]) + 0.25 * X[, 3]
    D = m0 + rnorm(n)
    Y = theta0 * D + g0 + rnorm(n)
    h_a = hermite(X[, 2])
    h_b = hermite(X[, 4])
    for (j in 1:G) {
        rho = grid$rho[j]
        h_m = h_a
        h_g = rho * h_a + sqrt(1 - rho^2) * h_b
        m_hat = m0 + grid$delta_m[j] * h_m
        g_hat = g0 + grid$delta_g[j] * h_g
        v = D - m_hat
        theta_dml = sum(v * (Y - g_hat))/sum(v * D)
        error_m = m_hat - m0
        error_g = g_hat - g0
        theta_mat[r, j] = theta_dml
        ep_mat[r, j] = mean(error_m * error_g)
        rmse_m_mat[r, j] = sqrt(mean(error_m^2))
        rmse_g_mat[r, j] = sqrt(mean(error_g^2))
    }
    if (r%%100 == 0)
        cat("Completed", r, "of", n_rep, "\n")
}

summary_results = grid
summary_results$bias = colMeans(theta_mat) - theta0
summary_results$sqrt_n_bias = sqrt(n) * summary_results$bias
summary_results$rmse = sqrt(colMeans((theta_mat - theta0)^2))
summary_results$empirical_sd = apply(theta_mat, 2, sd)
summary_results$mean_rmse_m = colMeans(rmse_m_mat)
summary_results$mean_rmse_g = colMeans(rmse_g_mat)
summary_results$mean_error_product = colMeans(ep_mat)

summary_results

summary_results$delta_m_f = factor(summary_results$delta_m)
summary_results$delta_g_f = factor(summary_results$delta_g)
bias_plot = ggplot(summary_results, aes(x = delta_m_f, y = delta_g_f, fill = bias)) + geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.2f", bias)), size = 2.5) + scale_fill_gradient2(low = "steelblue",
    mid = "white", high = "firebrick", midpoint = 0) + facet_wrap(~rho, ncol = 3, labeller = label_both) +
    labs(x = "RMSE of m_hat (delta_m)", y = "RMSE of g_hat (delta_g)", fill = "Bias") + theme_minimal()

print(bias_plot)

rmse_plot = ggplot(summary_results, aes(x = delta_m_f, y = delta_g_f, fill = rmse)) + geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.2f", rmse)), size = 2.5) + scale_fill_gradient(low = "white", high = "firebrick") +
    facet_wrap(~rho, ncol = 3, labeller = label_both) + labs(x = "RMSE of m_hat (delta_m)", y = "RMSE of g_hat (delta_g)",
    fill = "RMSE") + theme_minimal()

print(rmse_plot)

write.csv(summary_results[, !(names(summary_results) %in% c("delta_m_f", "delta_g_f"))], "error_dial_summary.csv",
    row.names = FALSE)

