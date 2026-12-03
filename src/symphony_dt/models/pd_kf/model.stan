// pd_kf: pd_v2 with its process innovations integrated out by an extended Kalman filter.
// EXPERIMENTAL. Registered beside pd_v2, which is unchanged.
//
// pd_v2 carries three innovations per grid step, eps, as explicit parameters. The sampler's
// dimension then grows with follow-up. pd_kf keeps the same latent process, priors and data block,
// and replaces eps by a Gaussian approximation to its integral, computed per participant by an
// extended Kalman filter (EKF) on the latent state s.
//
// Prediction over a step of length h, from mean m and covariance P:
//   drive_j = softplus(r_j + C[j] . x),  x = inv_logit(m)
//   m'      = m + h * drive                                  (E[xi_j] = 1 in pd_v2)
//   F       = I + h * diag(inv_logit(r + C x)) * C * diag(x .* (1 - x))
//   Q_jj    = (h * drive_j)^2 * (exp(h * sigma_xi_j^2) - 1)  (Var[xi_j] in pd_v2)
//   P'      = F P F' + Q
// Update for one score of endpoint k at a node, with link value hl = inv_logit(a_k + b_k s_k):
//   mu      = L + (U - L) * hl, or L + (U - L) * (1 - hl) for MoCA
//   H       = +/- (U - L) * hl * (1 - hl) * b_k on component k only
//   S       = H^2 P_kk + sigma_k^2
// The score adds the pd_v2 endpoint density at mean mu with spread sqrt(S), so truncation and
// censoring are kept on the predictive scale. The state is then updated by the usual Kalman gain.
// With sigma_xi = 0, P stays zero and the likelihood equals pd_v2's exactly.
//
// The start state s0 and the rate deviations b_raw stay explicit parameters. Only the
// innovations are integrated out, so P starts at zero for every participant.

functions {
  // Copied from pd_v2/model.stan, which stays frozen.
  real endpoint_log_density(real y, real mu, real sigma, real L, real U, int censored) {
    if (censored == 0) {
      return normal_lpdf(y | mu, sigma)
             - log_diff_exp(normal_lcdf(U | mu, sigma), normal_lcdf(L | mu, sigma));
    }
    if (y >= U) return normal_lccdf(U | mu, sigma);
    if (y <= L) return normal_lcdf(L | mu, sigma);
    return normal_lpdf(y | mu, sigma);
  }

  // Copied from pd_v2/model.stan, which stays frozen.
  real sigma_at(real sigma_k, real kappa_k, real s_k, int state_dependent, real xbar_k) {
    if (state_dependent == 0) return sigma_k;
    return sigma_k * exp(kappa_k * (inv_logit(s_k) - xbar_k));
  }

  // Marginal log likelihood of one participant's scores, by the extended Kalman filter.
  real participant_filter(int i, array[] int K, array[] int step_start, array[] int obs_start,
                          array[] int obs_count, vector h,
                          array[] int obs_node, array[] int obs_k, vector y,
                          vector obs_ledd, vector s0_i, vector r,
                          matrix C, vector sigma_xi,
                          vector a, vector b, vector sigma_obs,
                          vector kappa, real lambda_ledd, vector sigma_xbar,
                          vector Lk, vector Uk,
                          array[] int censored, int state_dependent_sigma, int ledd_in_mu_U) {
    real lp = 0;
    vector[3] m = s0_i;
    matrix[3, 3] P = rep_matrix(0, 3, 3);
    int oo = 1;
    for (node in 1:(K[i] + 1)) {
      if (node > 1) {
        real dt = h[step_start[i] + node - 1];
        vector[3] x = inv_logit(m);
        vector[3] lin = r + C * x;
        vector[3] drive = log1p_exp(lin);
        matrix[3, 3] F = diag_pre_multiply(dt * inv_logit(lin), C)
                         * diag_matrix(x .* (1 - x));
        for (j in 1:3) F[j, j] += 1;
        P = quad_form_sym(P, F');
        for (j in 1:3) P[j, j] += square(dt * drive[j]) * expm1(dt * square(sigma_xi[j]));
        m = m + dt * drive;
      }
      while (oo <= obs_count[i] && obs_node[obs_start[i] + oo] == node) {
        int idx = obs_start[i] + oo;
        int k = obs_k[idx];
        real linpred = a[k] + b[k] * m[k];
        real hl;
        real slope;
        real mu;
        real sd;
        real S;
        vector[3] gain;
        if (ledd_in_mu_U == 1 && k == 1) linpred += lambda_ledd * obs_ledd[idx];
        hl = inv_logit(linpred);
        slope = (Uk[k] - Lk[k]) * hl * (1 - hl) * b[k];
        if (k == 2) {
          mu = Lk[k] + (Uk[k] - Lk[k]) * (1 - hl);
          slope = -slope;
        } else {
          mu = Lk[k] + (Uk[k] - Lk[k]) * hl;
        }
        sd = sigma_at(sigma_obs[k], kappa[k], m[k], state_dependent_sigma, sigma_xbar[k]);
        S = square(slope) * P[k, k] + square(sd);
        lp += endpoint_log_density(y[idx], mu, sqrt(S), Lk[k], Uk[k], censored[k]);
        gain = P[, k] * (slope / S);
        m = m + gain * (y[idx] - mu);
        P = P - gain * (slope * P[k, ]);
        P = 0.5 * (P + P');
        oo += 1;
      }
    }
    return lp;
  }

  real partial_sum(array[] int slice_i, int start, int end,
                   array[] int K, array[] int step_start, array[] int obs_start,
                   array[] int obs_count, vector h,
                   array[] int obs_node, array[] int obs_k, vector y,
                   vector obs_ledd,
                   matrix s0, matrix bmat,
                   vector mu_r, matrix Gamma, matrix Amat,
                   matrix dmat, matrix zmat,
                   matrix C, vector sigma_xi,
                   vector a, vector b, vector sigma_obs,
                   vector kappa, real lambda_ledd, vector sigma_xbar,
                   vector Lk, vector Uk,
                   array[] int censored, int state_dependent_sigma, int ledd_in_mu_U) {
    real lp = 0;
    for (ii in 1:size(slice_i)) {
      int i = slice_i[ii];
      vector[3] r = mu_r + Gamma * dmat[, i] + Amat * zmat[, i] + bmat[, i];
      lp += participant_filter(i, K, step_start, obs_start, obs_count, h, obs_node, obs_k, y,
                               obs_ledd, s0[, i], r, C, sigma_xi, a, b, sigma_obs, kappa,
                               lambda_ledd, sigma_xbar, Lk, Uk, censored,
                               state_dependent_sigma, ledd_in_mu_U);
    }
    return lp;
  }
}

data {
  // The pd_v2 data block, unchanged, so any pd_v2 block can be passed to pd_kf.
  int<lower=1> N;
  int<lower=0> P;
  int<lower=1> n_steps;
  int<lower=1> n_obs;
  array[N] int<lower=0> K;
  array[N] int<lower=0> step_start;
  array[N] int<lower=0> obs_start;
  array[N] int<lower=0> obs_count;
  vector<lower=0>[n_steps] h;
  array[n_obs] int<lower=1> obs_node;
  array[n_obs] int<lower=1, upper=3> obs_k;
  vector[n_obs] y;
  vector[n_obs] obs_ledd;
  matrix[3, N] dmat;
  matrix[P, N] zmat;
  vector[3] Lk;
  vector[3] Uk;
  real mu_r_prior_mean;
  real<lower=0> mu_r_prior_sd;
  vector[3] a_prior_mean;
  real<lower=0> a_prior_sd;
  int<lower=0, upper=1> prior_only;
  int<lower=1> grainsize;
  array[3] int<lower=0, upper=1> censored;
  int<lower=0, upper=1> state_dependent_sigma;
  vector<lower=0, upper=1>[3] sigma_xbar;
  int<lower=0, upper=1> ledd_in_mu_U;
}

transformed data {
  array[N] int pid;
  for (i in 1:N) pid[i] = i;
  // The filter walks the nodes in order, so each participant's scores must be sorted by node.
  for (i in 1:N) {
    for (oo in 1:obs_count[i]) {
      int idx = obs_start[i] + oo;
      if (obs_node[idx] > K[i] + 1) reject("pd_kf: obs_node beyond the last node of participant ", i);
      if (oo > 1 && obs_node[idx] < obs_node[idx - 1])
        reject("pd_kf: scores of participant ", i, " are not sorted by node");
    }
  }
}

parameters {
  vector[3] mu_r;
  matrix[3, 3] Gamma;
  matrix[3, P] Amat;

  real c_MM;
  real c_CM;
  real c_CC;
  real c_CN;
  real c_NM;
  real c_NN;

  vector<lower=0>[3] sigma_r;
  vector<lower=0>[3] sigma_xi;

  vector[3] a;
  vector<lower=0>[3] b;
  vector<lower=0>[3] sigma_obs;

  vector[3] kappa;
  real lambda_ledd;

  matrix[3, N] s0;
  matrix[3, N] b_raw;
  // No eps: the innovations are integrated out by the filter.
}

transformed parameters {
  matrix[3, 3] C = rep_matrix(0, 3, 3);
  matrix[3, N] bmat;

  C[1, 1] = c_MM;
  C[2, 1] = c_CM;
  C[2, 2] = c_CC;
  C[2, 3] = c_CN;
  C[3, 1] = c_NM;
  C[3, 3] = c_NN;

  for (j in 1:3) bmat[j] = sigma_r[j] * b_raw[j];
}

model {
  // The pd_v2 priors, unchanged.
  mu_r ~ normal(mu_r_prior_mean, mu_r_prior_sd);
  to_vector(Gamma) ~ normal(0, 0.5);
  if (P > 0) to_vector(Amat) ~ normal(0, 0.25);

  c_MM ~ normal(0, 0.25);
  c_CM ~ normal(0, 0.25);
  c_CC ~ normal(0, 0.25);
  c_CN ~ normal(0, 0.25);
  c_NM ~ normal(0, 0.25);
  c_NN ~ normal(0, 0.25);

  sigma_r ~ normal(0, 0.5);
  sigma_xi ~ normal(0, 0.15);

  a ~ normal(a_prior_mean, a_prior_sd);
  b ~ lognormal(0, 0.5);
  for (k in 1:3) sigma_obs[k] ~ normal(0, 0.1 * (Uk[k] - Lk[k]));

  kappa ~ normal(0, 0.5);
  lambda_ledd ~ normal(0, 0.5);

  to_vector(s0) ~ std_normal();
  to_vector(b_raw) ~ std_normal();

  if (prior_only == 0) {
    target += reduce_sum_static(partial_sum, pid, grainsize,
                                K, step_start, obs_start, obs_count, h,
                                obs_node, obs_k, y, obs_ledd,
                                s0, bmat,
                                mu_r, Gamma, Amat, dmat, zmat,
                                C, sigma_xi, a, b, sigma_obs,
                                kappa, lambda_ledd, sigma_xbar, Lk, Uk,
                                censored, state_dependent_sigma, ledd_in_mu_U);
  }
}

