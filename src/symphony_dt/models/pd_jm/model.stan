// pd_jm: pd_v2 latent dynamics and observation model, joined to a hazard of leaving the study.
// EXPERIMENTAL. Registered beside pd_v2, which stays frozen and untouched.
//
// The latent process is the pd_v2 process. Over a step of length h (YEARS):
//     s(t+h) = s(t) + h * softplus(r_i + C x(t)) .* xi,   x = inv_logit(s),
//     xi_j   = exp(-0.5 h sigma_xi_j^2 + sqrt(h) sigma_xi_j eps_j),   eps ~ N(0, I_3).
//
// The observation model is the pd_v2 one: a logistic link scaled to each instrument, with
// truncated or censored Gaussian noise and the same switches.
//
// Exit submodel. Two competing causes, e = 1 dropout and e = 2 death, have hazards
//     lambda_e(t) = exp(alpha0_e + alpha_e . x(t)).
// The hazard is held at its value at the start of each step, so over a step of length h the
// cumulative hazard is h * (lambda_1 + lambda_2). Each participant's step grid runs from the
// first visit to the end of follow-up, which may lie after the last visit. exit_status is 0
// when follow-up ended without an exit, 1 for dropout and 2 for death. An exit happens at the
// end of the last step, so the log hazard of that cause is added at the start of that step.
// Through alpha, the latent state that drives the scores also drives who leaves and when.

functions {
  real endpoint_log_density(real y, real mu, real sigma, real L, real U, int censored) {
    if (censored == 0) {
      return normal_lpdf(y | mu, sigma)
             - log_diff_exp(normal_lcdf(U | mu, sigma), normal_lcdf(L | mu, sigma));
    }
    if (y >= U) return normal_lccdf(U | mu, sigma);
    if (y <= L) return normal_lcdf(L | mu, sigma);
    return normal_lpdf(y | mu, sigma);
  }

  real sigma_at(real sigma_k, real kappa_k, real s_k, int state_dependent, real xbar_k) {
    if (state_dependent == 0) return sigma_k;
    return sigma_k * exp(kappa_k * (inv_logit(s_k) - xbar_k));
  }

  real partial_sum(array[] int slice_i, int start, int end,
                   array[] int K, array[] int step_start, array[] int obs_start,
                   array[] int obs_count, vector h,
                   array[] int obs_node, array[] int obs_k, vector y,
                   vector obs_ledd, array[] int exit_status,
                   matrix s0, matrix bmat, matrix eps,
                   vector mu_r, matrix Gamma, matrix Amat,
                   matrix dmat, matrix zmat,
                   matrix C, vector sigma_xi,
                   vector a, vector b, vector sigma_obs,
                   vector kappa, real lambda_ledd, vector sigma_xbar,
                   vector Lk, vector Uk,
                   array[] int censored, int state_dependent_sigma, int ledd_in_mu_U,
                   vector alpha0, matrix alpha, int exit_in_likelihood) {
    real lp = 0;
    for (ii in 1:size(slice_i)) {
      int i = slice_i[ii];
      int Ki = K[i];
      vector[3] r = mu_r + Gamma * dmat[, i] + Amat * zmat[, i] + bmat[, i];
      matrix[3, Ki + 1] s;
      real cum_hazard = 0;

      s[, 1] = s0[, i];
      for (kk in 1:Ki) {
        real dt = h[step_start[i] + kk];
        real rdt = sqrt(dt);
        vector[3] x = inv_logit(s[, kk]);
        vector[3] inc;
        for (j in 1:3) {
          real drive = log1p_exp(r[j] + dot_product(C[j], x));
          real xi = exp(-0.5 * dt * square(sigma_xi[j])
                        + rdt * sigma_xi[j] * eps[j, step_start[i] + kk]);
          inc[j] = dt * drive * xi;
        }
        s[, kk + 1] = s[, kk] + inc;
        if (exit_in_likelihood == 1) {
          cum_hazard += dt * (exp(alpha0[1] + alpha[1] * x) + exp(alpha0[2] + alpha[2] * x));
        }
      }

      for (oo in 1:obs_count[i]) {
        int idx = obs_start[i] + oo;
        int k = obs_k[idx];
        real s_k = s[k, obs_node[idx]];
        real linpred = a[k] + b[k] * s_k;
        real mu;
        real hlink;
        if (ledd_in_mu_U == 1 && k == 1) linpred += lambda_ledd * obs_ledd[idx];
        hlink = inv_logit(linpred);
        if (k == 2) {
          mu = Lk[k] + (Uk[k] - Lk[k]) * (1 - hlink);
        } else {
          mu = Lk[k] + (Uk[k] - Lk[k]) * hlink;
        }
        lp += endpoint_log_density(
          y[idx], mu,
          sigma_at(sigma_obs[k], kappa[k], s_k, state_dependent_sigma, sigma_xbar[k]),
          Lk[k], Uk[k], censored[k]
        );
      }

      if (exit_in_likelihood == 1) {
        lp -= cum_hazard;
        if (exit_status[i] > 0) {
          int e = exit_status[i];
          lp += alpha0[e] + alpha[e] * inv_logit(s[, Ki]);
        }
      }
    }
    return lp;
  }
}

data {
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

  // Exit submodel. 0 = follow-up ended without an exit, 1 = dropout, 2 = death.
  array[N] int<lower=0, upper=2> exit_status;
  vector[2] alpha0_prior_mean;          // log baseline hazard per year, dropout then death
  real<lower=0> alpha0_prior_sd;
  real<lower=0> alpha_prior_sd;         // association of each log hazard with x
  int<lower=0, upper=1> exit_in_likelihood;
}

transformed data {
  array[N] int pid;
  for (i in 1:N) {
    pid[i] = i;
    if (exit_status[i] > 0 && K[i] == 0) {
      reject("participant ", i, " has an exit but no follow-up step");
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

  vector[2] alpha0;                     // log baseline hazard of dropout and of death
  matrix[2, 3] alpha;                   // rows dropout and death, columns motor, cognitive, autonomic

  matrix[3, N] s0;
  matrix[3, N] b_raw;
  matrix[3, n_steps] eps;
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

  alpha0 ~ normal(alpha0_prior_mean, alpha0_prior_sd);
  to_vector(alpha) ~ normal(0, alpha_prior_sd);

  to_vector(s0) ~ std_normal();
  to_vector(b_raw) ~ std_normal();
  to_vector(eps) ~ std_normal();

  if (prior_only == 0) {
    target += reduce_sum_static(partial_sum, pid, grainsize,
                                K, step_start, obs_start, obs_count, h,
                                obs_node, obs_k, y, obs_ledd, exit_status,
                                s0, bmat, eps,
                                mu_r, Gamma, Amat, dmat, zmat,
                                C, sigma_xi, a, b, sigma_obs,
                                kappa, lambda_ledd, sigma_xbar, Lk, Uk,
                                censored, state_dependent_sigma, ledd_in_mu_U,
                                alpha0, alpha, exit_in_likelihood);
  }
}
