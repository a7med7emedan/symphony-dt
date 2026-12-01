// pd_bb: pd_v2 latent dynamics with a beta-binomial likelihood on integer sum scores.
// EXPERIMENTAL. Registered beside pd_v2, which stays frozen and untouched.
//
// The latent process is the pd_v2 process. Over a step of length h (YEARS):
//     s(t+h) = s(t) + h * softplus(r_i + C x(t)) .* xi,   x = inv_logit(s),
//     xi_j   = exp(-0.5 h sigma_xi_j^2 + sqrt(h) sigma_xi_j eps_j),   eps ~ N(0, I_3).
//
// Observation model. Each endpoint is an integer sum score y on L to U. With n = U - L,
//     y - L ~ beta_binomial(n, p * phi_k, (1 - p) * phi_k),
// so E[y - L] = n p and the variance is n p (1 - p) (phi_k + n) / (phi_k + 1).
// Every integer on the scale, the floor and the ceiling included, has positive mass.
// For UPDRS-III and SCOPA-AUT, p = inv_logit(a_k + b_k s_k), plus the optional LEDD term.
// For MoCA, which falls as severity rises, logit(p) = -(a_2 + b_2 s_2) + gamma_practice * w.
// w is a transient practice weight supplied as data: zero at a first MoCA, and
// exp(-gap / tau) at a later one, where gap is the time in years since the previous MoCA.
// The term moves the observed score only. It never enters the latent transition.

functions {
  real partial_sum(array[] int slice_i, int start, int end,
                   array[] int K, array[] int step_start, array[] int obs_start,
                   array[] int obs_count, vector h,
                   array[] int obs_node, array[] int obs_k, array[] int y,
                   vector obs_ledd, vector obs_practice,
                   matrix s0, matrix bmat, matrix eps,
                   vector mu_r, matrix Gamma, matrix Amat,
                   matrix dmat, matrix zmat,
                   matrix C, vector sigma_xi,
                   vector a, vector b, vector phi,
                   real lambda_ledd, real gamma_practice,
                   array[] int Lk, array[] int Uk, int ledd_in_mu_U) {
    real lp = 0;
    for (ii in 1:size(slice_i)) {
      int i = slice_i[ii];
      int Ki = K[i];
      vector[3] r = mu_r + Gamma * dmat[, i] + Amat * zmat[, i] + bmat[, i];
      matrix[3, Ki + 1] s;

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
      }

      for (oo in 1:obs_count[i]) {
        int idx = obs_start[i] + oo;
        int k = obs_k[idx];
        real s_k = s[k, obs_node[idx]];
        real linpred = a[k] + b[k] * s_k;
        real p;
        if (ledd_in_mu_U == 1 && k == 1) linpred += lambda_ledd * obs_ledd[idx];
        if (k == 2) {
          p = inv_logit(-linpred + gamma_practice * obs_practice[idx]);
        } else {
          p = inv_logit(linpred);
        }
        // Keep both shape parameters strictly positive when p underflows to 0 or 1.
        p = fmin(fmax(p, 1e-9), 1 - 1e-9);
        lp += beta_binomial_lpmf(y[idx] - Lk[k] | Uk[k] - Lk[k], p * phi[k], (1 - p) * phi[k]);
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
  array[n_obs] int<lower=0> y;          // integer sum scores, checked against L to U below

  vector[n_obs] obs_ledd;
  vector<lower=0, upper=1>[n_obs] obs_practice;   // transient MoCA practice weight, zero elsewhere

  matrix[3, N] dmat;
  matrix[P, N] zmat;

  array[3] int<lower=0> Lk;
  array[3] int<lower=1> Uk;

  real mu_r_prior_mean;
  real<lower=0> mu_r_prior_sd;
  vector[3] a_prior_mean;
  real<lower=0> a_prior_sd;
  real phi_prior_log_mean;              // log-normal prior on the precision phi_k
  real<lower=0> phi_prior_log_sd;
  real<lower=0> gamma_practice_prior_sd;
  int<lower=0, upper=1> prior_only;
  int<lower=1> grainsize;
  int<lower=0, upper=1> ledd_in_mu_U;
}

transformed data {
  array[N] int pid;
  for (i in 1:N) pid[i] = i;
  for (idx in 1:n_obs) {
    if (y[idx] < Lk[obs_k[idx]] || y[idx] > Uk[obs_k[idx]]) {
      reject("y[", idx, "] = ", y[idx], " lies outside its scale bounds");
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
  vector<lower=0>[3] phi;               // beta-binomial precision per endpoint
  real lambda_ledd;
  real gamma_practice;                  // MoCA practice gain on the logit scale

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
  phi ~ lognormal(phi_prior_log_mean, phi_prior_log_sd);
  lambda_ledd ~ normal(0, 0.5);
  gamma_practice ~ normal(0, gamma_practice_prior_sd);

  to_vector(s0) ~ std_normal();
  to_vector(b_raw) ~ std_normal();
  to_vector(eps) ~ std_normal();

  if (prior_only == 0) {
    target += reduce_sum_static(partial_sum, pid, grainsize,
                                K, step_start, obs_start, obs_count, h,
                                obs_node, obs_k, y, obs_ledd, obs_practice,
                                s0, bmat, eps,
                                mu_r, Gamma, Amat, dmat, zmat,
                                C, sigma_xi, a, b, phi,
                                lambda_ledd, gamma_practice,
                                Lk, Uk, ledd_in_mu_U);
  }
}
