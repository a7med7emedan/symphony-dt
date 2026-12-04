// pd_grm: pd_v2 latent dynamics with an item-level graded response model for MDS-UPDRS Part III.
// EXPERIMENTAL. Registered beside pd_v2, which stays frozen and untouched.
//
// The latent process is the pd_v2 process. Over a step of length h (YEARS):
//     s(t+h) = s(t) + h * softplus(r_i + C x(t)) .* xi,   x = inv_logit(s),
//     xi_j   = exp(-0.5 h sigma_xi_j^2 + sqrt(h) sigma_xi_j eps_j),   eps ~ N(0, I_3).
//
// Motor observation model (Samejima, 1969). At a motor visit the trait is
//     eta = a_1 + b_1 s_1 (+ lambda_ledd * ledd when ledd_in_mu_U = 1).
// Item j has discrimination alpha_j and ordered thresholds beta_j1 < ... < beta_j,n_cat-1, and
//     P(Y_j >= c | eta) = inv_logit(alpha_j (eta - beta_jc)),   c = 1 to n_cat - 1.
// This is ordered_logistic(alpha_j eta, alpha_j beta_j) on the categories 1 to n_cat.
// Only the items that were scored enter the likelihood, so a partly completed form still counts.
// The item parameters are anchored so that a_1 and b_1 stay identified: log alpha and the item
// locations delta each sum to zero over items. Item j has thresholds delta_j + d_j, where d_j is
// built from positive gaps and centred to mean zero.
//
// MoCA and SCOPA-AUT keep the pd_bb model: y - L ~ beta_binomial(U - L, p phi, (1 - p) phi),
// with the transient MoCA practice term. phi[1] is MoCA and phi[2] is SCOPA-AUT.
// For motor rows y holds the sum of the scored items. It is kept for reference and is not used.

functions {
  real partial_sum(array[] int slice_i, int start, int end,
                   array[] int K, array[] int step_start, array[] int obs_start,
                   array[] int obs_count, vector h,
                   array[] int obs_node, array[] int obs_k, array[] int y,
                   vector obs_ledd, vector obs_practice,
                   array[] int obs_item_start, array[] int obs_item_count,
                   array[] int item_j, array[] int item_y,
                   matrix s0, matrix bmat, matrix eps,
                   vector mu_r, matrix Gamma, matrix Amat,
                   matrix dmat, matrix zmat,
                   matrix C, vector sigma_xi,
                   vector a, vector b, vector phi,
                   real lambda_ledd, real gamma_practice,
                   vector alpha, matrix beta,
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
        if (k == 1) {
          if (ledd_in_mu_U == 1) linpred += lambda_ledd * obs_ledd[idx];
          for (t in 1:obs_item_count[idx]) {
            int row = obs_item_start[idx] + t;
            int j = item_j[row];
            lp += ordered_logistic_lpmf(item_y[row] + 1 | alpha[j] * linpred, alpha[j] * beta[j]');
          }
        } else {
          real p;
          if (k == 2) {
            p = inv_logit(-linpred + gamma_practice * obs_practice[idx]);
          } else {
            p = inv_logit(linpred);
          }
          // Keep both shape parameters strictly positive when p underflows to 0 or 1.
          p = fmin(fmax(p, 1e-9), 1 - 1e-9);
          lp += beta_binomial_lpmf(y[idx] - Lk[k] | Uk[k] - Lk[k], p * phi[k - 1], (1 - p) * phi[k - 1]);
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
  array[n_obs] int<lower=0> y;          // sum scores; for motor rows, the sum of the scored items

  vector[n_obs] obs_ledd;
  vector<lower=0, upper=1>[n_obs] obs_practice;   // transient MoCA practice weight, zero elsewhere

  int<lower=2> J;                       // number of motor items
  int<lower=3> n_cat;                   // categories per item, scored 0 to n_cat - 1
  int<lower=1> n_item_obs;              // number of scored item responses
  array[n_obs] int<lower=0> obs_item_start;
  array[n_obs] int<lower=0> obs_item_count;
  array[n_item_obs] int<lower=1, upper=J> item_j;
  array[n_item_obs] int<lower=0> item_y;   // item score, 0 to n_cat - 1

  matrix[3, N] dmat;
  matrix[P, N] zmat;

  array[3] int<lower=0> Lk;
  array[3] int<lower=1> Uk;

  real mu_r_prior_mean;
  real<lower=0> mu_r_prior_sd;
  vector[3] a_prior_mean;
  real<lower=0> a_prior_sd;
  real phi_prior_log_mean;              // log-normal prior on the precision phi
  real<lower=0> phi_prior_log_sd;
  real<lower=0> gamma_practice_prior_sd;
  real<lower=0> delta_prior_sd;         // item locations, summing to zero
  real<lower=0> log_alpha_prior_sd;     // log discriminations, summing to zero
  real gap_prior_log_mean;              // log-normal prior on the gaps between thresholds
  real<lower=0> gap_prior_log_sd;
  int<lower=0, upper=1> prior_only;
  int<lower=1> grainsize;
  int<lower=0, upper=1> ledd_in_mu_U;
}

transformed data {
  array[N] int pid;
  for (i in 1:N) pid[i] = i;
  for (idx in 1:n_obs) {
    int k = obs_k[idx];
    if (k == 1 && obs_item_count[idx] == 0) {
      reject("motor row ", idx, " has no scored items");
    }
    if (k != 1 && obs_item_count[idx] != 0) {
      reject("row ", idx, " is not a motor row but has items");
    }
    if (k != 1 && (y[idx] < Lk[k] || y[idx] > Uk[k])) {
      reject("y[", idx, "] = ", y[idx], " lies outside its scale bounds");
    }
  }
  for (t in 1:n_item_obs) {
    if (item_y[t] > n_cat - 1) reject("item_y[", t, "] = ", item_y[t], " exceeds n_cat - 1");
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
  vector<lower=0>[2] phi;               // beta-binomial precision for MoCA and SCOPA-AUT
  real lambda_ledd;
  real gamma_practice;                  // MoCA practice gain on the logit scale

  sum_to_zero_vector[J] delta;          // item locations
  sum_to_zero_vector[J] log_alpha;      // log item discriminations
  matrix<lower=0>[J, n_cat - 2] beta_gap;   // gaps between successive thresholds

  matrix[3, N] s0;
  matrix[3, N] b_raw;
  matrix[3, n_steps] eps;
}

transformed parameters {
  matrix[3, 3] C = rep_matrix(0, 3, 3);
  matrix[3, N] bmat;
  vector[J] alpha = exp(log_alpha);
  matrix[J, n_cat - 1] beta;

  C[1, 1] = c_MM;
  C[2, 1] = c_CM;
  C[2, 2] = c_CC;
  C[2, 3] = c_CN;
  C[3, 1] = c_NM;
  C[3, 3] = c_NN;

  for (j in 1:3) bmat[j] = sigma_r[j] * b_raw[j];

  for (j in 1:J) {
    row_vector[n_cat - 1] d;
    d[1] = 0;
    for (c in 2:(n_cat - 1)) d[c] = d[c - 1] + beta_gap[j, c - 1];
    beta[j] = delta[j] + d - mean(d);
  }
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

  delta ~ normal(0, delta_prior_sd);
  log_alpha ~ normal(0, log_alpha_prior_sd);
  to_vector(beta_gap) ~ lognormal(gap_prior_log_mean, gap_prior_log_sd);

  to_vector(s0) ~ std_normal();
  to_vector(b_raw) ~ std_normal();
  to_vector(eps) ~ std_normal();

  if (prior_only == 0) {
    target += reduce_sum_static(partial_sum, pid, grainsize,
                                K, step_start, obs_start, obs_count, h,
                                obs_node, obs_k, y, obs_ledd, obs_practice,
                                obs_item_start, obs_item_count, item_j, item_y,
                                s0, bmat, eps,
                                mu_r, Gamma, Amat, dmat, zmat,
                                C, sigma_xi, a, b, phi,
                                lambda_ledd, gamma_practice,
                                alpha, beta,
                                Lk, Uk, ledd_in_mu_U);
  }
}
