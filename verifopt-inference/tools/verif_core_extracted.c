
int64_t check_f64_nonneg_le_c(int64_t a, int64_t b) {
  if (INT64_C(0) <= a && (a <= b && b < INT64_C(9218868437227405312))) {
    return INT64_C(1);
  } else {
    return INT64_C(0);
  }
}

int64_t check_tensor_cert_c(int64_t min_e, int64_t max_e, int64_t min_k,
                            int64_t max_k, int64_t exp_max,
                            int64_t has_subnormal, int64_t has_nonfinite,
                            int64_t parse_ok) {
  int64_t neg_emax, lo_after, hi_after;
  if (!(parse_ok == INT64_C(1)) || (!(has_subnormal == INT64_C(0)) || 
                                    !(has_nonfinite == INT64_C(0)))) {
    return INT64_C(0);
  } else {
    if (!(exp_max == INT64_C(30) || exp_max == INT64_C(254))) {
      return INT64_C(0);
    } else {
      if (!(INT64_C(1) <= min_e && (min_e <= max_e && max_e <= exp_max))) {
        return INT64_C(0);
      } else {
        neg_emax = INT64_C(0) - exp_max;
        if (!(neg_emax <= min_k && (min_k <= max_k && max_k <= exp_max))) {
          return INT64_C(0);
        } else {
          lo_after = min_e + min_k;
          hi_after = max_e + max_k;
          if (INT64_C(1) <= lo_after && hi_after <= exp_max) {
            return INT64_C(1);
          } else {
            return INT64_C(0);
          }
        }
      }
    }
  }
}

int64_t check_layer_cert_c(int64_t n_tensors, int64_t parse_ok,
                           int64_t fwd_err_b, int64_t fwd_tol_b,
                           int64_t ortho_err_b, int64_t ortho_tol_b,
                           int64_t q8k_ratio_b, int64_t q8k_tol_b,
                           int64_t mse_before_b, int64_t mse_after_b) {
  if (!(parse_ok == INT64_C(1)) || !(n_tensors > INT64_C(0))) {
    return INT64_C(0);
  } else {
    if (check_f64_nonneg_le_c(fwd_err_b, fwd_tol_b) == INT64_C(1) && 
        (check_f64_nonneg_le_c(ortho_err_b, ortho_tol_b) == INT64_C(1) && 
         (check_f64_nonneg_le_c(q8k_ratio_b, q8k_tol_b) == INT64_C(1) && 
          check_f64_nonneg_le_c(mse_after_b, mse_before_b) == INT64_C(1)))) {
      return INT64_C(1);
    } else {
      return INT64_C(0);
    }
  }
}

int64_t check_global_summary_c(int64_t n_layers, int64_t n_tensors,
                               int64_t n_failed, int64_t sum_before_b,
                               int64_t sum_after_b) {
  if (n_layers > INT64_C(0) && (n_tensors > INT64_C(0) && (n_failed == INT64_C(0) && 
                                                           check_f64_nonneg_le_c(sum_after_b,
                                                           sum_before_b) == INT64_C(1)))) {
    return INT64_C(1);
  } else {
    return INT64_C(0);
  }
}
