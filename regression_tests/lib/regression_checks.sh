#!/usr/bin/env bash

# Shared validation helpers for local regression benchmarks.

REGRESSION_CHECK_MSG=""
REGRESSION_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RICH_ROOT="$(cd "${REGRESSION_ROOT}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

set_check_msg() {
    REGRESSION_CHECK_MSG="$1"
}

has_fatal_markers() {
    local file_path="$1"
    [[ -f "$file_path" ]] || return 1

    grep -Eiq "(UniversalError|Segmentation fault|Floating point exception|core dumped|terminate called|Aborted|stack trace|Error!)" "$file_path"
}

check_no_fatal_markers() {
    local stdout_log="$1"
    local stderr_log="$2"

    if has_fatal_markers "$stdout_log"; then
        set_check_msg "fatal marker found in stdout"
        return 1
    fi
    if has_fatal_markers "$stderr_log"; then
        set_check_msg "fatal marker found in stderr"
        return 1
    fi
    return 0
}

is_nonempty_and_newer() {
    local file_path="$1"
    local start_epoch="$2"
    local file_epoch
    local attempt

    # Retry a few times to tolerate NFS attribute-cache staleness.
    # On shared filesystems the head node may briefly see stale metadata
    # for files written by SLURM compute nodes.
    for attempt in 1 2 3; do
        # Force NFS to re-read the parent directory and file attributes
        ls "$(dirname "$file_path")" > /dev/null 2>&1 || true

        if [[ -s "$file_path" ]]; then
            file_epoch=$(stat -c %Y "$file_path" 2>/dev/null || true)
            if [[ -n "$file_epoch" && "$file_epoch" -ge "$start_epoch" ]]; then
                return 0
            fi
        fi

        [[ "$attempt" -lt 3 ]] && sleep 2
    done

    return 1
}

last_numeric_token() {
    local file_path="$1"
    awk '
        NF {
            for (i = NF; i >= 1; --i) {
                if ($i ~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/) {
                    val = $i
                    break
                }
            }
        }
        END {
            if (val == "") {
                exit 1
            }
            print val
        }
    ' "$file_path"
}

is_finite_number() {
    local value="$1"
    [[ "$value" =~ ^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$ ]] || return 1
    awk -v v="$value" 'BEGIN { if (v == v) exit 0; exit 1 }'
}

check_radiation_direction_sampling_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/radiation_direction_sampling_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale radiation_direction_sampling_metrics.txt"
        return 1
    fi

    local pure_fourth mixed_fourth chi_square voronoi_error omega_error pass_flag
    pure_fourth=$(awk '$1 == "pure_fourth_moment_error" { print $2 }' "$metrics_file")
    mixed_fourth=$(awk '$1 == "max_mixed_fourth_moment_error" { print $2 }' "$metrics_file")
    chi_square=$(awk '$1 == "reduced_chi_square" { print $2 }' "$metrics_file")
    voronoi_error=$(awk '$1 == "max_voronoi_area_rel_error" { print $2 }' "$metrics_file")
    omega_error=$(awk '$1 == "solid_angle_rel_error" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$pure_fourth" || -z "$mixed_fourth" ||
          -z "$chi_square" || -z "$voronoi_error" ||
          -z "$omega_error" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse radiation direction sampling metrics"
        return 1
    fi
    if ! is_finite_number "$pure_fourth" ||
       ! is_finite_number "$mixed_fourth" ||
       ! is_finite_number "$chi_square" ||
       ! is_finite_number "$voronoi_error" ||
       ! is_finite_number "$omega_error"; then
        set_check_msg "radiation direction sampling metrics are not finite"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "radiation angular geometry test reported pass=0"
        return 1
    fi

    set_check_msg "Radiation directions isotropic and observer Voronoi areas valid (pure4=${pure_fourth}, mixed4=${mixed_fourth}, chi2=${chi_square}, voronoi=${voronoi_error})"
    return 0
}

check_sod_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    : "${run_dir}" "${run_start_epoch}"

    local profile_file="${run_dir}/sod_profile.txt"
    local checker_stdout="${run_dir}/sod_check.stdout.log"
    local checker_stderr="${run_dir}/sod_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale sod_profile.txt"
        return 1
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_sod_profile.py" \
        --profile "$profile_file" \
        --rich-root "$RICH_ROOT" \
        --max-density-gof "${SOD_MAX_DENSITY_GOF:-2e-2}" \
        --max-pressure-gof "${SOD_MAX_PRESSURE_GOF:-2e-2}" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Sod exact-profile comparison failed"
        return 1
    fi

    set_check_msg "Sod exact-profile comparison passed"
    return 0
}

check_sedov_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local sedov_profile="${run_dir}/sedov_profile.txt"
    local checker_stdout="${run_dir}/sedov_check.stdout.log"
    local checker_stderr="${run_dir}/sedov_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$sedov_profile" "$run_start_epoch"; then
        set_check_msg "missing or stale sedov_profile.txt"
        return 1
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_sedov_exact.py" \
        --profile "$sedov_profile" \
        --rich-root "$RICH_ROOT" \
        --max-density-rel-l1 "${SEDOV_MAX_DENSITY_REL_L1:-0.50}" \
        --max-pressure-rel-l1 "${SEDOV_MAX_PRESSURE_REL_L1:-0.30}" \
        --max-velocity-rel-l1 "${SEDOV_MAX_VELOCITY_REL_L1:-0.60}" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Sedov exact-ODE comparison failed"
        return 1
    fi

    set_check_msg "Sedov exact-ODE comparison passed"
    return 0
}

check_till_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local time_file="${run_dir}/time.txt"
    local tgas_file="${run_dir}/Tgas.txt"
    local trad_file="${run_dir}/Trad.txt"
    local final_time
    local final_tgas
    local final_trad
    local rel_diff
    local max_temp_rel_diff="${TILL_MAX_TEMP_REL_DIFF:-1e-2}"
    local max_energy_rel_err="${TILL_MAX_ENERGY_REL_ERR:-1e-8}"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    for f in "$time_file" "$tgas_file" "$trad_file"; do
        if ! is_nonempty_and_newer "$f" "$run_start_epoch"; then
            set_check_msg "missing or stale output file: $(basename "$f")"
            return 1
        fi
    done

    if grep -Eiq "(nan|inf)" "$time_file" "$tgas_file" "$trad_file"; then
        set_check_msg "non-finite value marker found in Till outputs"
        return 1
    fi

    final_time=$(last_numeric_token "$time_file") || {
        set_check_msg "could not parse final time"
        return 1
    }
    final_tgas=$(last_numeric_token "$tgas_file") || {
        set_check_msg "could not parse final Tgas"
        return 1
    }
    final_trad=$(last_numeric_token "$trad_file") || {
        set_check_msg "could not parse final Trad"
        return 1
    }

    if ! is_finite_number "$final_time"; then
        set_check_msg "final time is not finite"
        return 1
    fi
    if ! is_finite_number "$final_tgas"; then
        set_check_msg "final Tgas is not finite"
        return 1
    fi
    if ! is_finite_number "$final_trad"; then
        set_check_msg "final Trad is not finite"
        return 1
    fi

    if ! awk -v t="$final_time" 'BEGIN { exit !(t > 0) }'; then
        set_check_msg "final time is not positive"
        return 1
    fi

    rel_diff=$(
        awk -v tg="$final_tgas" -v tr="$final_trad" '
            BEGIN {
                den = (tg > tr ? tg : tr);
                if (den <= 0) den = 1e-99;
                val = (tg > tr ? tg - tr : tr - tg) / den;
                printf "%.12e", val;
            }'
    )

    if ! awk -v r="$rel_diff" -v t="$max_temp_rel_diff" 'BEGIN { exit !(r < t) }'; then
        set_check_msg "Till final Tgas/Trad mismatch: ${rel_diff} >= ${max_temp_rel_diff}"
        return 1
    fi

    # Energy conservation check: |E_final - E_initial| / E_initial below the selected Till threshold.
    local etotal_file="${run_dir}/Etotal.txt"
    if is_nonempty_and_newer "$etotal_file" "$run_start_epoch"; then
        local e_initial
        local e_final
        local energy_rel_err
        e_initial=$(head -n 1 "$etotal_file" | tr -d '[:space:]') || {
            set_check_msg "could not parse initial Etotal"
            return 1
        }
        e_final=$(last_numeric_token "$etotal_file") || {
            set_check_msg "could not parse final Etotal"
            return 1
        }
        if ! is_finite_number "$e_initial" || ! is_finite_number "$e_final"; then
            set_check_msg "Etotal contains non-finite values"
            return 1
        fi
        energy_rel_err=$(
            awk -v ei="$e_initial" -v ef="$e_final" '
                BEGIN {
                    if (ei <= 0) ei = 1e-99;
                    val = (ef > ei ? ef - ei : ei - ef) / ei;
                    printf "%.12e", val;
                }'
        )
        if ! awk -v r="$energy_rel_err" -v t="$max_energy_rel_err" 'BEGIN { exit !(r < t) }'; then
            set_check_msg "Till energy conservation failed: relative error ${energy_rel_err} >= ${max_energy_rel_err}"
            return 1
        fi
        set_check_msg "Till passed: Tgas/Trad rel diff ${rel_diff}, energy rel err ${energy_rel_err}"
    else
        set_check_msg "Till final Tgas/Trad rel diff ${rel_diff} (Etotal.txt not found, energy check skipped)"
    fi
    return 0
}

check_till_mc_case() {
    TILL_MAX_TEMP_REL_DIFF="${TILL_MC_MAX_TEMP_REL_DIFF:-2e-1}" \
    TILL_MAX_ENERGY_REL_ERR="${TILL_MC_MAX_ENERGY_REL_ERR:-5e-2}" \
    check_till_case "$@"
}

check_amr_random_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/amr_random_metrics.txt"
    local mode
    local max_drift
    local threshold
    local max_volume_growth
    local volume_growth_limit
    local pass_flag
    local expected_threshold

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale amr_random_metrics.txt"
        return 1
    fi

    mode=$(awk '$1 == "mode" { print $2 }' "$metrics_file")
    max_drift=$(awk '$1 == "max_drift" { print $2 }' "$metrics_file")
    threshold=$(awk '$1 == "threshold" { print $2 }' "$metrics_file")
    max_volume_growth=$(awk '$1 == "max_volume_growth" { print $2 }' "$metrics_file")
    volume_growth_limit=$(awk '$1 == "volume_growth_limit" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$mode" || -z "$max_drift" || -z "$threshold" ||
          -z "$max_volume_growth" || -z "$volume_growth_limit" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse AMR random metrics"
        return 1
    fi

    if ! is_finite_number "$max_drift"; then
        set_check_msg "amr_random max_drift is not finite"
        return 1
    fi
    if ! is_finite_number "$threshold"; then
        set_check_msg "amr_random threshold is not finite"
        return 1
    fi
    if ! is_finite_number "$max_volume_growth" || ! is_finite_number "$volume_growth_limit"; then
        set_check_msg "amr_random volume growth metric is not finite"
        return 1
    fi
    if ! awk -v l="$volume_growth_limit" 'BEGIN { exit !(l == 3.0) }'; then
        set_check_msg "amr_random expected volume growth limit 3, got ${volume_growth_limit}"
        return 1
    fi
    if [[ "$mode" != "serial" && "$mode" != "mpi" ]]; then
        set_check_msg "amr_random mode must be serial or mpi"
        return 1
    fi
    if [[ "$pass_flag" != "0" && "$pass_flag" != "1" ]]; then
        set_check_msg "amr_random pass flag must be 0 or 1"
        return 1
    fi

    if [[ "$mode" == "serial" ]]; then
        expected_threshold="${AMR_RANDOM_MAX_DRIFT_SERIAL:-1e-8}"
    else
        expected_threshold="${AMR_RANDOM_MAX_DRIFT_MPI:-1e-6}"
    fi

    if ! awk -v d="$max_drift" -v t="$expected_threshold" 'BEGIN { exit !(d <= t) }'; then
        set_check_msg "amr_random max_drift exceeds ${mode} threshold (${max_drift} > ${expected_threshold})"
        return 1
    fi

    if ! awk -v d="$max_drift" -v t="$threshold" 'BEGIN { exit !(d <= t) }'; then
        set_check_msg "amr_random max_drift exceeds test-reported threshold (${max_drift} > ${threshold})"
        return 1
    fi

    if ! awk -v g="$max_volume_growth" -v l="$volume_growth_limit" \
        'BEGIN { exit !(g <= l * (1 + 1e-8)) }'; then
        set_check_msg "amr_random volume growth exceeded limit (${max_volume_growth} > ${volume_growth_limit})"
        return 1
    fi

    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "amr_random test reported pass=0"
        return 1
    fi

    set_check_msg "AMR random drift check passed (${mode}, max_drift=${max_drift})"
    return 0
}

# amr_random with RICH_TEST_INDIVIDUAL_AMR=1 RICH_TEST_PARTIAL_MESH_BEFORE_AMR=1:
# AMR3D::ApplyIndividual on a partial mesh must rebuild from the committed
# generators (context.generator_points), never from the cell centroids the
# context carries as gravity sources; every surviving cell keeps its generator.
check_amr_random_individual_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/amr_random_metrics.txt"
    local mode moved refined removed remap conservation conservation_limit pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale amr_random_metrics.txt"
        return 1
    fi

    mode=$(awk '$1 == "mode" { print $2 }' "$metrics_file")
    moved=$(awk '$1 == "individual_generators_moved" { print $2 }' "$metrics_file")
    refined=$(awk '$1 == "actual_refined" { print $2 }' "$metrics_file")
    removed=$(awk '$1 == "actual_removed" { print $2 }' "$metrics_file")
    remap=$(awk '$1 == "scheduler_remap_valid" { print $2 }' "$metrics_file")
    conservation=$(awk '$1 == "max_conservation_error" { print $2 }' "$metrics_file")
    conservation_limit=$(awk '$1 == "conservation_threshold" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$mode" || -z "$moved" || -z "$refined" || -z "$removed" || -z "$remap" ||
          -z "$conservation" || -z "$conservation_limit" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse individual AMR random metrics"
        return 1
    fi
    if [[ "$mode" != "serial-individual" && "$mode" != "mpi-individual" ]]; then
        set_check_msg "amr_random_individual mode must be serial-individual or mpi-individual, got ${mode}"
        return 1
    fi
    if [[ "$moved" != "0" ]]; then
        set_check_msg "individual AMR moved ${moved} surviving generators (mesh rebuilt from non-generator points)"
        return 1
    fi
    if [[ "$refined" == "0" || "$removed" == "0" ]]; then
        set_check_msg "individual AMR changed no topology (refined=${refined}, removed=${removed})"
        return 1
    fi
    if [[ "$remap" != "1" ]]; then
        set_check_msg "individual AMR scheduler remap invalid"
        return 1
    fi
    if ! is_finite_number "$conservation" ||
       ! awk -v e="$conservation" -v l="$conservation_limit" 'BEGIN { exit !(e <= l) }'; then
        set_check_msg "individual AMR conservation error ${conservation} exceeds ${conservation_limit}"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "amr_random_individual test reported pass=0"
        return 1
    fi

    set_check_msg "individual AMR generator check passed (${mode}, refined=${refined}, removed=${removed})"
    return 0
}

check_amr_neighbor_remove_high_coordinate_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/amr_neighbor_remove_high_coordinate_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale amr_neighbor_remove_high_coordinate_metrics.txt"
        return 1
    fi

    local hull_pass hull_area_error removed_count adjacent_pairs mass_error energy_error momentum_error
    local max_growth growth_limit origin pass_flag
    hull_pass=$(awk '$1 == "convex_hull_pass" { print $2 }' "$metrics_file")
    hull_area_error=$(awk '$1 == "convex_hull_area_error" { print $2 }' "$metrics_file")
    removed_count=$(awk '$1 == "removed_count" { print $2 }' "$metrics_file")
    adjacent_pairs=$(awk '$1 == "adjacent_removed_pairs" { print $2 }' "$metrics_file")
    mass_error=$(awk '$1 == "mass_error" { print $2 }' "$metrics_file")
    energy_error=$(awk '$1 == "energy_error" { print $2 }' "$metrics_file")
    momentum_error=$(awk '$1 == "momentum_error" { print $2 }' "$metrics_file")
    max_growth=$(awk '$1 == "max_volume_growth" { print $2 }' "$metrics_file")
    growth_limit=$(awk '$1 == "volume_growth_limit" { print $2 }' "$metrics_file")
    origin=$(awk '$1 == "coordinate_origin" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ "$pass_flag" != "1" ]] || [[ "$hull_pass" != "1" ]] || \
        ! awk -v n="$removed_count" -v p="$adjacent_pairs" \
        'BEGIN { exit !(n >= 2 && p >= 1) }'; then
        set_check_msg "high-coordinate convex clipping or adjacent simultaneous removal failed"
        return 1
    fi
    for value in "$hull_pass" "$hull_area_error" "$removed_count" "$adjacent_pairs" "$mass_error" \
        "$energy_error" "$momentum_error" \
        "$max_growth" "$growth_limit" "$origin"; do
        if ! is_finite_number "$value"; then
            set_check_msg "non-finite high-coordinate neighboring-removal metric"
            return 1
        fi
    done
    if ! awk -v e="$hull_area_error" 'BEGIN { exit !(e <= 1e-10) }'; then
        set_check_msg "high-coordinate convex-face reconstruction is inaccurate (${hull_area_error})"
        return 1
    fi
    if ! awk -v o="$origin" 'BEGIN { exit !(o >= 1e3) }'; then
        set_check_msg "neighbor-removal test did not exercise high-coordinate geometry"
        return 1
    fi
    if ! awk -v g="$max_growth" -v l="$growth_limit" 'BEGIN { exit !(g <= l * (1 + 1e-8)) }'; then
        set_check_msg "AMR volume growth exceeded limit (${max_growth} > ${growth_limit})"
        return 1
    fi

    set_check_msg "High-coordinate adjacent-pair AMR passed (removed=${removed_count}, pairs=${adjacent_pairs})"
    return 0
}

check_voronoi_volume_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/voronoi_volume_metrics.txt"
    local rel_error
    local pass_flag
    local max_rel_error

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale voronoi_volume_metrics.txt"
        return 1
    fi

    rel_error=$(awk '$1 == "rel_error" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$rel_error" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse voronoi volume metrics"
        return 1
    fi

    if ! is_finite_number "$rel_error"; then
        set_check_msg "voronoi_volume rel_error is not finite"
        return 1
    fi
    if [[ "$pass_flag" != "0" && "$pass_flag" != "1" ]]; then
        set_check_msg "voronoi_volume pass flag must be 0 or 1"
        return 1
    fi

    max_rel_error="${VORONOI_VOLUME_MAX_REL_ERROR:-1e-10}"

    if ! awk -v r="$rel_error" -v t="$max_rel_error" 'BEGIN { exit !(r < t) }'; then
        set_check_msg "voronoi_volume rel_error exceeds threshold (${rel_error} >= ${max_rel_error})"
        return 1
    fi

    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "voronoi_volume test reported pass=0"
        return 1
    fi

    set_check_msg "Voronoi volume check passed (rel_error=${rel_error})"
    return 0
}

check_segmented_hilbert_ownership_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/segmented_hilbert_ownership_metrics.txt"
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale segmented_hilbert_ownership_metrics.txt"
        return 1
    fi
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "segmented_hilbert_ownership reported pass=${pass_flag:-missing}"
        return 1
    fi
    set_check_msg "segmented_hilbert_ownership pass"
    return 0
}

check_suppressed_exchange_ghosts_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/suppressed_exchange_ghosts_metrics.txt"
    local pass_flag
    local mode
    local key
    local value

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale suppressed_exchange_ghosts_metrics.txt"
        return 1
    fi

    mode=$(awk '$1 == "mode" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    if [[ -z "$mode" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse suppressed exchange ghost metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "suppressed_exchange_ghosts reported pass=${pass_flag}"
        return 1
    fi

    for key in exchanged_volume_mismatches suppressed_volume_mismatches suppressed_again_volume_mismatches; do
        value=$(awk -v k="$key" '$1 == k { print $2 }' "$metrics_file")
        if [[ "$value" != "0" ]]; then
            set_check_msg "suppressed_exchange_ghosts ${key}=${value} (expected 0)"
            return 1
        fi
    done
    for key in suppressed_max_volume_rel_error suppressed_again_max_volume_rel_error; do
        value=$(awk -v k="$key" '$1 == k { print $2 }' "$metrics_file")
        if ! is_finite_number "$value"; then
            set_check_msg "suppressed_exchange_ghosts ${key} is not finite"
            return 1
        fi
        if ! awk -v r="$value" -v t="${SUPPRESSED_EXCHANGE_MAX_VOLUME_REL_ERROR:-1e-8}" 'BEGIN { exit !(r < t) }'; then
            set_check_msg "suppressed_exchange_ghosts ${key} exceeds threshold (${value})"
            return 1
        fi
    done

    # The MPI run must actually switch the ghost-query routing to the
    # position-based agent; otherwise the case did not exercise the fix.
    if [[ "$mode" == "mpi" ]] && ! grep -q "routing sphere-rank queries by actual point positions" "$stdout_log"; then
        set_check_msg "suppressed_exchange_ghosts did not switch to position-based ghost routing"
        return 1
    fi

    set_check_msg "owned cells match the serial reference after suppressed-exchange rebuilds"
    return 0
}

check_lane_self_gravity_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/lane_gravity_metrics.txt"
    local final_metric
    local pass_flag
    local max_metric

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale lane_gravity_metrics.txt"
        return 1
    fi

    final_metric=$(awk '$1 == "final_metric" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$final_metric" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse lane self-gravity metrics"
        return 1
    fi

    if ! is_finite_number "$final_metric"; then
        set_check_msg "lane_self_gravity final_metric is not finite"
        return 1
    fi
    if [[ "$pass_flag" != "0" && "$pass_flag" != "1" ]]; then
        set_check_msg "lane_self_gravity pass flag must be 0 or 1"
        return 1
    fi

    max_metric="${LANE_GRAVITY_MAX_METRIC:-4e-2}"

    if ! awk -v m="$final_metric" -v t="$max_metric" 'BEGIN { am = (m < 0 ? -m : m); exit !(am < t) }'; then
        set_check_msg "lane_self_gravity |final_metric| exceeds threshold (${final_metric}, threshold ${max_metric})"
        return 1
    fi

    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "lane_self_gravity test reported pass=0"
        return 1
    fi

    set_check_msg "Lane self-gravity equilibrium check passed (final_metric=${final_metric})"
    return 0
}

check_lane_self_gravity_fmm_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/lane_gravity_metrics.txt"
    local final_metric
    local pass_flag
    local max_metric

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale lane_gravity_metrics.txt"
        return 1
    fi

    final_metric=$(awk '$1 == "final_metric" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$final_metric" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse lane self-gravity FMM metrics"
        return 1
    fi

    if ! is_finite_number "$final_metric"; then
        set_check_msg "lane_self_gravity_fmm final_metric is not finite"
        return 1
    fi
    if [[ "$pass_flag" != "0" && "$pass_flag" != "1" ]]; then
        set_check_msg "lane_self_gravity_fmm pass flag must be 0 or 1"
        return 1
    fi

    max_metric="${LANE_GRAVITY_FMM_MAX_METRIC:-${LANE_GRAVITY_MAX_METRIC:-4e-2}}"

    if ! awk -v m="$final_metric" -v t="$max_metric" 'BEGIN { am = (m < 0 ? -m : m); exit !(am < t) }'; then
        set_check_msg "lane_self_gravity_fmm |final_metric| exceeds threshold (${final_metric}, threshold ${max_metric})"
        return 1
    fi

    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "lane_self_gravity_fmm test reported pass=0"
        return 1
    fi

    set_check_msg "Lane self-gravity FMM equilibrium check passed (final_metric=${final_metric})"
    return 0
}

check_mach2_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local profile_file="${run_dir}/mach2_profile.txt"
    local checker_stdout="${run_dir}/mach2_check.stdout.log"
    local checker_stderr="${run_dir}/mach2_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale mach2_profile.txt"
        return 1
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_mach2_profile.py" \
        --profile "$profile_file" \
        --rich-root "$RICH_ROOT" \
        --time 0.01 \
        --max-density-rel-l1 "${MACH2_MAX_DENSITY_REL_L1:-0.025}" \
        --max-temperature-rel-l1 "${MACH2_MAX_TEMPERATURE_REL_L1:-0.025}" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Mach2 radiative shock profile comparison failed"
        return 1
    fi

    set_check_msg "Mach2 radiative shock profile comparison passed"
    return 0
}

check_eulerian_diffusion_freefree_case_common() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local figure_suffix="$5"
    local profile_file="${run_dir}/temperature_profile.txt"
    local shock_file="${run_dir}/shock_position.txt"
    local checker_stdout="${run_dir}/freefree_check.stdout.log"
    local checker_stderr="${run_dir}/freefree_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale temperature_profile.txt"
        return 1
    fi

    if ! is_nonempty_and_newer "$shock_file" "$run_start_epoch"; then
        set_check_msg "missing or stale shock_position.txt"
        return 1
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_eulerian_diffusion_freefree_1d.py" \
        --profile "$profile_file" \
        --output-dir "$run_dir" \
        --figure-suffix "$figure_suffix" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "free-free 1D profile validation/plot generation failed"
        return 1
    fi

    if ! is_nonempty_and_newer "${run_dir}/temperature_vs_x${figure_suffix}.png" "$run_start_epoch"; then
        set_check_msg "temperature_vs_x${figure_suffix}.png missing or stale after checker"
        return 1
    fi

    if ! is_nonempty_and_newer "${run_dir}/trad_vs_x${figure_suffix}.png" "$run_start_epoch"; then
        set_check_msg "trad_vs_x${figure_suffix}.png missing or stale after checker"
        return 1
    fi

    if ! is_nonempty_and_newer "${run_dir}/velocity_vs_x${figure_suffix}.png" "$run_start_epoch"; then
        set_check_msg "velocity_vs_x${figure_suffix}.png missing or stale after checker"
        return 1
    fi

    set_check_msg "free-free 1D profile valid and temperature/trad/velocity plots generated (${figure_suffix:-default})"
    return 0
}

check_eulerian_diffusion_freefree_1d_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    check_eulerian_diffusion_freefree_case_common "$run_dir" "$run_start_epoch" "$stdout_log" "$stderr_log" ""
}

check_eulerian_diffusion_freefree_subcase() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    check_eulerian_diffusion_freefree_case_common "$run_dir" "$run_start_epoch" "$stdout_log" "$stderr_log" ""
}

check_eulerian_diffusion_freefree_1d_32_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    check_eulerian_diffusion_freefree_case_common "$run_dir" "$run_start_epoch" "$stdout_log" "$stderr_log" "_32"
}

check_eulerian_diffusion_freefree_1d_32_limited_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    check_eulerian_diffusion_freefree_case_common "$run_dir" "$run_start_epoch" "$stdout_log" "$stderr_log" "_32_limited"
}

check_eulerian_diffusion_freefree_suite_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"

    local compare_dir="$run_dir"
    local cases_root
    cases_root="$(dirname "$run_dir")"

    local profile_512="${cases_root}/eulerian_diffusion_freefree_1d/temperature_profile.txt"
    local profile_512_limited="${cases_root}/eulerian_diffusion_freefree_1d_512_limited/temperature_profile.txt"
    local profile_32="${cases_root}/eulerian_diffusion_freefree_1d_32/temperature_profile.txt"
    local profile_32_limited="${cases_root}/eulerian_diffusion_freefree_1d_32_limited/temperature_profile.txt"

    local compare_tgas="${compare_dir}/temperature_vs_x_compare_512_512_limited_32_32_limited.png"
    local compare_trad="${compare_dir}/trad_vs_x_compare_512_512_limited_32_32_limited.png"
    local compare_density="${compare_dir}/density_vs_x_compare_512_512_limited_32_32_limited.png"
    local compare_velocity="${compare_dir}/velocity_vs_x_compare_512_512_limited_32_32_limited.png"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    for f in \
        "$profile_512" \
        "$profile_512_limited" \
        "$profile_32" \
        "$profile_32_limited"; do
        if [[ ! -s "$f" ]]; then
            set_check_msg "missing dependency output: ${f}"
            return 1
        fi
    done

    for f in \
        "$compare_tgas" \
        "$compare_trad" \
        "$compare_density" \
        "$compare_velocity"; do
        if ! is_nonempty_and_newer "$f" "$run_start_epoch"; then
            set_check_msg "missing or stale output: ${f}"
            return 1
        fi
    done

    set_check_msg "free-free aggregate generated 4-way comparison figures"
    return 0
}

check_eulerian_diffusion_freefree_multigroup_suite_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"

    local compare_dir="$run_dir"
    local cases_root
    cases_root="$(dirname "$run_dir")"

    local profile_512="${cases_root}/eulerian_diffusion_freefree_multigroup_1d/temperature_profile.txt"
    local profile_512_limited="${cases_root}/eulerian_diffusion_freefree_multigroup_1d_512_limited/temperature_profile.txt"
    local profile_32="${cases_root}/eulerian_diffusion_freefree_multigroup_1d_32/temperature_profile.txt"
    local profile_32_limited="${cases_root}/eulerian_diffusion_freefree_multigroup_1d_32_limited/temperature_profile.txt"

    local compare_tgas="${compare_dir}/temperature_vs_x_compare_mg32_512_512_limited_32_32_limited.png"
    local compare_trad="${compare_dir}/trad_vs_x_compare_mg32_512_512_limited_32_32_limited.png"
    local compare_density="${compare_dir}/density_vs_x_compare_mg32_512_512_limited_32_32_limited.png"
    local compare_velocity="${compare_dir}/velocity_vs_x_compare_mg32_512_512_limited_32_32_limited.png"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    for f in \
        "$profile_512" \
        "$profile_512_limited" \
        "$profile_32" \
        "$profile_32_limited"; do
        if [[ ! -s "$f" ]]; then
            set_check_msg "missing dependency output: ${f}"
            return 1
        fi
    done

    for f in \
        "$compare_tgas" \
        "$compare_trad" \
        "$compare_density" \
        "$compare_velocity"; do
        if ! is_nonempty_and_newer "$f" "$run_start_epoch"; then
            set_check_msg "missing or stale output: ${f}"
            return 1
        fi
    done

    set_check_msg "multigroup free-free aggregate generated 4-way comparison figures"
    return 0
}

check_marshak_wave_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local profile_file="${run_dir}/marshak_profile.txt"
    local problem_file="${run_dir}/problem_number.txt"
    local checker_stdout="${run_dir}/marshak_check.stdout.log"
    local checker_stderr="${run_dir}/marshak_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale marshak_profile.txt"
        return 1
    fi

    if [[ ! -f "$problem_file" ]]; then
        set_check_msg "missing problem_number.txt"
        return 1
    fi

    local prob_num
    prob_num=$(cat "$problem_file" | tr -d '[:space:]')

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_marshak_wave.py" \
        --problem "$prob_num" \
        --profile "$profile_file" \
        --max-tgas-rel-l1 "${MARSHAK_MAX_TGAS_REL_L1:-1e-2}" \
        --max-trad-rel-l1 "${MARSHAK_MAX_TRAD_REL_L1:-1e-2}" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Marshak wave problem ${prob_num} profile comparison failed"
        return 1
    fi

    set_check_msg "Marshak wave problem ${prob_num} profile comparison passed"
    return 0
}

check_spherical_collapse_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/collapse_metrics.txt"
    local max_density_scatter
    local max_velocity_scatter
    local max_tangential_velocity_rms
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale collapse_metrics.txt"
        return 1
    fi

    max_density_scatter=$(awk '$1 == "max_density_scatter" { print $2 }' "$metrics_file")
    max_velocity_scatter=$(awk '$1 == "max_velocity_scatter" { print $2 }' "$metrics_file")
    max_tangential_velocity_rms=$(awk '$1 == "max_tangential_velocity_rms" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$max_density_scatter" || -z "$max_velocity_scatter" ||
          -z "$max_tangential_velocity_rms" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse spherical collapse metrics"
        return 1
    fi

    if ! is_finite_number "$max_density_scatter"; then
        set_check_msg "spherical_collapse max_density_scatter is not finite"
        return 1
    fi
    if ! is_finite_number "$max_velocity_scatter"; then
        set_check_msg "spherical_collapse max_velocity_scatter is not finite"
        return 1
    fi
    if ! is_finite_number "$max_tangential_velocity_rms"; then
        set_check_msg "spherical_collapse max_tangential_velocity_rms is not finite"
        return 1
    fi
    if [[ "$pass_flag" != "0" && "$pass_flag" != "1" ]]; then
        set_check_msg "spherical_collapse pass flag must be 0 or 1"
        return 1
    fi

    local max_scatter="${COLLAPSE_MAX_DENSITY_SCATTER:-1e-4}"

    if ! awk -v d="$max_density_scatter" -v t="$max_scatter" 'BEGIN { exit !(d <= t) }'; then
        set_check_msg "spherical_collapse max_density_scatter exceeds threshold (${max_density_scatter} > ${max_scatter})"
        return 1
    fi

    local max_vel_scatter="${COLLAPSE_MAX_VELOCITY_SCATTER:-1e-4}"

    if ! awk -v v="$max_velocity_scatter" -v t="$max_vel_scatter" 'BEGIN { exit !(v <= t) }'; then
        set_check_msg "spherical_collapse max_velocity_scatter exceeds threshold (${max_velocity_scatter} > ${max_vel_scatter})"
        return 1
    fi

    local max_tangential="${COLLAPSE_MAX_TANGENTIAL_VELOCITY_RMS:-1e-4}"
    if ! awk -v v="$max_tangential_velocity_rms" -v t="$max_tangential" 'BEGIN { exit !(v <= t) }'; then
        set_check_msg "spherical_collapse max_tangential_velocity_rms exceeds threshold (${max_tangential_velocity_rms} > ${max_tangential})"
        return 1
    fi

    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "spherical_collapse test reported pass=0"
        return 1
    fi

    set_check_msg "Spherical collapse symmetry check passed (density_scatter=${max_density_scatter}, velocity_scatter=${max_velocity_scatter}, tangential_rms=${max_tangential_velocity_rms})"
    return 0
}

check_spherical_collapse_perturbed_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/collapse_perturbed_metrics.txt"
    local reached_target
    local injected_amplitude
    local initial_amplitude
    local initial_amplitude_error
    local initial_amplitude_tolerance
    local measured_shock_radius
    local target_shock_radius
    local velocity_amplitude
    local minimum_imprint
    local retained_fraction
    local perturbation_evaluations
    local mass_drift
    local energy_drift
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale collapse_perturbed_metrics.txt"
        return 1
    fi

    reached_target=$(awk '$1 == "reached_target_shock" { print $2 }' "$metrics_file")
    injected_amplitude=$(awk '$1 == "injected_velocity_y33_amplitude" { print $2 }' "$metrics_file")
    initial_amplitude=$(awk '$1 == "measured_initial_velocity_y33_amplitude" { print $2 }' "$metrics_file")
    initial_amplitude_error=$(awk '$1 == "initial_amplitude_error" { print $2 }' "$metrics_file")
    initial_amplitude_tolerance=$(awk '$1 == "initial_amplitude_tolerance" { print $2 }' "$metrics_file")
    measured_shock_radius=$(awk '$1 == "measured_shock_radius" { print $2 }' "$metrics_file")
    target_shock_radius=$(awk '$1 == "target_shock_radius" { print $2 }' "$metrics_file")
    velocity_amplitude=$(awk '$1 == "shock_velocity_y33_amplitude" { print $2 }' "$metrics_file")
    minimum_imprint=$(awk '$1 == "minimum_retained_imprint" { print $2 }' "$metrics_file")
    retained_fraction=$(awk '$1 == "retained_velocity_fraction" { print $2 }' "$metrics_file")
    perturbation_evaluations=$(awk '$1 == "perturbation_evaluation_count" { print $2 }' "$metrics_file")
    mass_drift=$(awk '$1 == "max_mass_relative_drift" { print $2 }' "$metrics_file")
    energy_drift=$(awk '$1 == "max_energy_relative_drift" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$reached_target" || -z "$injected_amplitude" ||
          -z "$initial_amplitude" || -z "$initial_amplitude_error" ||
          -z "$initial_amplitude_tolerance" || -z "$measured_shock_radius" ||
          -z "$target_shock_radius" || -z "$velocity_amplitude" ||
          -z "$minimum_imprint" || -z "$retained_fraction" ||
          -z "$perturbation_evaluations" || -z "$mass_drift" ||
          -z "$energy_drift" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse perturbed spherical collapse metrics"
        return 1
    fi

    for value in "$injected_amplitude" "$initial_amplitude" \
                 "$initial_amplitude_error" "$initial_amplitude_tolerance" \
                 "$measured_shock_radius" "$target_shock_radius" \
                 "$velocity_amplitude" "$minimum_imprint" \
                 "$retained_fraction" "$perturbation_evaluations" \
                 "$mass_drift" "$energy_drift"; do
        if ! is_finite_number "$value"; then
            set_check_msg "perturbed spherical collapse metric is not finite"
            return 1
        fi
    done

    if [[ "$reached_target" != "1" ]]; then
        set_check_msg "perturbed spherical collapse did not reach the target shock radius"
        return 1
    fi
    if ! awk -v e="$initial_amplitude_error" -v t="$initial_amplitude_tolerance" \
        'BEGIN { exit !(e <= t) }'; then
        set_check_msg "Y33 injection mismatch (requested=${injected_amplitude}, measured=${initial_amplitude})"
        return 1
    fi
    if ! awk -v r="$measured_shock_radius" -v t="$target_shock_radius" \
        'BEGIN { exit !(r <= t) }'; then
        set_check_msg "perturbed spherical collapse stopped before shock radius ${target_shock_radius}"
        return 1
    fi
    if ! awk -v a="$velocity_amplitude" -v t="$minimum_imprint" \
        'BEGIN { exit !(a >= t) }'; then
        set_check_msg "Y33 velocity imprint was erased (${velocity_amplitude} < ${minimum_imprint})"
        return 1
    fi
    if ! awk -v n="$perturbation_evaluations" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "perturbed spherical operator was not evaluated"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "perturbed spherical collapse test reported pass=0"
        return 1
    fi

    set_check_msg "Perturbed spherical collapse retained Y33 velocity imprint (amplitude=${velocity_amplitude}, fraction=${retained_fraction}, shock_r=${measured_shock_radius})"
    return 0
}

check_spherical_shock_sensor_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/spherical_shock_sensor_metrics.txt"
    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale spherical_shock_sensor_metrics.txt"
        return 1
    fi

    local upstream downstream scalar smooth closure_weight closure_error smooth_order pass_flag
    upstream=$(awk '$1 == "max_upstream_shock_weight" { print $2 }' "$metrics_file")
    downstream=$(awk '$1 == "max_downstream_added_shock_weight" { print $2 }' "$metrics_file")
    scalar=$(awk '$1 == "max_downstream_scalar_reference_error" { print $2 }' "$metrics_file")
    smooth=$(awk '$1 == "max_smooth_compression_added_shock_weight" { print $2 }' "$metrics_file")
    closure_weight=$(awk '$1 == "max_eos_closure_added_shock_weight" { print $2 }' "$metrics_file")
    closure_error=$(awk '$1 == "max_eos_closure_monotonicity_error" { print $2 }' "$metrics_file")
    smooth_order=$(awk '$1 == "min_smooth_limited_order" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    if [[ -z "$upstream" || -z "$downstream" || -z "$scalar" || -z "$smooth" ||
          -z "$closure_weight" ||
          -z "$closure_error" || -z "$smooth_order" || -z "$pass_flag" ]] ||
       ! is_finite_number "$upstream" || ! is_finite_number "$downstream" ||
       ! is_finite_number "$scalar" || ! is_finite_number "$smooth" ||
       ! is_finite_number "$closure_weight" ||
       ! is_finite_number "$closure_error" || ! is_finite_number "$smooth_order"; then
        set_check_msg "failed to parse spherical shock sensor metrics"
        return 1
    fi
    if ! awk -v x="$upstream" 'BEGIN { exit !(x >= 0.99) }'; then
        set_check_msg "upstream shock weight is below 0.99"
        return 1
    fi
    if ! awk -v x="$downstream" 'BEGIN { exit !(x <= 1e-12) }'; then
        set_check_msg "downstream added shock weight exceeds 1e-12"
        return 1
    fi
    if ! awk -v x="$scalar" 'BEGIN { exit !(x <= 1e-12) }'; then
        set_check_msg "downstream scalar states differ from base-limiter reference"
        return 1
    fi
    if ! awk -v x="$smooth" 'BEGIN { exit !(x <= 1e-12) }'; then
        set_check_msg "smooth compression activated added shock limiting"
        return 1
    fi
    if ! awk -v x="$closure_weight" 'BEGIN { exit !(x <= 1e-12) }'; then
        set_check_msg "EOS base-limiter case activated added shock limiting"
        return 1
    fi
    if ! awk -v x="$closure_error" 'BEGIN { exit !(x <= 1e-12) }'; then
        set_check_msg "EOS-derived face state violates local monotonicity"
        return 1
    fi
    if ! awk -v x="$smooth_order" 'BEGIN { exit !(x >= 1.8) }'; then
        set_check_msg "smooth limited spherical interpolation order is below 1.8"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "spherical shock sensor test reported pass=0"
        return 1
    fi
    set_check_msg "Spherical shock sensor checks passed"
    return 0
}

check_spherical_symmetry_tools_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/spherical_symmetry_tools_metrics.txt"
    local pass_flag
    local flux_flag
    local update_flag
    local angular_flux_flag
    local angular_update_flag
    local angular_recenter_flag
    local angular_avg_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale spherical_symmetry_tools_metrics.txt"
        return 1
    fi

    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    flux_flag=$(awk '$1 == "spherical_momentum_flux_ok" { print $2 }' "$metrics_file")
    update_flag=$(awk '$1 == "spherical_momentum_update_ok" { print $2 }' "$metrics_file")
    angular_flux_flag=$(awk '$1 == "angular_momentum_flux_ok" { print $2 }' "$metrics_file")
    angular_update_flag=$(awk '$1 == "angular_momentum_update_ok" { print $2 }' "$metrics_file")
    angular_recenter_flag=$(awk '$1 == "angular_momentum_recenter_ok" { print $2 }' "$metrics_file")
    angular_avg_flag=$(awk '$1 == "angular_momentum_avg_ok" { print $2 }' "$metrics_file")
    if [[ "$pass_flag" != "1" || "$flux_flag" != "1" || "$update_flag" != "1" ||
        "$angular_flux_flag" != "1" || "$angular_update_flag" != "1" ||
        "$angular_recenter_flag" != "1" || "$angular_avg_flag" != "1" ]]; then
        set_check_msg "spherical_symmetry_tools reported failure"
        return 1
    fi

    set_check_msg "spherical_symmetry_tools metrics passed"
    return 0
}

check_gresho_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local profile_file="${run_dir}/gresho_profile.txt"
    local test_type_file="${run_dir}/test_type.txt"
    local checker_stdout="${run_dir}/gresho_check.stdout.log"
    local checker_stderr="${run_dir}/gresho_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale gresho_profile.txt"
        return 1
    fi

    local test_type="euler"
    if [[ -f "$test_type_file" ]]; then
        test_type=$(cat "$test_type_file" | tr -d '[:space:]')
    fi

    local max_l1
    if [[ "$test_type" == "lagrangian" ]]; then
        max_l1="${GRESHO_LAGRANGIAN_MAX_L1:-0.05}"
    else
        max_l1="${GRESHO_EULER_MAX_L1:-0.1}"
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_gresho_profile.py" \
        --profile "$profile_file" \
        --max-vtheta-rel-l1 "$max_l1" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Gresho vortex (${test_type}) profile comparison failed"
        return 1
    fi

    set_check_msg "Gresho vortex (${test_type}) profile comparison passed"
    return 0
}

check_densmore2012_mc_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local profile_file="${run_dir}/densmore2012_mc_profile.txt"
    local reference_file="${REGRESSION_ROOT}/cases/densmore2012_mc/data/densmore2012_fig4_mc.csv"
    local checker_stdout="${run_dir}/densmore2012_mc_check.stdout.log"
    local checker_stderr="${run_dir}/densmore2012_mc_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale densmore2012_mc_profile.txt"
        return 1
    fi

    if [[ ! -f "$reference_file" ]]; then
        set_check_msg "missing reference file: ${reference_file}"
        return 1
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_densmore2012_mc.py" \
        --profile "$profile_file" \
        --reference "$reference_file" \
        --max-tgas-l1 "${DENSMORE2012_MC_MAX_TGAS_L1:-0.05}" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Densmore 2012 MC gas temperature comparison failed"
        return 1
    fi

    set_check_msg "Densmore 2012 MC gas temperature comparison passed"
    return 0
}

check_densmore2012_mc_ddmc_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local profile_file="${run_dir}/densmore2012_mc_ddmc_profile.txt"
    local reference_file="${REGRESSION_ROOT}/cases/densmore2012_mc/data/densmore2012_fig4_mc.csv"
    local checker_stdout="${run_dir}/densmore2012_mc_ddmc_check.stdout.log"
    local checker_stderr="${run_dir}/densmore2012_mc_ddmc_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale densmore2012_mc_ddmc_profile.txt"
        return 1
    fi

    if [[ ! -f "$reference_file" ]]; then
        set_check_msg "missing reference file: ${reference_file}"
        return 1
    fi

    # DDMC has a small additional interface/statistical error relative to the
    # pure-MC variant.  Keep its independently configurable envelope above the
    # two reproducible ~0.0534-keV L1 results while retaining a narrow bound.
    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_densmore2012_mc.py" \
        --profile "$profile_file" \
        --reference "$reference_file" \
        --max-tgas-l1 "${DENSMORE2012_MC_DDMC_MAX_TGAS_L1:-0.06}" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Densmore 2012 MC+DDMC gas temperature comparison failed"
        return 1
    fi

    set_check_msg "Densmore 2012 MC+DDMC gas temperature comparison passed"
    return 0
}

check_densmore2012_mc_serial_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local profile_file="${run_dir}/densmore2012_mc_serial_profile.txt"
    local reference_file="${REGRESSION_ROOT}/cases/densmore2012_mc/data/densmore2012_fig4_mc.csv"
    local checker_stdout="${run_dir}/densmore2012_mc_serial_check.stdout.log"
    local checker_stderr="${run_dir}/densmore2012_mc_serial_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale densmore2012_mc_serial_profile.txt"
        return 1
    fi

    if [[ ! -f "$reference_file" ]]; then
        set_check_msg "missing reference file: ${reference_file}"
        return 1
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_densmore2012_mc.py" \
        --profile "$profile_file" \
        --reference "$reference_file" \
        --max-tgas-l1 "${DENSMORE2012_MC_SERIAL_MAX_TGAS_L1:-0.05}" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Densmore 2012 serial MC+RW gas temperature comparison failed"
        return 1
    fi

    set_check_msg "Densmore 2012 serial MC+RW gas temperature comparison passed"
    return 0
}

check_yee_vortex_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local profile_file="${run_dir}/vortex_profile.txt"
    local checker_stdout="${run_dir}/vortex_check.stdout.log"
    local checker_stderr="${run_dir}/vortex_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$profile_file" "$run_start_epoch"; then
        set_check_msg "missing or stale vortex_profile.txt"
        return 1
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_yee_vortex.py" \
        --profile "$profile_file" \
        --max-density-l1 "${YEE_VORTEX_MAX_DENSITY_L1:-0.05}" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Yee isentropic vortex density L1 check failed"
        return 1
    fi

    set_check_msg "Yee isentropic vortex density L1 check passed"
    return 0
}

check_spherical_gauss_linear_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/gauss_linear_metrics.txt"
    local scalar_err
    local vel_err
    local faces_checked

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale gauss_linear_metrics.txt"
        return 1
    fi

    scalar_err=$(awk '$1 == "scalar_max_rel_error" { print $2 }' "$metrics_file")
    vel_err=$(awk '$1 == "velocity_max_rel_error" { print $2 }' "$metrics_file")
    faces_checked=$(awk '$1 == "faces_checked" { print $2 }' "$metrics_file")

    if [[ -z "$scalar_err" || -z "$vel_err" || -z "$faces_checked" ]]; then
        set_check_msg "failed to parse spherical gauss linear metrics"
        return 1
    fi

    if ! is_finite_number "$scalar_err"; then
        set_check_msg "scalar_max_rel_error is not finite"
        return 1
    fi
    if ! is_finite_number "$vel_err"; then
        set_check_msg "velocity_max_rel_error is not finite"
        return 1
    fi

    local max_scalar="${GAUSS_LINEAR_MAX_SCALAR_REL:-1e-8}"
    local max_vel="${GAUSS_LINEAR_MAX_VEL_REL:-0.1}"

    if ! awk -v e="$scalar_err" -v t="$max_scalar" 'BEGIN { exit !(e < t) }'; then
        set_check_msg "scalar_max_rel_error exceeds threshold (${scalar_err} >= ${max_scalar})"
        return 1
    fi

    if ! awk -v e="$vel_err" -v t="$max_vel" 'BEGIN { exit !(e < t) }'; then
        set_check_msg "velocity_max_rel_error exceeds threshold (${vel_err} >= ${max_vel})"
        return 1
    fi

    if ! awk -v n="$faces_checked" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "no faces were checked"
        return 1
    fi

    local cart_scalar_err
    local cart_vel_err
    cart_scalar_err=$(awk '$1 == "cart_scalar_max_rel_error" { print $2 }' "$metrics_file")
    cart_vel_err=$(awk '$1 == "cart_velocity_max_rel_error" { print $2 }' "$metrics_file")

    if [[ -z "$cart_scalar_err" || -z "$cart_vel_err" ]]; then
        set_check_msg "failed to parse Cartesian gauss linear metrics"
        return 1
    fi

    if ! is_finite_number "$cart_scalar_err"; then
        set_check_msg "cart_scalar_max_rel_error is not finite"
        return 1
    fi
    if ! is_finite_number "$cart_vel_err"; then
        set_check_msg "cart_velocity_max_rel_error is not finite"
        return 1
    fi

    if ! awk -v s="$scalar_err" -v c="$cart_scalar_err" 'BEGIN { exit !(s < c) }'; then
        set_check_msg "spherical scalar error not less than Cartesian (${scalar_err} >= ${cart_scalar_err})"
        return 1
    fi

    set_check_msg "Spherical Gauss linear test passed (sph_scalar_rel=${scalar_err}, cart_scalar_rel=${cart_scalar_err}, sph_vel_rel=${vel_err}, cart_vel_rel=${cart_vel_err}, faces=${faces_checked})"
    return 0
}

check_spherical_gauss_tangential_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/spherical_gauss_tangential_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale spherical_gauss_tangential_metrics.txt"
        return 1
    fi

    local max_abs max_rel faces pass_flag
    max_abs=$(awk '$1 == "sph_tangential_velocity_max_abs" { print $2 }' "$metrics_file")
    max_rel=$(awk '$1 == "sph_tangential_velocity_max_rel" { print $2 }' "$metrics_file")
    faces=$(awk '$1 == "faces_checked" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$max_abs" || -z "$max_rel" || -z "$faces" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse spherical tangential metrics"
        return 1
    fi
    if ! is_finite_number "$max_abs" || ! is_finite_number "$max_rel"; then
        set_check_msg "spherical tangential metrics are not finite"
        return 1
    fi
    if ! awk -v n="$faces" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "spherical tangential checked zero faces"
        return 1
    fi

	local max_abs_allowed="${SPH_TANGENTIAL_MAX_ABS:-1e-8}"
	if ! awk -v e="$max_abs" -v t="$max_abs_allowed" 'BEGIN { exit !(e < t) }'; then
		set_check_msg "spherical tangential abs error too large: ${max_abs} >= ${max_abs_allowed}"
		return 1
	fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "spherical tangential test reported pass=0"
        return 1
    fi

    set_check_msg "Spherical tangential face-basis check passed (abs=${max_abs}, rel=${max_rel})"
    return 0
}

check_cartesian_gauss_linear_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/cart_gauss_linear_metrics.txt"
    local cart_scalar_err
    local cart_vel_err
    local faces_checked

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale cart_gauss_linear_metrics.txt"
        return 1
    fi

    cart_scalar_err=$(awk '$1 == "cart_scalar_max_rel_error" { print $2 }' "$metrics_file")
    cart_vel_err=$(awk '$1 == "cart_velocity_max_rel_error" { print $2 }' "$metrics_file")
    faces_checked=$(awk '$1 == "faces_checked" { print $2 }' "$metrics_file")

    if [[ -z "$cart_scalar_err" || -z "$cart_vel_err" || -z "$faces_checked" ]]; then
        set_check_msg "failed to parse Cartesian gauss linear metrics"
        return 1
    fi

    if ! is_finite_number "$cart_scalar_err"; then
        set_check_msg "cart_scalar_max_rel_error is not finite"
        return 1
    fi
    if ! is_finite_number "$cart_vel_err"; then
        set_check_msg "cart_velocity_max_rel_error is not finite"
        return 1
    fi

    local max_scalar="${CART_GAUSS_LINEAR_MAX_SCALAR_REL:-1e-6}"
    local max_vel="${CART_GAUSS_LINEAR_MAX_VEL_REL:-0.1}"

    if ! awk -v e="$cart_scalar_err" -v t="$max_scalar" 'BEGIN { exit !(e < t) }'; then
        set_check_msg "cart_scalar_max_rel_error exceeds threshold (${cart_scalar_err} >= ${max_scalar})"
        return 1
    fi

    if ! awk -v e="$cart_vel_err" -v t="$max_vel" 'BEGIN { exit !(e < t) }'; then
        set_check_msg "cart_velocity_max_rel_error exceeds threshold (${cart_vel_err} >= ${max_vel})"
        return 1
    fi

    if ! awk -v n="$faces_checked" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "no faces were checked"
        return 1
    fi

    local sph_scalar_err
    local sph_vel_err
    sph_scalar_err=$(awk '$1 == "sph_scalar_max_rel_error" { print $2 }' "$metrics_file")
    sph_vel_err=$(awk '$1 == "sph_velocity_max_rel_error" { print $2 }' "$metrics_file")

    if [[ -z "$sph_scalar_err" || -z "$sph_vel_err" ]]; then
        set_check_msg "failed to parse spherical gauss linear metrics from Cartesian test"
        return 1
    fi

    if ! is_finite_number "$sph_scalar_err"; then
        set_check_msg "sph_scalar_max_rel_error is not finite"
        return 1
    fi
    if ! is_finite_number "$sph_vel_err"; then
        set_check_msg "sph_velocity_max_rel_error is not finite"
        return 1
    fi

    if ! awk -v c="$cart_scalar_err" -v s="$sph_scalar_err" 'BEGIN { exit !(c < s) }'; then
        set_check_msg "Cartesian scalar error not less than spherical (${cart_scalar_err} >= ${sph_scalar_err})"
        return 1
    fi

    local max_sph_vel="${CART_GAUSS_LINEAR_MAX_SPH_VEL_REL:-0.5}"
    if ! awk -v e="$sph_vel_err" -v t="$max_sph_vel" 'BEGIN { exit !(e < t) }'; then
        set_check_msg "sph_velocity_max_rel_error exceeds threshold (${sph_vel_err} >= ${max_sph_vel})"
        return 1
    fi

    set_check_msg "Cartesian Gauss linear test passed (cart_scalar_rel=${cart_scalar_err}, sph_scalar_rel=${sph_scalar_err}, cart_vel_rel=${cart_vel_err}, sph_vel_rel=${sph_vel_err}, faces=${faces_checked})"
    return 0
}

check_linear_gauss_periodic_mpi_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/linear_gauss_periodic_mpi_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale linear_gauss_periodic_mpi_metrics.txt"
        return 1
    fi

    local pass failures centroid_failures resolution_failures extended_faces mpi_ghost_faces periodic_alias_faces centroid_checks
    pass=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    failures=$(awk '$1 == "failures" { print $2 }' "$metrics_file")
    centroid_failures=$(awk '$1 == "centroid_failures" { print $2 }' "$metrics_file")
    resolution_failures=$(awk '$1 == "resolution_failures" { print $2 }' "$metrics_file")
    extended_faces=$(awk '$1 == "extended_faces" { print $2 }' "$metrics_file")
    mpi_ghost_faces=$(awk '$1 == "mpi_ghost_faces" { print $2 }' "$metrics_file")
    periodic_alias_faces=$(awk '$1 == "periodic_alias_faces" { print $2 }' "$metrics_file")
    centroid_checks=$(awk '$1 == "centroid_checks" { print $2 }' "$metrics_file")

    if [[ "$pass" != "1" || "$failures" != "0" ]]; then
        set_check_msg "periodic LinearGauss state ownership failed (${failures:-unknown} mismatches)"
        return 1
    fi
    if [[ "$centroid_failures" != "0" ]]; then
        set_check_msg "periodic image centroids are inconsistent with their pre-images (${centroid_failures:-unknown} cells)"
        return 1
    fi
    if [[ "$resolution_failures" != "0" ]]; then
        set_check_msg "periodic images resolved to the wrong pre-image cell (${resolution_failures:-unknown} cells)"
        return 1
    fi
    if ! awk -v n="$extended_faces" 'BEGIN { exit !(n > 0) }' ||
       ! awk -v n="$mpi_ghost_faces" 'BEGIN { exit !(n > 0) }' ||
       ! awk -v n="$periodic_alias_faces" 'BEGIN { exit !(n > 0) }' ||
       ! awk -v n="$centroid_checks" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "periodic LinearGauss test did not exercise all extended-cell categories"
        return 1
    fi

    set_check_msg "Periodic LinearGauss ownership passed (extended=${extended_faces}, MPI ghosts=${mpi_ghost_faces}, local aliases=${periodic_alias_faces}, centroids=${centroid_checks})"
    return 0
}

check_radiation_pressure_gradient_3d_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/radiation_pressure_gradient_3d_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale radiation_pressure_gradient_3d_metrics.txt"
        return 1
    fi

    local threshold="${RADIATION_PRESSURE_GRADIENT_3D_MAX_ABS:-1e-10}"
    local mode error cells
    for mode in imc mmc ddmc; do
        error=$(awk -v key="${mode}_max_abs" '$1 == key { print $2 }' "$metrics_file")
        cells=$(awk -v key="${mode}_cells" '$1 == key { print $2 }' "$metrics_file")
        if [[ -z "$error" || -z "$cells" ]]; then
            set_check_msg "failed to parse ${mode} 3D pressure-gradient metrics"
            return 1
        fi
        if ! is_finite_number "$error"; then
            set_check_msg "${mode}_max_abs is not finite"
            return 1
        fi
        if ! awk -v e="$error" -v t="$threshold" 'BEGIN { exit !(e < t) }'; then
            set_check_msg "${mode}_max_abs exceeds threshold (${error} >= ${threshold})"
            return 1
        fi
        if ! awk -v n="$cells" 'BEGIN { exit !(n > 0) }'; then
            set_check_msg "${mode} checked zero 3D pressure-gradient cells"
            return 1
        fi
    done

    local pass_flag
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "3D pressure-gradient regression reported pass=${pass_flag:-missing}"
        return 1
    fi

    set_check_msg "3D radiation pressure-gradient postStep passed for IMC, MMC, and DDMC"
    return 0
}

check_rayleigh_taylor_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local ek_file="${run_dir}/rt_kinetic_energy.txt"
    local slice_file="${run_dir}/rt_density_slice.txt"
    local checker_stdout="${run_dir}/rt_check.stdout.log"
    local checker_stderr="${run_dir}/rt_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$ek_file" "$run_start_epoch"; then
        set_check_msg "missing or stale rt_kinetic_energy.txt"
        return 1
    fi

    local plot_dir="${run_dir}"
    local slice_arg=""
    if [[ -s "$slice_file" ]]; then
        slice_arg="--slice ${slice_file}"
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_rayleigh_taylor.py" \
        --profile "$ek_file" \
        ${slice_arg} \
        --max-growth-rate-rel-error "${RT_MAX_GROWTH_RATE_REL_ERROR:-0.25}" \
        --plot-dir "$plot_dir" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Rayleigh-Taylor growth rate comparison failed"
        return 1
    fi

    set_check_msg "Rayleigh-Taylor growth rate comparison passed"
    return 0
}


check_moving_slab_mc_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local spectrum_file="${run_dir}/moving_slab_mc_spectrum.txt"
    local checker_stdout="${run_dir}/moving_slab_mc_check.stdout.log"
    local checker_stderr="${run_dir}/moving_slab_mc_check.stderr.log"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$spectrum_file" "$run_start_epoch"; then
        set_check_msg "missing or stale moving_slab_mc_spectrum.txt"
        return 1
    fi

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_moving_slab_mc.py" \
        --spectrum "$spectrum_file" \
        --max-ferror "${MOVING_SLAB_MC_MAX_FERROR:-0.30}" \
        --plot-dir "$run_dir" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Moving slab MC spectrum comparison failed"
        return 1
    fi

    set_check_msg "Moving slab MC spectrum comparison passed"
    return 0
}

check_amr_distributed_clip_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/amr_distributed_clip_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale amr_distributed_clip_metrics.txt"
        return 1
    fi

    local mass_reldiff energy_reldiff threshold pass_flag
    mass_reldiff=$(awk '$1 == "mass_reldiff" { print $2 }' "$metrics_file")
    energy_reldiff=$(awk '$1 == "energy_reldiff" { print $2 }' "$metrics_file")
    threshold=$(awk '$1 == "threshold" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$mass_reldiff" || -z "$energy_reldiff" || -z "$threshold" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse AMR distributed clip metrics"
        return 1
    fi

    if ! is_finite_number "$mass_reldiff"; then
        set_check_msg "mass_reldiff is not finite"
        return 1
    fi
    if ! is_finite_number "$energy_reldiff"; then
        set_check_msg "energy_reldiff is not finite"
        return 1
    fi

    local expected_threshold="${AMR_DISTRIBUTED_CLIP_THRESHOLD:-1e-6}"

    if ! awk -v d="$mass_reldiff" -v t="$expected_threshold" 'BEGIN { exit !(d <= t) }'; then
        set_check_msg "mass_reldiff exceeds threshold (${mass_reldiff} > ${expected_threshold})"
        return 1
    fi

    if ! awk -v d="$energy_reldiff" -v t="$expected_threshold" 'BEGIN { exit !(d <= t) }'; then
        set_check_msg "energy_reldiff exceeds threshold (${energy_reldiff} > ${expected_threshold})"
        return 1
    fi

    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "amr_distributed_clip test reported pass=0"
        return 1
    fi

    set_check_msg "AMR distributed clip conservation check passed (mass_reldiff=${mass_reldiff}, energy_reldiff=${energy_reldiff})"
    return 0
}


check_fmm_gravity_serial_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_gravity_serial_metrics.txt"
    local max_scaled_error
    local max_relative_potential_error
    local m2l_count
    local p2p_pairs
    local order2_scaled_error
    local order6_scaled_error
    local individual_target_evaluation
    local individual_conservative_force
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_gravity_serial_metrics.txt"
        return 1
    fi

    max_scaled_error=$(awk '$1 == "max_scaled_error" { print $2 }' "$metrics_file")
    max_relative_potential_error=$(awk '$1 == "max_relative_potential_error" { print $2 }' "$metrics_file")
    m2l_count=$(awk '$1 == "m2l_count" { print $2 }' "$metrics_file")
    p2p_pairs=$(awk '$1 == "p2p_pairs" { print $2 }' "$metrics_file")
    order2_scaled_error=$(awk '$1 == "order2_scaled_error" { print $2 }' "$metrics_file")
    order6_scaled_error=$(awk '$1 == "order6_scaled_error" { print $2 }' "$metrics_file")
    individual_target_evaluation=$(awk '$1 == "individual_target_evaluation" { print $2 }' "$metrics_file")
    individual_conservative_force=$(awk '$1 == "individual_conservative_force" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$max_scaled_error" || -z "$max_relative_potential_error" || -z "$m2l_count" || -z "$p2p_pairs" || -z "$order2_scaled_error" || -z "$order6_scaled_error" || -z "$individual_target_evaluation" || -z "$individual_conservative_force" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse fmm gravity serial metrics"
        return 1
    fi

    if ! is_finite_number "$max_scaled_error" || ! is_finite_number "$max_relative_potential_error" || ! is_finite_number "$order2_scaled_error" || ! is_finite_number "$order6_scaled_error"; then
        set_check_msg "fmm gravity serial metrics are not finite"
        return 1
    fi

    if ! awk -v e="$max_scaled_error" 'BEGIN { exit !(e < 2e-5) }'; then
        set_check_msg "fmm gravity serial max_scaled_error too large (${max_scaled_error})"
        return 1
    fi
    if ! awk -v e="$max_relative_potential_error" 'BEGIN { exit !(e < 5e-5) }'; then
        set_check_msg "fmm gravity serial max_relative_potential_error too large (${max_relative_potential_error})"
        return 1
    fi
    if ! awk -v n="$m2l_count" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "fmm gravity serial did not exercise M2L (${m2l_count})"
        return 1
    fi
    if ! awk -v n="$p2p_pairs" 'BEGIN { exit !(n < 552) }'; then
        set_check_msg "fmm gravity serial remained all-P2P (${p2p_pairs})"
        return 1
    fi
    if ! awk -v low="$order2_scaled_error" -v high="$order6_scaled_error" 'BEGIN { exit !(high < low) }'; then
        set_check_msg "fmm gravity serial order convergence failed (p2=${order2_scaled_error}, p6=${order6_scaled_error})"
        return 1
    fi
    if [[ "$individual_target_evaluation" != "1" ]]; then
        set_check_msg "fmm gravity serial individual-target evaluation failed"
        return 1
    fi
    if [[ "$individual_conservative_force" != "1" ]]; then
        set_check_msg "fmm gravity serial individual conservative-force KDK integration failed"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "fmm gravity serial test reported pass=0"
        return 1
    fi

    set_check_msg "FMM gravity serial check passed"
    return 0
}

check_fmm_gravity_mpi_guard_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_gravity_mpi_guard_metrics.txt"
    local constructor_accepted
    local potential_option_rejected
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_gravity_mpi_guard_metrics.txt"
        return 1
    fi

    constructor_accepted=$(awk '$1 == "constructor_accepted" { print $2 }' "$metrics_file")
    potential_option_rejected=$(awk '$1 == "potential_option_rejected" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$constructor_accepted" || -z "$potential_option_rejected" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse FMM MPI guard metrics"
        return 1
    fi
    if [[ "$constructor_accepted" != "1" ]]; then
        set_check_msg "FastMultipoleAcceleration3D MPI construction was not accepted"
        return 1
    fi
    if [[ "$potential_option_rejected" != "1" ]]; then
        set_check_msg "FastMultipoleAcceleration3D did not reject computePotential in MPI mode"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "FMM MPI guard test reported pass=0"
        return 1
    fi

    set_check_msg "FMM MPI guard check passed (constructor accepted, potential option rejected)"
    return 0
}

check_fmm_gravity_mpi_redistribute_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_gravity_mpi_redistribute_metrics.txt"
    local ok_count
    local failed
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_gravity_mpi_redistribute_metrics.txt"
        return 1
    fi

    # Every assertion is written as "<name>_ok 0|1"; a scenario that throws
    # early omits its dependent assertions, so require the full set.
    ok_count=$(awk '$1 ~ /_ok$/ { n++ } END { print n + 0 }' "$metrics_file")
    failed=$(awk '$1 ~ /_ok$/ && $2 != 1 { printf "%s%s", sep, $1; sep = "," }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse FMM redistribution metrics"
        return 1
    fi
    if [[ -n "$failed" ]]; then
        set_check_msg "FMM redistribution assertions failed: ${failed}"
        return 1
    fi
    if [[ "$ok_count" -ne 29 ]]; then
        set_check_msg "FMM redistribution metrics hold ${ok_count} assertions, expected 29"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "FMM redistribution test reported pass=0"
        return 1
    fi

    set_check_msg "FMM redistribution check passed (${ok_count} assertions)"
    return 0
}

check_fmm_trace_smoke_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_trace_smoke_metrics.txt"
    local trace_log="${run_dir}/fmm_trace_smoke_rank0.log"
    local steps
    local final_time
    local pass_flag
    local verdict
    local records
    local rebuilds
    # The let_sub_*/let_fin_* phases, the rebuild flag and the LET reuse
    # fields; the last one is also the last field of a record.
    local required_keys="let_sub_build_max let_sub_wave_sync_max let_sub_pack_max let_sub_exchange_max let_sub_receive_max let_fin_sort_max let_fin_sources_max let_fin_geometry_max let_fin_p2p_max let_rebuilt let_plan_age_solves process_plan_age_solves let_m2l_sources_sum let_p2p_sources_sum g_growth_beyond_0_ranks g_growth_beyond_0p1_ranks g_growth_beyond_0p3_ranks g_growth_beyond_0p6_ranks root_radius_growth_ratio_max let_m2l_optimistic_stale_active_sum let_m2l_bound_stale_active_sum let_m2p_optimistic_stale_active_sum let_m2p_bound_stale_active_sum"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_trace_smoke_metrics.txt"
        return 1
    fi
    if ! is_nonempty_and_newer "$trace_log" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_trace_smoke_rank0.log"
        return 1
    fi
    steps=$(awk '$1 == "steps" { print $2 }' "$metrics_file")
    final_time=$(awk '$1 == "time" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    if [[ "$pass_flag" != "1" || ! "$steps" =~ ^[1-9][0-9]*$ ]]; then
        set_check_msg "FMM trace smoke run did not complete its steps"
        return 1
    fi
    if ! awk -v t="$final_time" 'BEGIN { exit !(t ~ /^-?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?$/ && t + 0 > 0) }'; then
        set_check_msg "FMM trace smoke: simulation time did not advance (time=${final_time})"
        return 1
    fi

    # Rank 0 writes the trace to a log no other rank writes to.  Each hydro
    # step solves gravity twice, so the log must hold exactly one complete
    # record for every call 1..2*steps and no partial record.  The
    # diagnostics option must have run on every solve (the root growth ratio
    # is 0 without it), at least one solve must have rebuilt the LET, the
    # optimistic stale counts must be zero on rebuild solves, and the LET must
    # have had remote sources at least once.  Every field of a record is
    # key=number, with each key once.
    if ! verdict=$(awk -v steps="$steps" -v required="$required_keys" '
        BEGIN {
            n = split(required, keys, " "); expected = 2 * steps
            number = "^-?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][-+]?[0-9]+)?$"
        }
        /fmm_solve_trace/ {
            if($1 != "fmm_solve_trace" || $2 !~ /^call=[1-9][0-9]*$/) {
                bad = "malformed trace record at log line " NR; exit
            }
            delete f
            for(i = 2; i <= NF; ++i) {
                if(split($i, kv, "=") != 2 || kv[1] == "" || kv[2] !~ number) {
                    bad = "malformed field " $i " at log line " NR; exit
                }
                if(kv[1] in f) {
                    bad = "repeated field " kv[1] " at log line " NR; exit
                }
                f[kv[1]] = kv[2]
            }
            for(k = 1; k <= n; ++k)
                if(!(keys[k] in f)) {
                    bad = "call " f["call"] " lacks " keys[k]; exit
                }
            if($NF !~ "^" keys[n] "=") {
                bad = "call " f["call"] " has trailing fields"; exit
            }
            c = f["call"] + 0
            if(c in seen) { bad = "duplicate record for call " c; exit }
            seen[c] = 1
            ++records
            if(f["root_radius_growth_ratio_max"] + 0 == 0) {
                bad = "call " c " ran without the staleness diagnostics"; exit
            }
            if(f["let_rebuilt"] == 1) {
                ++rebuilds
                if(f["let_m2l_optimistic_stale_active_sum"] + 0 != 0 ||
                   f["let_m2p_optimistic_stale_active_sum"] + 0 != 0) {
                    bad = "optimistic stale count nonzero on rebuild call " c; exit
                }
            }
            if(f["let_m2l_sources_sum"] + 0 > 0)
                sources = 1
        }
        END {
            if(bad != "") { print bad; exit }
            for(c = 1; c <= expected; ++c)
                if(!(c in seen)) { print "no record for call " c; exit }
            if(records != expected) print records + 0 " records for " expected " expected calls"
            else if(rebuilds + 0 == 0) print "no solve rebuilt the LET"
            else if(!sources) print "no remote LET sources in any solve"
            else print "ok " records " " rebuilds
        }' "$trace_log"); then
        set_check_msg "FMM trace smoke: awk failed on ${trace_log}"
        return 1
    fi
    if [[ "$verdict" != ok* ]]; then
        set_check_msg "FMM trace smoke: ${verdict}"
        return 1
    fi
    read -r _ records rebuilds <<< "$verdict"
    set_check_msg "FMM trace smoke passed (${records} complete records for ${steps} steps, ${rebuilds} LET rebuilds, time ${final_time})"
    return 0
}

check_fmm_let_staleness_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_let_staleness_metrics.txt"
    local failures
    local pass_flag
    local rows

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_let_staleness_metrics.txt"
        return 1
    fi
    failures=$(awk '$1 == "failures" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    # Two wave settings x four solves x two ranks.
    rows=$(grep -c '^staleness ' "$stdout_log" || true)
    if [[ "$pass_flag" != "1" || "$failures" != "0" ]]; then
        set_check_msg "LET staleness counters: $(grep -m3 '^mismatch' "$metrics_file" | tr '\n' ';')"
        return 1
    fi
    if [[ "$rows" != "16" ]]; then
        set_check_msg "LET staleness counters: ${rows} result rows, expected 16"
        return 1
    fi
    set_check_msg "LET staleness counters match the geometry (16 rank-solve rows, one and eight waves)"
    return 0
}

check_fmm_gravity_mpi_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_gravity_mpi_metrics.txt"
    local ranks
    local max_scaled_error
    local ordinary_max_scaled_error
    local persistent_split_error
    local persistent_split_fresh_error
    local persistent_split_vs_fresh
    local ordinary_errors_within_tolerance
    local persistent_split_direct_within_tolerance
    local persistent_split_fresh_direct_within_tolerance
    local persistent_split_matches_fresh
    local first_epoch
    local second_epoch
    local third_epoch
    local leaf_epoch
    local error_within_tolerance
    local topology_reused
    local rebuild_count_reused
    local leaf_topology_rebuilt
    local topology_rebuilt
    local leaf_only_rebuild
    local root_process_rebuild
    local finite_stats
    local mismatched_domain_rejected
    local leaf_storage_reused
    local root_storage_reset
    local count_only_topology_reused
    local count_only_local_plan_reused
    local individual_target_evaluation
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_gravity_mpi_metrics.txt"
        return 1
    fi

    ranks=$(awk '$1 == "ranks" { print $2 }' "$metrics_file")
    max_scaled_error=$(awk '$1 == "max_scaled_error" { print $2 }' "$metrics_file")
    ordinary_max_scaled_error=$(awk '$1 == "ordinary_max_scaled_error" { print $2 }' "$metrics_file")
    persistent_split_error=$(awk '$1 == "scenario_error_persistent_split" { print $2 }' "$metrics_file")
    persistent_split_fresh_error=$(awk '$1 == "persistent_split_fresh_error" { print $2 }' "$metrics_file")
    persistent_split_vs_fresh=$(awk '$1 == "persistent_split_vs_fresh" { print $2 }' "$metrics_file")
    ordinary_errors_within_tolerance=$(awk '$1 == "ordinary_errors_within_tolerance" { print $2 }' "$metrics_file")
    persistent_split_direct_within_tolerance=$(awk '$1 == "persistent_split_direct_within_tolerance" { print $2 }' "$metrics_file")
    persistent_split_fresh_direct_within_tolerance=$(awk '$1 == "persistent_split_fresh_direct_within_tolerance" { print $2 }' "$metrics_file")
    persistent_split_matches_fresh=$(awk '$1 == "persistent_split_matches_fresh" { print $2 }' "$metrics_file")
    first_epoch=$(awk '$1 == "first_epoch" { print $2 }' "$metrics_file")
    second_epoch=$(awk '$1 == "second_epoch" { print $2 }' "$metrics_file")
    third_epoch=$(awk '$1 == "third_epoch" { print $2 }' "$metrics_file")
    leaf_epoch=$(awk '$1 == "leaf_epoch" { print $2 }' "$metrics_file")
    error_within_tolerance=$(awk '$1 == "error_within_tolerance" { print $2 }' "$metrics_file")
    topology_reused=$(awk '$1 == "topology_reused" { print $2 }' "$metrics_file")
    rebuild_count_reused=$(awk '$1 == "rebuild_count_reused" { print $2 }' "$metrics_file")
    leaf_topology_rebuilt=$(awk '$1 == "leaf_topology_rebuilt" { print $2 }' "$metrics_file")
    topology_rebuilt=$(awk '$1 == "topology_rebuilt" { print $2 }' "$metrics_file")
    leaf_only_rebuild=$(awk '$1 == "leaf_only_rebuild" { print $2 }' "$metrics_file")
    root_process_rebuild=$(awk '$1 == "root_process_rebuild" { print $2 }' "$metrics_file")
    finite_stats=$(awk '$1 == "finite_stats" { print $2 }' "$metrics_file")
    mismatched_domain_rejected=$(awk '$1 == "mismatched_domain_rejected" { print $2 }' "$metrics_file")
    leaf_storage_reused=$(awk '$1 == "leaf_storage_reused" { print $2 }' "$metrics_file")
    root_storage_reset=$(awk '$1 == "root_storage_reset" { print $2 }' "$metrics_file")
    count_only_topology_reused=$(awk '$1 == "count_only_topology_reused" { print $2 }' "$metrics_file")
    count_only_local_plan_reused=$(awk '$1 == "count_only_local_plan_reused" { print $2 }' "$metrics_file")
    individual_target_evaluation=$(awk '$1 == "individual_target_evaluation" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$ranks" || -z "$max_scaled_error" || -z "$first_epoch" ||
          -z "$ordinary_max_scaled_error" || -z "$persistent_split_error" ||
          -z "$persistent_split_fresh_error" ||
          -z "$persistent_split_vs_fresh" ||
          -z "$ordinary_errors_within_tolerance" ||
          -z "$persistent_split_direct_within_tolerance" ||
          -z "$persistent_split_fresh_direct_within_tolerance" ||
          -z "$persistent_split_matches_fresh" ||
          -z "$second_epoch" || -z "$leaf_epoch" || -z "$third_epoch" ||
          -z "$error_within_tolerance" || -z "$topology_reused" ||
          -z "$rebuild_count_reused" || -z "$leaf_topology_rebuilt" ||
          -z "$topology_rebuilt" || -z "$leaf_only_rebuild" ||
          -z "$root_process_rebuild" ||
          -z "$count_only_topology_reused" ||
          -z "$count_only_local_plan_reused" ||
           -z "$leaf_storage_reused" || -z "$root_storage_reset" ||
           -z "$finite_stats" || -z "$mismatched_domain_rejected" ||
           -z "$individual_target_evaluation" ||
           -z "$pass_flag" ]]; then
        set_check_msg "failed to parse distributed FMM gravity metrics"
        return 1
    fi
    if ! is_finite_number "$max_scaled_error"; then
        set_check_msg "distributed FMM max_scaled_error is not finite"
        return 1
    fi
    if ! is_finite_number "$ordinary_max_scaled_error" ||
       ! is_finite_number "$persistent_split_error" ||
       ! is_finite_number "$persistent_split_fresh_error" ||
       ! is_finite_number "$persistent_split_vs_fresh"; then
        set_check_msg "distributed FMM scenario accuracy metrics are not finite"
        return 1
    fi
    if ! awk -v n="$ranks" 'BEGIN { exit !(n >= 3) }'; then
        set_check_msg "distributed FMM test did not use enough ranks (${ranks})"
        return 1
    fi
    if ! awk -v e="$ordinary_max_scaled_error" 'BEGIN { exit !(e < 1e-3) }' ||
       [[ "$ordinary_errors_within_tolerance" != "1" ]]; then
        set_check_msg "distributed FMM ordinary scenario error too large (${ordinary_max_scaled_error})"
        return 1
    fi
    if ! awk -v e="$persistent_split_error" 'BEGIN { exit !(e < 1e-2) }' ||
       [[ "$persistent_split_direct_within_tolerance" != "1" ]]; then
        set_check_msg "distributed FMM persistent split direct error too large (${persistent_split_error})"
        return 1
    fi
    if ! awk -v e="$persistent_split_fresh_error" 'BEGIN { exit !(e < 1e-2) }' ||
       [[ "$persistent_split_fresh_direct_within_tolerance" != "1" ]]; then
        set_check_msg "distributed FMM fresh split direct error too large (${persistent_split_fresh_error})"
        return 1
    fi
    if ! awk -v e="$persistent_split_vs_fresh" 'BEGIN { exit !(e < 2e-4) }' ||
       [[ "$persistent_split_matches_fresh" != "1" ]]; then
        set_check_msg "distributed FMM persistent split disagrees with a fresh rebuild (${persistent_split_vs_fresh})"
        return 1
    fi
    if [[ "$error_within_tolerance" != "1" ]]; then
        set_check_msg "distributed FMM combined accuracy contract failed"
        return 1
    fi
    if [[ "$first_epoch" != "$second_epoch" || "$topology_reused" != "1" ]]; then
        set_check_msg "distributed FMM failed to reuse topology after a mass-only change (${first_epoch} -> ${second_epoch})"
        return 1
    fi
    if [[ "$rebuild_count_reused" != "1" ]]; then
        set_check_msg "distributed FMM rebuild count changed after a mass-only update"
        return 1
    fi
    if ! awk -v second="$second_epoch" -v leaf="$leaf_epoch" 'BEGIN { exit !(leaf > second) }' ||
       [[ "$leaf_topology_rebuilt" != "1" || "$leaf_only_rebuild" != "1" ]]; then
        set_check_msg "distributed FMM failed the leaf-only LET rebuild (${second_epoch} -> ${leaf_epoch})"
        return 1
    fi
    if ! awk -v leaf="$leaf_epoch" -v third="$third_epoch" 'BEGIN { exit !(third > leaf) }' ||
       [[ "$topology_rebuilt" != "1" || "$root_process_rebuild" != "1" ]]; then
        set_check_msg "distributed FMM failed the full rebuild after a root breach (${leaf_epoch} -> ${third_epoch})"
        return 1
    fi
    if [[ "$leaf_storage_reused" != "1" ]]; then
        set_check_msg "distributed FMM did not recycle LET build storage on a leaf-only rebuild"
        return 1
    fi
    if [[ "$root_storage_reset" != "1" ]]; then
        set_check_msg "distributed FMM did not reset LET build storage on a full process rebuild"
        return 1
    fi
    if [[ "$count_only_topology_reused" != "1" ]]; then
        set_check_msg "distributed FMM rebuilt topology after a count-only leaf occupancy change"
        return 1
    fi
    if [[ "$count_only_local_plan_reused" != "1" ]]; then
        set_check_msg "distributed FMM failed to reuse the local plan after a count-only change"
        return 1
    fi
    if [[ "$finite_stats" != "1" ]]; then
        set_check_msg "distributed FMM emitted invalid timing, mass, or memory statistics"
        return 1
    fi
    if [[ "$mismatched_domain_rejected" != "1" ]]; then
        set_check_msg "distributed FMM did not collectively reject mismatched domains"
        return 1
    fi
    if [[ "$individual_target_evaluation" != "1" ]]; then
        set_check_msg "distributed FMM individual-target evaluation failed"
        return 1
    fi
    local resample_domain_pass resample_debt_pass
    local resample_frozen resample_resampled resample_debt_before resample_debt_after
    resample_domain_pass=$(awk '$1 == "resample_domain_pass" { print $2 }' "$metrics_file")
    resample_debt_pass=$(awk '$1 == "resample_debt_pass" { print $2 }' "$metrics_file")
    resample_frozen=$(awk '$1 == "resample_frozen_imbalance" { print $2 }' "$metrics_file")
    resample_resampled=$(awk '$1 == "resample_resampled_imbalance" { print $2 }' "$metrics_file")
    resample_debt_before=$(awk '$1 == "resample_debt_imbalance_before" { print $2 }' "$metrics_file")
    resample_debt_after=$(awk '$1 == "resample_debt_imbalance_after" { print $2 }' "$metrics_file")
    if [[ "$resample_domain_pass" != "1" ]]; then
        set_check_msg "distributed FMM gravity-owner re-sampling after domain growth failed (frozen_imbalance=${resample_frozen}, resampled_imbalance=${resample_resampled})"
        return 1
    fi
    if [[ "$resample_debt_pass" != "1" ]]; then
        set_check_msg "distributed FMM straggler-debt re-sampling failed (imbalance ${resample_debt_before} -> ${resample_debt_after})"
        return 1
    fi
    local fmm_flag fmm_flag_value
    for fmm_flag in lattice_resample_pass weighted_sampler_pass \
                    communicator_isolation_pass environment_rules_pass \
                    structural_window_pass; do
        fmm_flag_value=$(awk -v key="$fmm_flag" '$1 == key { print $2 }' "$metrics_file")
        if [[ "$fmm_flag_value" != "1" ]]; then
            set_check_msg "distributed FMM ${fmm_flag} failed (value '${fmm_flag_value}')"
            return 1
        fi
    done
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "distributed FMM gravity test reported pass=0"
        return 1
    fi

    set_check_msg "Distributed FMM gravity reuse passed (ranks=${ranks}, scaled_error=${max_scaled_error}, resample imbalance frozen=${resample_frozen} resampled=${resample_resampled}, debt ${resample_debt_before}->${resample_debt_after})"
    return 0
}

check_fmm_process_pair_coverage_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_process_pair_coverage_metrics.txt"
    local ranks
    local cases
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_process_pair_coverage_metrics.txt"
        return 1
    fi

    ranks=$(awk '$1 == "ranks" { print $2 }' "$metrics_file")
    cases=$(awk '$1 == "cases" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$ranks" || -z "$cases" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse FMM process-pair coverage metrics"
        return 1
    fi
    if ! awk -v n="$ranks" 'BEGIN { exit !(n > 1) }'; then
        set_check_msg "FMM process-pair coverage test requires multiple ranks (${ranks})"
        return 1
    fi
    if [[ "$cases" != "3" ]]; then
        set_check_msg "FMM process-pair coverage did not run all cases (${cases})"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "FMM process-pair coverage test reported pass=0"
        return 1
    fi

    set_check_msg "FMM process-pair coverage check passed (ranks=${ranks}, cases=${cases})"
    return 0
}

check_fmm_peer_exchange_rebuild_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_peer_exchange_rebuild_metrics.txt"
    local ranks
    local patterns
    local cycles
    local repeats_per_pattern
    local rounds
    local rebuild_rounds
    local reuse_rounds
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_peer_exchange_rebuild_metrics.txt"
        return 1
    fi

    ranks=$(awk '$1 == "ranks" { print $2 }' "$metrics_file")
    patterns=$(awk '$1 == "patterns" { print $2 }' "$metrics_file")
    cycles=$(awk '$1 == "cycles" { print $2 }' "$metrics_file")
    repeats_per_pattern=$(awk '$1 == "repeats_per_pattern" { print $2 }' "$metrics_file")
    rounds=$(awk '$1 == "rounds" { print $2 }' "$metrics_file")
    rebuild_rounds=$(awk '$1 == "rebuild_rounds" { print $2 }' "$metrics_file")
    reuse_rounds=$(awk '$1 == "reuse_rounds" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$ranks" || -z "$patterns" || -z "$cycles" ||
          -z "$repeats_per_pattern" || -z "$rounds" ||
          -z "$rebuild_rounds" || -z "$reuse_rounds" ||
          -z "$pass_flag" ]]; then
        set_check_msg "failed to parse FMM peer-exchange rebuild metrics"
        return 1
    fi
    if ! awk -v n="$ranks" 'BEGIN { exit !(n > 1) }'; then
        set_check_msg "FMM peer-exchange rebuild test requires multiple ranks (${ranks})"
        return 1
    fi
    if [[ "$patterns" != "7" || "$cycles" != "4" ||
          "$repeats_per_pattern" != "2" || "$rounds" != "56" ||
          "$rebuild_rounds" != "28" || "$reuse_rounds" != "28" ]]; then
        set_check_msg "FMM peer-exchange rebuild test did not run the full graph-transition matrix"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "FMM peer-exchange rebuild test reported pass=0"
        return 1
    fi

    set_check_msg "FMM peer-exchange rebuild check passed (ranks=${ranks}, rounds=${rounds})"
    return 0
}

check_fmm_operator_cache_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_operator_cache_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_operator_cache_metrics.txt"
        return 1
    fi

    if ! awk '
        function finite_number(v) {
            return v ~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/ &&
                   (v + 0) == (v + 0)
        }
        { value[$1] = $2 }
        END {
            required[1] = "particles"
            required[2] = "cache_budget_bytes"
            required[3] = "first_cache_bytes"
            required[4] = "first_cache_entries"
            required[5] = "first_cache_max_entries"
            required[6] = "first_cache_misses"
            required[7] = "first_cache_bypasses"
            required[8] = "second_cache_hits"
            required[9] = "zero_cache_bytes"
            required[10] = "zero_cache_entries"
            required[11] = "zero_cache_misses"
            required[12] = "zero_cache_bypasses"
            required[13] = "repeated_max_difference"
            required[14] = "fallback_max_difference"
            required[15] = "canonical_max_difference"
            required[16] = "kernel_operator_relative_difference"
            required[17] = "kernel_translation_relative_difference"
            required[18] = "canonical_cache_entries"
            required[19] = "canonical_cache_hits"
            required[20] = "canonical_cache_misses"
            required[21] = "canonical_cache_bypasses"
            required[22] = "canonical_integer_hits"
            required[23] = "canonical_integer_misses"
            required[24] = "dyadic_root_aligned"
            required[25] = "pass"
            for (i = 1; i <= 25; ++i)
                if (!(required[i] in value)) exit 1
            if (!(value["particles"] > 0 && value["cache_budget_bytes"] > 0 &&
                  value["first_cache_bytes"] <= value["cache_budget_bytes"] &&
                  value["first_cache_entries"] <= value["first_cache_max_entries"] &&
                  value["first_cache_misses"] > 0 &&
                  value["first_cache_bypasses"] > 0 &&
                  value["second_cache_hits"] > 0 &&
                  value["zero_cache_bytes"] == 0 &&
                  value["zero_cache_entries"] == 0 &&
                  value["zero_cache_misses"] > 0 &&
                  value["zero_cache_bypasses"] == value["zero_cache_misses"] &&
                  value["canonical_cache_entries"] > 0 &&
                  value["canonical_cache_hits"] > 0 &&
                  value["canonical_cache_misses"] > 0 &&
                  value["canonical_cache_bypasses"] == 0 &&
                  value["canonical_integer_hits"] == value["canonical_cache_hits"] &&
                  value["canonical_integer_misses"] == value["canonical_cache_misses"] &&
                  value["dyadic_root_aligned"] == 1 &&
                  finite_number(value["repeated_max_difference"]) &&
                  finite_number(value["fallback_max_difference"]) &&
                  finite_number(value["canonical_max_difference"]) &&
                  finite_number(value["kernel_operator_relative_difference"]) &&
                  finite_number(value["kernel_translation_relative_difference"]) &&
                  value["repeated_max_difference"] <= 5e-12 &&
                  value["fallback_max_difference"] <= 5e-12 &&
                  value["canonical_max_difference"] <= 5e-12 &&
                  value["kernel_operator_relative_difference"] <= 5e-12 &&
                  value["kernel_translation_relative_difference"] <= 5e-12 &&
                  value["pass"] == 1)) exit 1
        }
    ' "$metrics_file"; then
        set_check_msg "bounded FMM operator-cache validation failed"
        return 1
    fi

    local cache_bytes warm_hits bypasses
    cache_bytes=$(awk '$1 == "first_cache_bytes" { print $2 }' "$metrics_file")
    warm_hits=$(awk '$1 == "second_cache_hits" { print $2 }' "$metrics_file")
    bypasses=$(awk '$1 == "first_cache_bypasses" { print $2 }' "$metrics_file")
    set_check_msg "Bounded FMM operator cache passed (bytes=${cache_bytes}, warm_hits=${warm_hits}, bypasses=${bypasses})"
    return 0
}

check_fmm_mpi_scaling_benchmark_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_mpi_scaling_benchmark_metrics.txt"
    local row_count
    local small_particles
    local large_particles
    local ranks_per_node
    local pass_flag
    local metric

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_mpi_scaling_benchmark_metrics.txt"
        return 1
    fi

    row_count=$(awk '$1 == "row_count" { print $2 }' "$metrics_file")
    small_particles=$(awk '$1 == "small_particles" { print $2 }' "$metrics_file")
    large_particles=$(awk '$1 == "large_particles" { print $2 }' "$metrics_file")
    ranks_per_node=$(awk '$1 == "ranks_per_node" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { value = $2 } END { print value }' "$metrics_file")

    if [[ "$row_count" != "4" || "$small_particles" != "1000000" ||
          "$large_particles" != "10000000" || -z "$ranks_per_node" ]] ||
       ! awk -v n="$ranks_per_node" 'BEGIN { exit !(n >= 1 && int(n) == n) }'; then
        set_check_msg "distributed FMM scaling benchmark matrix is incomplete"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "distributed FMM scaling benchmark reported pass=0"
        return 1
    fi

    if ! awk '
        function finite_number(v) {
            return v ~ /^[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/ &&
                   (v + 0) == (v + 0)
        }
        $1 == "row" {
            rows++
            particles = $2 + 0
            nodes = $3 + 0
            ranks = $4 + 0
            unique_nodes = $5 + 0
            ranks_per_node = $6 + 0
            repeats = $7 + 0
            local_min = $8 + 0
            local_max = $9 + 0
            fmm_best = $10
            fmm_mean = $11
            quad_best = $12
            quad_mean = $13
            fmm_error = $14
            quad_error = $15
            speedup = $16
            fmm_rate = $17
            quad_rate = $18
            quad_walk = $23
            fmm_checksum = $24
            quad_checksum = $25
            finite_flag = $26
            run_pass = $27
            warm_best = $28
            warm_mean = $29
            cold_over_warm = $30
            persistent_bytes = $31 + 0
            local_tree_bytes = $32 + 0
            local_multipole_bytes = $33 + 0
            local_local_bytes = $34 + 0
            let_plan_bytes = $35 + 0
            operator_cache_bytes = $36 + 0
            operator_cache_budget = $37 + 0
            local_cache_bytes = $38 + 0
            local_cache_entries = $39 + 0
            local_cache_max_entries = $40 + 0
            local_cache_hits = $41 + 0
            local_cache_misses = $42 + 0
            local_cache_bypasses = $43 + 0
            let_cache_bytes = $44 + 0
            let_cache_entries = $45 + 0
            let_cache_max_entries = $46 + 0
            let_cache_hits = $47 + 0
            let_cache_misses = $48 + 0
            let_cache_bypasses = $49 + 0
            process_cache_misses = $50 + 0
            process_cache_bypasses = $51 + 0
            topology_reused = $52 + 0
            probe_count = $53 + 0
            fmm_mean_error = $54
            quad_mean_error = $55

            if (NF != 55 ||
                !((particles == 1000000 || particles == 10000000) &&
                  (nodes == 8 || nodes == 16))) bad = 1
            key = particles ":" nodes
            seen[key]++
            if (!(ranks_per_node in rpn_seen)) rpn_count++
            rpn_seen[ranks_per_node] = 1
            if (ranks_per_node < 1 || repeats < 1 ||
                ranks != nodes * ranks_per_node || unique_nodes != nodes ||
                local_min <= 0 || local_max < local_min ||
                local_max > 1.02 * local_min + 1) bad = 1
            if (!finite_number(fmm_best) || !finite_number(fmm_mean) ||
                !finite_number(quad_best) || !finite_number(quad_mean) ||
                !finite_number(fmm_error) || !finite_number(quad_error) ||
                !finite_number(speedup) || !finite_number(fmm_rate) ||
                !finite_number(quad_rate) || !finite_number(quad_walk) ||
                !finite_number(fmm_checksum) || !finite_number(quad_checksum) ||
                !finite_number(warm_best) || !finite_number(warm_mean) ||
                !finite_number(cold_over_warm) ||
                !finite_number(fmm_mean_error) ||
                !finite_number(quad_mean_error)) bad = 1
            if (!(fmm_best > 0 && fmm_mean > 0 && warm_best > 0 &&
                  warm_mean > 0 && cold_over_warm > 0 && quad_best > 0 &&
                  quad_mean > 0 && speedup > 0 && fmm_rate > 0 &&
                  quad_rate > 0 && quad_walk >= 0)) bad = 1
            if (!(persistent_bytes > 0 && local_tree_bytes > 0 &&
                  local_multipole_bytes > 0 && local_local_bytes > 0 &&
                  let_plan_bytes > 0 && operator_cache_budget >= 0 &&
                  operator_cache_bytes <= operator_cache_budget &&
                  local_cache_bytes <= operator_cache_bytes &&
                  let_cache_bytes <= operator_cache_bytes &&
                  local_cache_entries <= local_cache_max_entries &&
                  let_cache_entries <= let_cache_max_entries &&
                  local_cache_hits >= 0 && local_cache_misses >= 0 &&
                  local_cache_bypasses >= 0 &&
                  local_cache_bypasses <= local_cache_misses &&
                  let_cache_hits >= 0 && let_cache_misses >= 0 &&
                  let_cache_bypasses >= 0 &&
                  let_cache_bypasses <= let_cache_misses &&
                  process_cache_misses >= 0 &&
                  process_cache_bypasses == process_cache_misses)) bad = 1
            if (!(fmm_error < 5e-3 && quad_error < 5e-2)) bad = 1
            if (!(probe_count == 100 && fmm_mean_error >= 0 &&
                  fmm_mean_error <= fmm_error && fmm_mean_error <= 1e-3 &&
                  quad_mean_error >= 0 && quad_mean_error <= quad_error)) bad = 1
            if (finite_flag != 1 || run_pass != 1 || topology_reused != 1) bad = 1
        }
        END {
            complete = rows == 4 && rpn_count == 1 &&
                seen["1000000:8"] == 1 && seen["1000000:16"] == 1 &&
                seen["10000000:8"] == 1 && seen["10000000:16"] == 1
            exit !(complete && !bad)
        }
    ' "$metrics_file"; then
        set_check_msg "distributed FMM scaling benchmark row validation failed"
        return 1
    fi

    for metric in \
        fmm_small_8_to_16_speedup \
        fmm_small_8_to_16_efficiency \
        fmm_large_8_to_16_speedup \
        fmm_large_8_to_16_efficiency \
        quadrupole_small_8_to_16_speedup \
        quadrupole_small_8_to_16_efficiency \
        quadrupole_large_8_to_16_speedup \
        quadrupole_large_8_to_16_efficiency \
        fmm_warm_small_8_to_16_speedup \
        fmm_warm_small_8_to_16_efficiency \
        fmm_warm_large_8_to_16_speedup \
        fmm_warm_large_8_to_16_efficiency \
        fmm_small_8_cold_to_warm_speedup \
        fmm_small_16_cold_to_warm_speedup \
        fmm_large_8_cold_to_warm_speedup \
        fmm_large_16_cold_to_warm_speedup; do
        local value
        value=$(awk -v key="$metric" '$1 == key { print $2 }' "$metrics_file")
        if [[ -z "$value" ]] || ! is_finite_number "$value" ||
           ! awk -v v="$value" 'BEGIN { exit !(v > 0) }'; then
            set_check_msg "invalid scaling metric: ${metric}=${value:-missing}"
            return 1
        fi
    done

    set_check_msg "Distributed FMM/quadrupole scaling benchmark completed (1e6 and 1e7 particles on 8 and 16 nodes)"
    return 0
}

check_fmm_quadrupole_benchmark_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/fmm_quadrupole_benchmark_metrics.txt"
    local row_count
    local largest_resolution
    local timing_repeats
    local large_reference_resolution
    local largest_fmm_seconds
    local largest_quadrupole_seconds
    local largest_fmm_error
    local largest_quadrupole_error
    local max_fmm_error
    local max_quadrupole_error
    local largest_m2l
    local largest_p2p_pairs
    local fmm_large_runtime_growth
    local quadrupole_large_runtime_growth
    local pass_flag

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale fmm_quadrupole_benchmark_metrics.txt"
        return 1
    fi

    row_count=$(awk '$1 == "row_count" { print $2 }' "$metrics_file")
    largest_resolution=$(awk '$1 == "largest_resolution" { print $2 }' "$metrics_file")
    timing_repeats=$(awk '$1 == "timing_repeats" { print $2 }' "$metrics_file")
    large_reference_resolution=$(awk '$1 == "large_reference_resolution" { print $2 }' "$metrics_file")
    largest_fmm_seconds=$(awk '$1 == "largest_fmm_seconds" { print $2 }' "$metrics_file")
    largest_quadrupole_seconds=$(awk '$1 == "largest_quadrupole_seconds" { print $2 }' "$metrics_file")
    largest_fmm_error=$(awk '$1 == "largest_fmm_scaled_error" { print $2 }' "$metrics_file")
    largest_quadrupole_error=$(awk '$1 == "largest_quadrupole_scaled_error" { print $2 }' "$metrics_file")
    max_fmm_error=$(awk '$1 == "max_fmm_scaled_error" { print $2 }' "$metrics_file")
    max_quadrupole_error=$(awk '$1 == "max_quadrupole_scaled_error" { print $2 }' "$metrics_file")
    largest_m2l=$(awk '$1 == "largest_fmm_m2l" { print $2 }' "$metrics_file")
    largest_p2p_pairs=$(awk '$1 == "largest_fmm_p2p_pairs" { print $2 }' "$metrics_file")
    fmm_large_runtime_growth=$(awk '$1 == "fmm_large_runtime_growth" { print $2 }' "$metrics_file")
    quadrupole_large_runtime_growth=$(awk '$1 == "quadrupole_large_runtime_growth" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ "$row_count" != "5" || "$largest_resolution" != "16384" ||
          "$timing_repeats" != "5" || "$large_reference_resolution" != "2048" ]]; then
        set_check_msg "FMM/quadrupole benchmark resolution sweep is incomplete"
        return 1
    fi
    if ! is_finite_number "$largest_fmm_seconds" ||
       ! is_finite_number "$largest_quadrupole_seconds" ||
       ! is_finite_number "$largest_fmm_error" ||
       ! is_finite_number "$largest_quadrupole_error" ||
       ! is_finite_number "$max_fmm_error" ||
       ! is_finite_number "$max_quadrupole_error" ||
       ! is_finite_number "$fmm_large_runtime_growth" ||
       ! is_finite_number "$quadrupole_large_runtime_growth"; then
        set_check_msg "FMM/quadrupole benchmark emitted non-finite metrics"
        return 1
    fi
    if ! awk -v t="$largest_fmm_seconds" 'BEGIN { exit !(t > 0) }' ||
       ! awk -v t="$largest_quadrupole_seconds" 'BEGIN { exit !(t > 0) }'; then
        set_check_msg "FMM/quadrupole benchmark emitted invalid runtimes"
        return 1
    fi
    if ! awk -v e="$max_fmm_error" 'BEGIN { exit !(e < 5e-3) }'; then
        set_check_msg "FMM benchmark scaled error too large (${max_fmm_error})"
        return 1
    fi
    if ! awk -v e="$max_quadrupole_error" 'BEGIN { exit !(e < 5e-2) }'; then
        set_check_msg "quadrupole benchmark scaled error too large (${max_quadrupole_error})"
        return 1
    fi
    if ! awk -v fmm="$largest_fmm_seconds" -v tree="$largest_quadrupole_seconds" \
        'BEGIN { exit !(fmm <= 1.25 * tree) }'; then
        set_check_msg "FMM runtime is not competitive at N=16384 (${largest_fmm_seconds}s vs ${largest_quadrupole_seconds}s)"
        return 1
    fi
    if ! awk -v fmm="$fmm_large_runtime_growth" -v tree="$quadrupole_large_runtime_growth" \
        'BEGIN { exit !(fmm < tree) }'; then
        set_check_msg "FMM does not scale better from N=2048 to N=16384 (${fmm_large_runtime_growth} vs ${quadrupole_large_runtime_growth})"
        return 1
    fi
    if ! awk -v fmm="$largest_fmm_error" -v tree="$largest_quadrupole_error" \
        'BEGIN { exit !(fmm <= 1.25 * tree) }'; then
        set_check_msg "FMM accuracy is not comparable at N=16384 (${largest_fmm_error} vs ${largest_quadrupole_error})"
        return 1
    fi
    if ! awk -v n="$largest_m2l" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "FMM benchmark did not exercise M2L"
        return 1
    fi
    if ! awk -v n="$largest_p2p_pairs" 'BEGIN { exit !(n < 268419072) }'; then
        set_check_msg "FMM benchmark remained all-P2P (${largest_p2p_pairs})"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "FMM/quadrupole benchmark reported pass=0"
        return 1
    fi

    set_check_msg "FMM/quadrupole benchmark check passed"
    return 0
}


check_ddmc_mpi_zero_cell_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/ddmc_mpi_zero_cell_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale ddmc_mpi_zero_cell_metrics.txt"
        return 1
    fi

    local zero_ranks cross_rank_faces remote_leaks flux_reductions
    local invalid_geometry reciprocity_max cross_rank_reciprocity
    local rate_conductance_consistency weight_rel_error pass_flag
    zero_ranks=$(awk '$1 == "zero_rank_count" { print $2 }' "$metrics_file")
    cross_rank_faces=$(awk '$1 == "cross_rank_faces" { print $2 }' "$metrics_file")
    remote_leaks=$(awk '$1 == "remote_resident_leaks" { print $2 }' "$metrics_file")
    flux_reductions=$(awk '$1 == "mpi_face_flux_reductions" { print $2 }' "$metrics_file")
    invalid_geometry=$(awk '$1 == "invalid_geometry" { print $2 }' "$metrics_file")
    reciprocity_max=$(awk '$1 == "reciprocity_max" { print $2 }' "$metrics_file")
    cross_rank_reciprocity=$(awk '$1 == "cross_rank_reciprocity_rel_error" { print $2 }' "$metrics_file")
    rate_conductance_consistency=$(awk '$1 == "rate_conductance_consistency_max" { print $2 }' "$metrics_file")
    weight_rel_error=$(awk '$1 == "weight_rel_error" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$zero_ranks" || -z "$cross_rank_faces" ||
          -z "$remote_leaks" || -z "$flux_reductions" ||
          -z "$invalid_geometry" || -z "$reciprocity_max" ||
          -z "$cross_rank_reciprocity" ||
          -z "$rate_conductance_consistency" ||
          -z "$weight_rel_error" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse DDMC zero-cell MPI metrics"
        return 1
    fi
    if ! is_finite_number "$reciprocity_max" ||
       ! is_finite_number "$cross_rank_reciprocity" ||
       ! is_finite_number "$rate_conductance_consistency" ||
       ! is_finite_number "$weight_rel_error"; then
        set_check_msg "DDMC zero-cell MPI metrics are not finite"
        return 1
    fi

    if ! awk -v n="$zero_ranks" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "DDMC zero-cell MPI test did not create an empty rank"
        return 1
    fi
    if ! awk -v n="$cross_rank_faces" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "DDMC zero-cell MPI test found no cross-rank faces"
        return 1
    fi
    if ! awk -v n="$remote_leaks" 'BEGIN { exit !(n > 0) }'; then
        set_check_msg "DDMC zero-cell MPI test sampled no remote resident leaks"
        return 1
    fi
    if [[ "$flux_reductions" != "0" ]]; then
        set_check_msg "DDMC zero-cell MPI test unexpectedly performed face-flux reductions (${flux_reductions})"
        return 1
    fi
    if [[ "$invalid_geometry" != "0" ]]; then
        set_check_msg "DDMC zero-cell MPI test reported invalid leakage geometry (${invalid_geometry})"
        return 1
    fi

    local max_reciprocity="${DDMC_MPI_MAX_RECIPROCITY_ERROR:-1e-10}"
    local max_cross_rank_reciprocity="${DDMC_MPI_MAX_CROSS_RANK_RECIPROCITY_ERROR:-1e-12}"
    local max_rate_consistency="${DDMC_MPI_MAX_RATE_CONDUCTANCE_ERROR:-1e-12}"
    local max_weight_error="${DDMC_MPI_MAX_WEIGHT_REL_ERROR:-1e-10}"
    if ! awk -v e="$reciprocity_max" -v t="$max_reciprocity" 'BEGIN { exit !(e <= t) }'; then
        set_check_msg "DDMC MPI reciprocity error too large (${reciprocity_max} > ${max_reciprocity})"
        return 1
    fi
    if ! awk -v e="$cross_rank_reciprocity" -v t="$max_cross_rank_reciprocity" 'BEGIN { exit !(e <= t) }'; then
        set_check_msg "DDMC cross-rank reciprocity error too large (${cross_rank_reciprocity} > ${max_cross_rank_reciprocity})"
        return 1
    fi
    if ! awk -v e="$rate_conductance_consistency" -v t="$max_rate_consistency" 'BEGIN { exit !(e <= t) }'; then
        set_check_msg "DDMC rate/conductance mismatch too large (${rate_conductance_consistency} > ${max_rate_consistency})"
        return 1
    fi
    if ! awk -v e="$weight_rel_error" -v t="$max_weight_error" 'BEGIN { exit !(e <= t) }'; then
        set_check_msg "DDMC MPI particle weight is not conserved (${weight_rel_error} > ${max_weight_error})"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "DDMC zero-cell MPI executable reported pass=0"
        return 1
    fi

    set_check_msg "DDMC zero-cell/cross-rank MPI passed (zero_ranks=${zero_ranks}, cross_faces=${cross_rank_faces}, remote_leaks=${remote_leaks}, reciprocity=${cross_rank_reciprocity}, weight_error=${weight_rel_error})"
    return 0
}

check_compton_marshak_wave_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local checker_stdout="${run_dir}/compton_marshak_check.stdout.log"
    local checker_stderr="${run_dir}/compton_marshak_check.stderr.log"
    local required_file

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    for required_file in x_pos_mc.txt Tgas_mc.txt Trad_mc.txt min_fleck.txt; do
        if ! is_nonempty_and_newer "${run_dir}/${required_file}" "$run_start_epoch"; then
            set_check_msg "missing or stale ${required_file}"
            return 1
        fi
    done

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_compton_marshak_wave.py" \
        --x "${run_dir}/x_pos_mc.txt" \
        --tgas "${run_dir}/Tgas_mc.txt" \
        --trad "${run_dir}/Trad_mc.txt" \
        --fleck "${run_dir}/min_fleck.txt" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Compton Marshak wave invariant check failed"
        return 1
    fi

    set_check_msg "Compton Marshak wave profiles and Fleck factors passed"
    return 0
}

check_compton_marshak_wave_diffusion_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local checker_stdout="${run_dir}/compton_marshak_diffusion_check.stdout.log"
    local checker_stderr="${run_dir}/compton_marshak_diffusion_check.stderr.log"
    local required_file

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    for required_file in x_pos_diffusion.txt Tgas_diffusion.txt Trad_diffusion.txt; do
        if ! is_nonempty_and_newer "${run_dir}/${required_file}" "$run_start_epoch"; then
            set_check_msg "missing or stale ${required_file}"
            return 1
        fi
    done

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_compton_marshak_wave.py" \
        --x "${run_dir}/x_pos_diffusion.txt" \
        --tgas "${run_dir}/Tgas_diffusion.txt" \
        --trad "${run_dir}/Trad_diffusion.txt" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Compton Marshak multigroup-diffusion invariant check failed"
        return 1
    fi

    set_check_msg "Compton Marshak multigroup-diffusion profiles passed"
    return 0
}

check_compton_marshak_wave_diffusion_no_compton_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local checker_stdout="${run_dir}/marshak_diffusion_no_compton_check.stdout.log"
    local checker_stderr="${run_dir}/marshak_diffusion_no_compton_check.stderr.log"
    local required_file

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    for required_file in x_pos_diffusion_no_compton.txt Tgas_diffusion_no_compton.txt Trad_diffusion_no_compton.txt; do
        if ! is_nonempty_and_newer "${run_dir}/${required_file}" "$run_start_epoch"; then
            set_check_msg "missing or stale ${required_file}"
            return 1
        fi
    done

    "${PYTHON_BIN}" "${REGRESSION_ROOT}/lib/check_compton_marshak_wave.py" \
        --x "${run_dir}/x_pos_diffusion_no_compton.txt" \
        --tgas "${run_dir}/Tgas_diffusion_no_compton.txt" \
        --trad "${run_dir}/Trad_diffusion_no_compton.txt" \
        >"$checker_stdout" 2>"$checker_stderr"
    if [[ $? -ne 0 ]]; then
        set_check_msg "Marshak diffusion-without-Compton invariant check failed"
        return 1
    fi

    set_check_msg "Marshak diffusion-without-Compton profiles passed"
    return 0
}

check_individual_box_growth_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/individual_box_growth_metrics.txt"
    local mode pass_flag growths min_growths growth_checks_ok reached_end
    local events_after min_events_after noop_changed noop_not_due
    local mass_residual mass_drift mass_drift_limit growth_lines bad_lines
    local drift_tightened gravity

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi

    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale individual_box_growth_metrics.txt"
        return 1
    fi

    mode=$(awk '$1 == "mode" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    growths=$(awk '$1 == "growths" { print $2 }' "$metrics_file")
    min_growths=$(awk '$1 == "min_growths" { print $2 }' "$metrics_file")
    growth_checks_ok=$(awk '$1 == "growth_checks_ok" { print $2 }' "$metrics_file")
    reached_end=$(awk '$1 == "reached_end" { print $2 }' "$metrics_file")
    events_after=$(awk '$1 == "events_after_first_growth" { print $2 }' "$metrics_file")
    min_events_after=$(awk '$1 == "min_events_after_growth" { print $2 }' "$metrics_file")
    noop_changed=$(awk '$1 == "noop_changed" { print $2 }' "$metrics_file")
    noop_not_due=$(awk '$1 == "noop_checks_not_due" { print $2 }' "$metrics_file")
    mass_residual=$(awk '$1 == "max_mass_residual" { print $2 }' "$metrics_file")
    mass_drift=$(awk '$1 == "max_mass_drift" { print $2 }' "$metrics_file")
    mass_drift_limit=$(awk '$1 == "mass_drift_limit" { print $2 }' "$metrics_file")

    if [[ "$pass_flag" != "0" && "$pass_flag" != "1" ]]; then
        set_check_msg "individual_box_growth pass flag missing or invalid"
        return 1
    fi
    if [[ -z "$mode" || -z "$growths" || -z "$min_growths" || -z "$growth_checks_ok" ||
          -z "$reached_end" || -z "$events_after" || -z "$min_events_after" ||
          -z "$noop_changed" || -z "$noop_not_due" || -z "$mass_residual" ||
          -z "$mass_drift" || -z "$mass_drift_limit" ]]; then
        set_check_msg "failed to parse individual_box_growth metrics"
        return 1
    fi
    if [[ "$mode" != "serial" && "$mode" != "mpi" ]]; then
        set_check_msg "individual_box_growth mode must be serial or mpi"
        return 1
    fi
    if ! is_finite_number "$mass_residual" || ! is_finite_number "$mass_drift"; then
        set_check_msg "individual_box_growth conservation metric is not finite"
        return 1
    fi
    if [[ "$reached_end" != "1" ]]; then
        set_check_msg "individual_box_growth did not reach its end time"
        return 1
    fi
    if (( growths < 1 || growths < min_growths )); then
        set_check_msg "individual_box_growth grew ${growths} times (need ${min_growths})"
        return 1
    fi
    if [[ "$growth_checks_ok" != "1" ]]; then
        set_check_msg "individual_box_growth per-growth checks failed"
        return 1
    fi
    if (( events_after < min_events_after )); then
        set_check_msg "individual_box_growth ran ${events_after} events after the first growth (need ${min_events_after})"
        return 1
    fi
    if (( noop_changed != 0 || noop_not_due < 1 )); then
        set_check_msg "individual_box_growth zero-growth path failed (changed=${noop_changed}, not_due=${noop_not_due})"
        return 1
    fi
    if ! awk -v r="$mass_residual" 'BEGIN { exit !(r <= 1e-10) }'; then
        set_check_msg "individual_box_growth mass bookkeeping residual ${mass_residual} > 1e-10"
        return 1
    fi
    if ! awk -v d="$mass_drift" -v l="$mass_drift_limit" 'BEGIN { exit !(d <= l) }'; then
        set_check_msg "individual_box_growth mass drift ${mass_drift} > ${mass_drift_limit}"
        return 1
    fi
    growth_lines=$(grep -c '^RICH_TEST_BOX_GROWTH index=' "$stdout_log" 2>/dev/null || true)
    bad_lines=$(grep -E '^RICH_TEST_BOX_GROWTH index=' "$stdout_log" 2>/dev/null | grep -vc ' ok=1$' || true)
    if [[ "${growth_lines:-0}" != "$growths" ]]; then
        set_check_msg "individual_box_growth stdout has ${growth_lines:-0} RICH_TEST_BOX_GROWTH lines, metrics report ${growths}"
        return 1
    fi
    if [[ "${bad_lines:-0}" != "0" ]] || grep -q '^RICH_TEST_BOX_GROWTH_FAILURE' "$stdout_log" 2>/dev/null; then
        set_check_msg "individual_box_growth stdout reports a failed growth"
        return 1
    fi
    # Rebuilt-mesh limits (the test's own CFL/source/drift expectation): the
    # drift guard must have tightened some cell.
    drift_tightened=$(awk '$1 == "total_drift_tightened" { print $2 }' "$metrics_file")
    gravity=$(awk '$1 == "gravity" { print $2 }' "$metrics_file")
    if [[ -n "$gravity" ]]; then
        if [[ -z "$drift_tightened" ]] || (( drift_tightened < 1 )); then
            set_check_msg "individual_box_growth drift guard tightened no cell after growth"
            return 1
        fi
    fi
    # Negative-control runs (stale acceleration cache) must fail.
    if [[ "$(awk '$1 == "stale_cache_control" { print $2 }' "$metrics_file")" == "1" ]]; then
        set_check_msg "individual_box_growth negative control run (stale cache): expected to fail"
        return 1
    fi
    # Exactly one verified event after every growth: the metrics count, and one
    # RICH_TEST_BOX_GROWTH_NEXT_EVENT line per growth, each finite; with gravity
    # each must show a first half kicked from the refreshed cache on every rank
    # (explicit counters) and no first-half mesh (a numeric, finite
    # first_mesh_max below 1e-4 s in the event's INDIVIDUAL_HYDRO_PHASE_TIMING).
    local next_reported next_cache_ok next_lines next_bad
    next_reported=$(awk '$1 == "next_events_reported" { print $2 }' "$metrics_file")
    next_cache_ok=$(awk '$1 == "next_events_cache_ok" { print $2 }' "$metrics_file")
    if [[ "$next_reported" != "$growths" || "$next_cache_ok" != "1" ]]; then
        set_check_msg "individual_box_growth next-event verification incomplete (reported=${next_reported:-missing}, growths=${growths}, cache_ok=${next_cache_ok:-missing})"
        return 1
    fi
    next_lines=$(grep -c '^RICH_TEST_BOX_GROWTH_NEXT_EVENT index=' "$stdout_log" 2>/dev/null || true)
    next_bad=$(awk -v gravity="$gravity" '
        /^RICH_TEST_BOX_GROWTH_NEXT_EVENT index=/ {
            delete f
            for (i = 2; i <= NF; ++i) { n = index($i, "="); if (n > 0) f[substr($i, 1, n - 1)] = substr($i, n + 1) }
            ok = (f["finite"] == "1")
            if (gravity == "1")
                ok = ok && f["cache_ok"] == "1" && f["geometry_first_half_calls"] == "0" &&
                    f["pending_violations"] == "0" && f["cache_mismatched"] == "0" &&
                    f["cache_matched"] ~ /^[0-9]+$/ && f["cache_matched"] + 0 > 0 &&
                    f["cache_matched"] == f["cached_kicks"] && f["cache_unmatched"] == "0" &&
                    f["min_rank_cache_first_half_calls"] ~ /^[0-9]+$/ &&
                    f["min_rank_cache_first_half_calls"] + 0 >= 1
            if (!ok) bad++
        }
        END { print bad + 0 }' "$stdout_log")
    if [[ "${next_lines:-0}" != "$growths" || "${next_bad:-1}" != "0" ]]; then
        set_check_msg "individual_box_growth next-event lines: ${next_lines:-0} for ${growths} growths, ${next_bad:-?} failing"
        return 1
    fi
    if [[ "$gravity" == "1" ]]; then
        local first_mesh
        first_mesh=$(awk '
            /^RICH_TEST_BOX_GROWTH index=/ { waiting = 1; next }
            waiting && /^INDIVIDUAL_HYDRO_PHASE_TIMING/ {
                v = ""
                for (i = 1; i <= NF; ++i)
                    if ($i ~ /^first_mesh_max=/) v = substr($i, index($i, "=") + 1)
                seen++
                if (v !~ /^[0-9]+(\.[0-9]*)?([eE][-+]?[0-9]+)?$/ || !(v + 0 < 1e-4)) bad++
                waiting = 0
            }
            END { printf "%d %d\n", seen + 0, bad + 0 }' "$stdout_log")
        if [[ "${first_mesh%% *}" != "$growths" || "${first_mesh##* }" != "0" ]]; then
            set_check_msg "individual_box_growth gravity: first-half mesh timing after growth missing, non-numeric or nonzero (seen/bad=${first_mesh}, growths=${growths})"
            return 1
        fi
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "individual_box_growth test reported pass=0"
        return 1
    fi

    set_check_msg "Individual box growth passed (${mode}, growths=${growths}, events_after_first_growth=${events_after}, mass_residual=${mass_residual})"
    return 0
}

check_opacity_temperature_case() {
    local run_dir="$1" run_start_epoch="$2" stdout_log="$3" stderr_log="$4"
    check_no_fatal_markers "$stdout_log" "$stderr_log" || return 1
    if ! grep -qx 'OPACITY_TEMPERATURE_PASS' "$stdout_log"; then
        set_check_msg "missing successful explicit-temperature opacity checks"
        return 1
    fi
    set_check_msg "explicit-temperature opacity formulas, tables, callbacks and cell preservation passed"
    return 0
}

check_imc_ddmc_review_fixes_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_ddmc_review_fixes_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_ddmc_review_fixes_metrics.txt"
        return 1
    fi

    local estimator kept expected deviation internal invariant pass_flag
    estimator=$(awk '$1 == "estimator_max_rel" { print $2 }' "$metrics_file")
    kept=$(awk '$1 == "admission_kept_fraction" { print $2 }' "$metrics_file")
    expected=$(awk '$1 == "admission_expected" { print $2 }' "$metrics_file")
    deviation=$(awk '$1 == "admission_deviation_sigma" { print $2 }' "$metrics_file")
    internal=$(awk '$1 == "force_internal_rel_change" { print $2 }' "$metrics_file")
    invariant=$(awk '$1 == "force_invariant_rel_error" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$estimator" || -z "$kept" || -z "$expected" || -z "$deviation" ||
          -z "$internal" || -z "$invariant" || -z "$pass_flag" ]]; then
        set_check_msg "failed to parse imc_ddmc_review_fixes metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "imc_ddmc_review_fixes reported pass=0 (estimator=${estimator}, kept=${kept} vs ${expected}, ${deviation} sigma, internal=${internal}, invariant=${invariant})"
        return 1
    fi

    set_check_msg "Doppler path-length estimator, DDMC thermal admission and DDMC force invariant hold (estimator=${estimator}, kept=${kept} vs ${expected}, internal=${internal}, invariant=${invariant})"
    return 0
}

check_imc_postprocess_restart_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_postprocess_restart_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_restart_metrics.txt"
        return 1
    fi

    local round_trip chain segments pass_flag
    round_trip=$(awk '$1 == "round_trip_max_rel" { print $2 }' "$metrics_file")
    chain=$(awk '$1 == "chain_max_rel" { print $2 }' "$metrics_file")
    segments=$(awk '$1 == "segments" { print $2 "/" $3 "/" $4 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")

    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse imc_postprocess_restart metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "imc_postprocess_restart reported pass=0 (round_trip_max_rel=${round_trip:-?}, chain_max_rel=${chain:-?}, segments=${segments:-?}); see the FAIL lines in stdout"
        return 1
    fi

    if [[ -n "$chain" ]]; then
        set_check_msg "restart round trip exact, restart chain reproduces one restart (max rel ${chain}), refusals hold"
    else
        set_check_msg "restart round trip exact under MPI (chain check needs one rank), refusals hold"
    fi
    return 0
}

check_imc_postprocess_cooling_limit_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_postprocess_cooling_limit_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_cooling_limit_metrics.txt"
        return 1
    fi

    local pass_flag hot_rel grey_l
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    hot_rel=$(awk '$1 == "single_hot_cap_rel" { print $2 }' "$metrics_file")
    grey_l=$(awk '$1 == "grey_L" { print "E0=" $3 " H0=" $5 " H1=" $7 }' "$metrics_file")
    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse imc_postprocess_cooling_limit metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "imc_postprocess_cooling_limit reported pass=0; see the FAIL lines in stdout"
        return 1
    fi
    set_check_msg "cooling limit exact on single cells (hot cap rel ${hot_rel:-?}), planted cells limited, grey L ${grey_l:-?}"
    return 0
}

check_imc_postprocess_snapshot_radiation_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_postprocess_snapshot_radiation_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_snapshot_radiation_metrics.txt"
        return 1
    fi

    local pass_flag energy_err
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    energy_err=$(awk '$1 == "lte_energy_rel_error" { print $2 }' "$metrics_file")
    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse imc_postprocess_snapshot_radiation metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "imc_postprocess_snapshot_radiation reported pass=0; see the FAIL lines in stdout"
        return 1
    fi
    set_check_msg "snapshot radiation rules resolved and refused as specified; LTE energy rel error ${energy_err:-?}"
    return 0
}

check_imc_postprocess_temperature_relaxation_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_postprocess_temperature_relaxation_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_temperature_relaxation_metrics.txt"
        return 1
    fi

    local pass_flag lucy_rel l_mg
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    lucy_rel=$(awk '$1 == "lucy_exact_rel" { print $2 }' "$metrics_file")
    l_mg=$(awk '$1 == "L_MG" { print "R0=" $3 " R1=" $5 " R2=" $9 }' "$metrics_file")
    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse imc_postprocess_temperature_relaxation metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "imc_postprocess_temperature_relaxation reported pass=0; see the FAIL lines in stdout"
        return 1
    fi
    set_check_msg "temperature relaxation exact (Lucy rel ${lucy_rel:-?}), MG L ${l_mg:-?}"
    return 0
}

check_imc_postprocess_cell_dt_and_its_rung_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_cell_dt_and_its_rung metrics.txt"
        return 1
    fi

    local failures mpi_size
    failures=$(awk '$1 == "failures" { print $2 }' "$metrics_file")
    mpi_size=$(awk '$1 == "mpi_size" { print $2 }' "$metrics_file")
    if [[ -z "$failures" ]]; then
        set_check_msg "failed to parse imc_postprocess_cell_dt_and_its_rung metrics.txt"
        return 1
    fi
    if [[ "$failures" != "0" ]]; then
        set_check_msg "imc_postprocess_cell_dt_and_its_rung reported failures=${failures}"
        return 1
    fi
    set_check_msg "cell dt & ItsRung passed (failures=0, mpi_size=${mpi_size:-1})"
    return 0
}

check_imc_postprocess_cer_boundary_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! grep -q "ALL imc_postprocess_cer_boundary CHECKS PASSED" "$stdout_log"; then
        set_check_msg "imc_postprocess_cer_boundary did not report ALL CHECKS PASSED"
        return 1
    fi
    set_check_msg "CER smooth C1 surface, NetReflective/Marshak & Wave DDMC ledger passed"
    return 0
}

check_imc_postprocess_compton_ddmc_polarization_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_compton_ddmc_polarization metrics.txt"
        return 1
    fi

    local status drift static_err moving_err
    status=$(awk -F= '$1 == "status" { print $2 }' "$metrics_file")
    drift=$(awk -F= '$1 == "planck_stationarity_rel_drift" { print $2 }' "$metrics_file")
    static_err=$(awk -F= '$1 == "static_ledger_rel_err" { print $2 }' "$metrics_file")
    moving_err=$(awk -F= '$1 == "moving_ledger_rel_err" { print $2 }' "$metrics_file")
    if [[ "$status" != "PASS" ]]; then
        set_check_msg "imc_postprocess_compton_ddmc_polarization reported status=${status:-missing}"
        return 1
    fi
    set_check_msg "Compton+DDMC+KN pol passed (drift=${drift:-?}, static_err=${static_err:-?}, moving_err=${moving_err:-?})"
    return 0
}

check_imc_postprocess_weight_split_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_postprocess_weight_split_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_weight_split_metrics.txt"
        return 1
    fi

    local pass_flag grey mg
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    grey=$(awk '$1 == "grey_L" { print "z=" $11 " copies=" $13 }' "$metrics_file")
    mg=$(awk '$1 == "MG_L" { print "z=" $11 " copies=" $13 }' "$metrics_file")
    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse imc_postprocess_weight_split metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "imc_postprocess_weight_split reported pass=0; see the FAIL lines in stdout"
        return 1
    fi
    # Run Bb must really have been generated in several batches.
    local batches
    batches=$(awk -F'batches=' '/^SOURCE_GENERATION_BATCHES/ { split($2, f, " "); if (f[1] + 0 > max) max = f[1] + 0 } END { print max + 0 }' "$stdout_log")
    if [[ "${batches:-0}" -lt 2 ]]; then
        set_check_msg "run Bb printed no SOURCE_GENERATION_BATCHES line with more than one batch"
        return 1
    fi
    local cap_grey cap_mg batched_grey batched_mg
    cap_grey=$(awk '$1 == "grey_cap" { print "z=" $11 }' "$metrics_file")
    cap_mg=$(awk '$1 == "MG_cap" { print "z=" $11 }' "$metrics_file")
    batched_grey=$(awk '$1 == "grey_batched" { print "z=" $11 }' "$metrics_file")
    batched_mg=$(awk '$1 == "MG_batched" { print "z=" $11 }' "$metrics_file")
    set_check_msg "weight window unbiased: grey ${grey:-?}, MG ${mg:-?}; learned cap unbiased: grey ${cap_grey:-?}, MG ${cap_mg:-?}; generation batches (up to ${batches}) unbiased: grey ${batched_grey:-?}, MG ${batched_mg:-?}"
    return 0
}

check_imc_postprocess_band_window_unit_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_postprocess_band_window_unit_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_band_window_unit_metrics.txt"
        return 1
    fi
    local pass_flag failures
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    failures=$(awk '$1 == "failures" { print $2 }' "$metrics_file")
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "imc_postprocess_band_window_unit: ${failures:-?} failed checks; see the FAIL lines in stdout"
        return 1
    fi
    set_check_msg "per-group window, provenance and seed-offset unit checks passed"
    return 0
}

check_imc_postprocess_group_adaptation_case() {
    local metrics_file="$1/imc_postprocess_group_adaptation_metrics.txt"
    if ! check_no_fatal_markers "$3" "$4"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$2"; then
        set_check_msg "missing or stale group-adaptation metrics"
        return 1
    fi
    if [[ $(awk '$1 == "pass" { print $2 }' "$metrics_file") != 1 ]]; then
        set_check_msg "group-adaptation checks failed; see FAIL lines in stdout"
        return 1
    fi
    set_check_msg "group source scoring, energy-unit invariance and overflow checks passed"
    return 0
}

check_multigroup_thermal_sampling_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/multigroup_thermal_sampling_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale multigroup_thermal_sampling_metrics.txt"
        return 1
    fi

    local pass_flag scale_diff
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    scale_diff=$(awk '$1 == "scale_independence_max_relative" { print $2 }' "$metrics_file")
    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse multigroup_thermal_sampling metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "thermal frequency sampling lands outside its group, on a boundary, off the group pdf, or depends on the opacity scale (scale difference ${scale_diff}); see the FAIL lines in stdout"
        return 1
    fi
    set_check_msg "thermal frequency samples stay inside their groups, follow the group pdf and do not depend on the opacity scale (max relative difference ${scale_diff})"
    return 0
}

check_imc_postprocess_moving_frame_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_postprocess_moving_frame_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_moving_frame_metrics.txt"
        return 1
    fi

    local pass_flag gains
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    gains=$(awk '$1 ~ /_(outflow|inflow)$/ { printf "%s=%s ", $1, $2 }' "$metrics_file")
    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse imc_postprocess_moving_frame metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "moving-envelope energy gains have the wrong sign, a static envelope does not conserve energy, or DDMC differs from IMC (${gains}); see the FAIL lines in stdout"
        return 1
    fi
    set_check_msg "static envelope conserves energy; outflow loses and inflow gains energy in IMC and DDMC; DDMC matches IMC (${gains})"
    return 0
}

check_imc_postprocess_nearest_cell_mpi_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/imc_postprocess_nearest_cell_mpi_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale imc_postprocess_nearest_cell_mpi_metrics.txt"
        return 1
    fi

    local pass_flag mismatch old_wrong
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    mismatch=$(awk '$1 == "nearest_mismatch" { print $2 }' "$metrics_file")
    old_wrong=$(awk '$1 == "old_lookup_wrong" { print $2 }' "$metrics_file")
    if [[ -z "$pass_flag" ]]; then
        set_check_msg "failed to parse imc_postprocess_nearest_cell_mpi metrics"
        return 1
    fi
    if [[ "$pass_flag" != "1" ]]; then
        set_check_msg "nearest-cell assignment failed (nearest_mismatch=${mismatch:-?}, old_lookup_wrong=${old_wrong:-?}); see the FAIL lines in stdout"
        return 1
    fi
    set_check_msg "every point taken once, by the cell of its global nearest generator (the old lookup misses ${old_wrong:-?} points here)"
    return 0
}

check_individual_time_steps_unit_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/individual_time_steps_unit_metrics.txt"
    local fail_file="${run_dir}/individual_time_steps_failure.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if [[ -f "$fail_file" ]]; then
        set_check_msg "individual_time_steps_unit failed: $(head -n 1 "$fail_file")"
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale individual_time_steps_unit_metrics.txt"
        return 1
    fi

    local mode pass_flag legacy dropin ckpt tuners wake struct_fpe
    mode=$(awk '$1 == "mode" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    legacy=$(awk '$1 == "legacy_unit_passed" { print $2 }' "$metrics_file")
    dropin=$(awk '$1 == "dropin_api_passed" { print $2 }' "$metrics_file")
    ckpt=$(awk '$1 == "checkpoint_restart_passed" { print $2 }' "$metrics_file")
    tuners=$(awk '$1 == "auto_tuners_passed" { print $2 }' "$metrics_file")
    wake=$(awk '$1 == "two_ply_wake_conservation_passed" { print $2 }' "$metrics_file")
    struct_fpe=$(awk '$1 == "struct_fpe_passed" { print $2 }' "$metrics_file")

    if [[ "$pass_flag" != "1" || "$legacy" != "1" || "$dropin" != "1" ||
          "$ckpt" != "1" || "$tuners" != "1" || "$wake" != "1" || "$struct_fpe" != "1" ]]; then
        set_check_msg "individual_time_steps_unit sub-suite failed (mode=${mode:-?}, pass=${pass_flag:-?}, legacy=${legacy:-?}, dropin=${dropin:-?}, ckpt=${ckpt:-?}, tuners=${tuners:-?}, wake=${wake:-?}, struct=${struct_fpe:-?})"
        return 1
    fi

    set_check_msg "ITS unit suite passed (${mode}): legacy contracts + drop-in API + checkpoint/restart + 4 auto-tuners + 2-ply wake conservation + struct/FPE"
    return 0
}

check_individual_hydro_multiscale_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/individual_hydro_multiscale_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale individual_hydro_multiscale_metrics.txt"
        return 1
    fi

    local mode pass_flag partial_events max_spread min_active zero_active
    local verify_ok snap_ok restart_ok mass_d mom_vs_g energy_d tracer_d rho_l1 p_l1 r_diff
    mode=$(awk '$1 == "mode" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    partial_events=$(awk '$1 == "partial_mesh_events" { print $2 }' "$metrics_file")
    max_spread=$(awk '$1 == "max_bin_spread" { print $2 }' "$metrics_file")
    min_active=$(awk '$1 == "min_active_fraction" { print $2 }' "$metrics_file")
    zero_active=$(awk '$1 == "zero_active_rank_events" { print $2 }' "$metrics_file")
    verify_ok=$(awk '$1 == "verify_partial_build_ok" { print $2 }' "$metrics_file")
    snap_ok=$(awk '$1 == "snapshot_autosync_ok" { print $2 }' "$metrics_file")
    restart_ok=$(awk '$1 == "restart_verified" { print $2 }' "$metrics_file")
    mass_d=$(awk '$1 == "mass_rel_drift" { print $2 }' "$metrics_file")
    mom_vs_g=$(awk '$1 == "momentum_global_vs_its_diff" { print $2 }' "$metrics_file")
    energy_d=$(awk '$1 == "energy_rel_drift" { print $2 }' "$metrics_file")
    tracer_d=$(awk '$1 == "tracer_rel_drift" { print $2 }' "$metrics_file")
    rho_l1=$(awk '$1 == "rho_profile_l1_rel_diff" { print $2 }' "$metrics_file")
    p_l1=$(awk '$1 == "p_profile_l1_rel_diff" { print $2 }' "$metrics_file")
    r_diff=$(awk '$1 == "shock_radius_rel_diff" { print $2 }' "$metrics_file")

    if [[ "$pass_flag" != "1" || "$verify_ok" != "1" || "$snap_ok" != "1" || "$restart_ok" != "1" ]]; then
        set_check_msg "individual_hydro_multiscale failed flags (pass=${pass_flag:-?}, verify=${verify_ok:-?}, snap=${snap_ok:-?}, restart=${restart_ok:-?})"
        return 1
    fi
    if ! is_finite_number "$mass_d" || ! is_finite_number "$mom_vs_g" ||
       ! is_finite_number "$energy_d" || ! is_finite_number "$tracer_d" ||
       ! is_finite_number "$rho_l1" || ! is_finite_number "$p_l1" || ! is_finite_number "$r_diff"; then
        set_check_msg "individual_hydro_multiscale emitted non-finite metric"
        return 1
    fi

    local trace_partial trace_hard_fallbacks
    trace_partial=$(awk '/INDIVIDUAL_MESH_BUILD/ && /result=partial/ { c++ } END { print c + 0 }' "$stdout_log")
    trace_hard_fallbacks=$(awk '/INDIVIDUAL_MESH_BUILD/ && /result=full/ && /attempts=[1-9]/ && !/reason=expanded_closure_threshold/ { c++ } END { print c + 0 }' "$stdout_log")
    if (( trace_partial < 1 || partial_events < 1 )); then
        set_check_msg "individual_hydro_multiscale executed no partial mesh builds (trace=${trace_partial}, events=${partial_events})"
        return 1
    fi
    if (( trace_hard_fallbacks > 0 )); then
        set_check_msg "individual_hydro_multiscale suffered ${trace_hard_fallbacks} hard partial-mesh fallback(s)"
        return 1
    fi
    if (( max_spread < 3 )); then
        set_check_msg "individual_hydro_multiscale bin spread ${max_spread} < 3"
        return 1
    fi
    if ! awk -v m="$mass_d" -v p="$mom_vs_g" -v e="$energy_d" -v t="$tracer_d" \
             -v rl="$rho_l1" -v pl="$p_l1" -v rd="$r_diff" \
             'BEGIN { exit !(m <= 1e-11 && p <= 1e-2 && e <= 1e-11 && t <= 1e-11 && rl <= 0.10 && pl <= 0.15 && rd <= 0.10) }'; then
        set_check_msg "individual_hydro_multiscale conservation/parity out of bounds (mass=${mass_d}, mom_vs_g=${mom_vs_g}, E=${energy_d}, tr=${tracer_d}, rho_L1=${rho_l1}, p_L1=${p_l1}, r_diff=${r_diff})"
        return 1
    fi

    set_check_msg "ITS hydro multiscale passed (${mode}): partial=${trace_partial}, hard_fallbacks=0, spread=${max_spread}, min_act=${min_active}, zero_act_ev=${zero_active}, rho_L1=${rho_l1}, mass_drift=${mass_d}"
    return 0
}

check_individual_self_gravity_fmm_amr_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/individual_self_gravity_fmm_amr_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale individual_self_gravity_fmm_amr_metrics.txt"
        return 1
    fi

    local mode pass_flag entered partial_ev max_spread refined removed one_shot
    local subset_evals pruned warm_solves warm_rebuilds err_amr err_growth growth_refreshed
    local mass_d post_mass_d eq_l1 eq_diff rho_diff
    mode=$(awk '$1 == "mode" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    entered=$(awk '$1 == "entered_individual_adaptively" { print $2 }' "$metrics_file")
    partial_ev=$(awk '$1 == "partial_events" { print $2 }' "$metrics_file")
    max_spread=$(awk '$1 == "max_bin_spread" { print $2 }' "$metrics_file")
    refined=$(awk '$1 == "total_refined" { print $2 }' "$metrics_file")
    removed=$(awk '$1 == "total_removed" { print $2 }' "$metrics_file")
    one_shot=$(awk '$1 == "one_shot_amr_executed" { print $2 }' "$metrics_file")
    subset_evals=$(awk '$1 == "fmm_subset_target_evals" { print $2 }' "$metrics_file")
    pruned=$(awk '$1 == "fmm_target_pruned_solves" { print $2 }' "$metrics_file")
    warm_solves=$(awk '$1 == "warm_fmm_solves" { print $2 }' "$metrics_file")
    warm_rebuilds=$(awk '$1 == "warm_let_rebuilds" { print $2 }' "$metrics_file")
    err_amr=$(awk '$1 == "direct_err_post_amr" { print $2 }' "$metrics_file")
    err_growth=$(awk '$1 == "direct_err_post_growth" { print $2 }' "$metrics_file")
    growth_refreshed=$(awk '$1 == "growth_accelerations_refreshed" { print $2 }' "$metrics_file")
    mass_d=$(awk '$1 == "mass_rel_drift" { print $2 }' "$metrics_file")
    post_mass_d=$(awk '$1 == "post_growth_mass_drift" { print $2 }' "$metrics_file")
    eq_l1=$(awk '$1 == "its_equilibrium_l1" { print $2 }' "$metrics_file")
    eq_diff=$(awk '$1 == "eq_l1_diff" { print $2 }' "$metrics_file")
    rho_diff=$(awk '$1 == "max_rho_rel_diff" { print $2 }' "$metrics_file")

    if [[ "$pass_flag" != "1" || "$entered" != "1" || "$one_shot" != "1" || "$growth_refreshed" != "1" ]]; then
        set_check_msg "individual_self_gravity_fmm_amr failed flags (pass=${pass_flag:-?}, adaptive_entry=${entered:-?}, one_shot=${one_shot:-?}, growth_refreshed=${growth_refreshed:-?})"
        return 1
    fi
    if ! is_finite_number "$err_amr" || ! is_finite_number "$err_growth" ||
       ! is_finite_number "$mass_d" || ! is_finite_number "$post_mass_d" ||
       ! is_finite_number "$eq_l1" || ! is_finite_number "$eq_diff" || ! is_finite_number "$rho_diff"; then
        set_check_msg "individual_self_gravity_fmm_amr emitted non-finite metric"
        return 1
    fi

    local trace_partial trace_hard_fallbacks
    trace_partial=$(awk '/INDIVIDUAL_MESH_BUILD/ && /result=partial/ { c++ } END { print c + 0 }' "$stdout_log")
    trace_hard_fallbacks=$(awk '/INDIVIDUAL_MESH_BUILD/ && /result=full/ && /attempts=[1-9]/ && !/reason=expanded_closure_threshold/ { c++ } END { print c + 0 }' "$stdout_log")
    if (( trace_partial < 1 || partial_ev < 1 )); then
        set_check_msg "individual_self_gravity_fmm_amr executed no partial mesh builds"
        return 1
    fi
    if (( trace_hard_fallbacks > 0 )); then
        set_check_msg "individual_self_gravity_fmm_amr suffered ${trace_hard_fallbacks} hard partial-mesh fallback(s)"
        return 1
    fi
    if (( max_spread < 2 || refined < 1 || removed < 1 || subset_evals < 1 )); then
        set_check_msg "individual_self_gravity_fmm_amr incomplete coverage (spread=${max_spread}, refined=${refined}, removed=${removed}, subset_fmm=${subset_evals})"
        return 1
    fi
    if [[ "$mode" == "mpi" ]] && (( pruned < 1 )); then
        set_check_msg "individual_self_gravity_fmm_amr had zero distributed FMM target-pruned solves in MPI mode"
        return 1
    fi
    if [[ "$mode" == "mpi" ]] && (( warm_rebuilds > 0 )); then
        set_check_msg "individual_self_gravity_fmm_amr triggered ${warm_rebuilds} warm FMM LET rebuild(s) across ${warm_solves} warm solves"
        return 1
    fi
    if ! awk -v ea="$err_amr" -v eg="$err_growth" -v m="$mass_d" -v pm="$post_mass_d" \
             -v eq="$eq_l1" -v ed="$eq_diff" -v rd="$rho_diff" \
             'BEGIN { exit !(ea <= 0.05 && eg <= 0.05 && m <= 1e-10 && pm <= 1e-10 && eq <= 0.08 && ed <= 0.04 && rd <= 0.15) }'; then
        set_check_msg "individual_self_gravity_fmm_amr accuracy/parity out of bounds (err_amr=${err_amr}, err_growth=${err_growth}, mass=${mass_d}, eq_l1=${eq_l1}, eq_diff=${eq_diff}, rho_diff=${rho_diff})"
        return 1
    fi

    set_check_msg "ITS self-gravity FMM+AMR passed (${mode}): adaptive_entry=1, partial=${trace_partial}, fallbacks=0, subset_fmm=${subset_evals}, pruned_fmm=${pruned}, warm_let_rebuilds=${warm_rebuilds}/${warm_solves}, amr=+${refined}/-${removed}, direct_err=${err_amr}/${err_growth}, eq_l1=${eq_l1}"
    return 0
}

check_individual_radhydro_multigroup_case() {
    local run_dir="$1"
    local run_start_epoch="$2"
    local stdout_log="$3"
    local stderr_log="$4"
    local metrics_file="${run_dir}/individual_radhydro_multigroup_metrics.txt"

    if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
        return 1
    fi
    if ! is_nonempty_and_newer "$metrics_file" "$run_start_epoch"; then
        set_check_msg "missing or stale individual_radhydro_multigroup_metrics.txt"
        return 1
    fi

    local mode pass_flag g_partial g_mass g_etot g_tg g_tr
    local m_partial m_spread m_post_amr m_ref m_rem m_restart m_dir_acc m_hist
    local c_growth m_mass m_etot m_tg m_tr m_spec
    mode=$(awk '$1 == "mode" { print $2 }' "$metrics_file")
    pass_flag=$(awk '$1 == "pass" { print $2 }' "$metrics_file")
    g_partial=$(awk '$1 == "grey_partial_events" { print $2 }' "$metrics_file")
    g_mass=$(awk '$1 == "grey_mass_drift" { print $2 }' "$metrics_file")
    g_etot=$(awk '$1 == "grey_etot_drift" { print $2 }' "$metrics_file")
    g_tg=$(awk '$1 == "grey_tg_l1" { print $2 }' "$metrics_file")
    g_tr=$(awk '$1 == "grey_tr_l1" { print $2 }' "$metrics_file")
    m_partial=$(awk '$1 == "mg_partial_events" { print $2 }' "$metrics_file")
    m_spread=$(awk '$1 == "mg_max_spread" { print $2 }' "$metrics_file")
    m_post_amr=$(awk '$1 == "mg_all_active_post_amr_events" { print $2 }' "$metrics_file")
    m_ref=$(awk '$1 == "mg_refined" { print $2 }' "$metrics_file")
    m_rem=$(awk '$1 == "mg_removed" { print $2 }' "$metrics_file")
    m_restart=$(awk '$1 == "mg_restart_verified" { print $2 }' "$metrics_file")
    m_dir_acc=$(awk '$1 == "mg_dirichlet_accepted" { print $2 }' "$metrics_file")
    m_hist=$(awk '$1 == "mg_history_complete" { print $2 }' "$metrics_file")
    c_growth=$(awk '$1 == "compton_hi_growth" { print $2 }' "$metrics_file")
    m_mass=$(awk '$1 == "mg_mass_drift" { print $2 }' "$metrics_file")
    m_etot=$(awk '$1 == "mg_etot_drift" { print $2 }' "$metrics_file")
    m_tg=$(awk '$1 == "mg_tg_l1" { print $2 }' "$metrics_file")
    m_tr=$(awk '$1 == "mg_tr_l1" { print $2 }' "$metrics_file")
    m_spec=$(awk '$1 == "mg_spec_l1" { print $2 }' "$metrics_file")

    if [[ "$pass_flag" != "1" || "$m_restart" != "1" || "$m_hist" != "1" ]]; then
        set_check_msg "individual_radhydro_multigroup failed flags (pass=${pass_flag:-?}, restart=${m_restart:-?}, history_complete=${m_hist:-?})"
        return 1
    fi
    if ! is_finite_number "$g_mass" || ! is_finite_number "$g_etot" ||
       ! is_finite_number "$g_tg" || ! is_finite_number "$g_tr" ||
       ! is_finite_number "$c_growth" || ! is_finite_number "$m_mass" ||
       ! is_finite_number "$m_etot" || ! is_finite_number "$m_tg" ||
       ! is_finite_number "$m_tr" || ! is_finite_number "$m_spec"; then
        set_check_msg "individual_radhydro_multigroup emitted non-finite metric"
        return 1
    fi

    local trace_partial trace_hard_fallbacks mace_loaded
    trace_partial=$(awk '/INDIVIDUAL_MESH_BUILD/ && /result=partial/ { c++ } END { print c + 0 }' "$stdout_log")
    trace_hard_fallbacks=$(awk '/INDIVIDUAL_MESH_BUILD/ && /result=full/ && /attempts=[1-9]/ && !/reason=expanded_closure_threshold/ { c++ } END { print c + 0 }' "$stdout_log")
    mace_loaded=$(grep -c '\[mace\]' "$stdout_log" || true)
    if (( trace_partial < 1 || g_partial < 1 || m_partial < 1 )); then
        set_check_msg "individual_radhydro_multigroup executed insufficient partial builds (trace=${trace_partial}, grey=${g_partial}, mg=${m_partial})"
        return 1
    fi
    if (( trace_hard_fallbacks > 0 )); then
        set_check_msg "individual_radhydro_multigroup suffered ${trace_hard_fallbacks} hard partial-mesh fallback(s)"
        return 1
    fi
    if (( mace_loaded < 1 || m_dir_acc < 1 || m_spread < 2 || m_ref < 1 || m_rem < 1 || m_post_amr < 1 )); then
        set_check_msg "individual_radhydro_multigroup incomplete coverage (mace=${mace_loaded}, dirichlet=${m_dir_acc}, spread=${m_spread}, amr=+${m_ref}/-${m_rem}, post_amr=${m_post_amr})"
        return 1
    fi
    if ! awk -v gm="$g_mass" -v ge="$g_etot" -v gtg="$g_tg" -v gtr="$g_tr" \
             -v cg="$c_growth" -v mm="$m_mass" -v me="$m_etot" \
             -v mtg="$m_tg" -v mtr="$m_tr" -v ms="$m_spec" \
             'BEGIN { exit !(gm <= 1e-10 && ge <= 5e-3 && gtg <= 0.08 && gtr <= 0.08 && cg > 1e-4 && mm <= 1e-10 && me <= 5e-3 && mtg <= 0.08 && mtr <= 0.08 && ms <= 0.08) }'; then
        set_check_msg "individual_radhydro_multigroup accuracy/Compton/conservation out of bounds (grey_tg=${g_tg}, mg_tg=${m_tg}, mg_tr=${m_tr}, spec=${m_spec}, compton_hi=${c_growth}, etot=${m_etot})"
        return 1
    fi

    set_check_msg "ITS rad-hydro Grey+DiffusionForce & 16g MG+Compton+Doppler+AMR passed (${mode}): partial=${trace_partial}, fallbacks=0, dirichlet=${m_dir_acc}, compton_hi=+${c_growth}, tg_L1=${m_tg}, tr_L1=${m_tr}, spec_L1=${m_spec}"
    return 0
}
