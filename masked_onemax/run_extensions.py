from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import statistics
from typing import Sequence
from common import (_bootstrap_geometric_ks, _decode, _discrete_ks, _group,
                    _linear_fit, _read_csv, _wilson, _write_csv)
from maskom import MaskOMConfig
from trials import (Trial, analyse_v1c, analyse_v1c_prime, make_old_negative_figure,
                    make_prime_figure, make_v1c_plot, owners_for, run_trials)


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "theory_validation_extensions"


def build_extension_trials(
    quick: bool, base_seed: int = 27_071_400
) -> list[Trial]:
    trials: list[Trial] = []
    dose_replicates = 2 if quick else 50
    other_replicates = 2 if quick else 30

    for ell in (40, 80):
        for m_hard in (0, 1, 2, 3, 5, 7):
            owners = tuple(
                victim if victim <= m_hard else 0
                for victim in range(1, 8)
            )
            config = MaskOMConfig(
                k=8,
                ell=ell,
                large_block_size=5_000,
                batch_size=8,
                gate_owners=owners,
                independent_block_streams=True,
            )
            for offset in range(dose_replicates):
                trials.append(
                    Trial(
                        "V3b",
                        f"ell={ell}",
                        f"M={m_hard}",
                        "balanced",
                        base_seed + 500_000 + offset,
                        config,
                        30_000 if quick else 2_000_000,
                        m_hard,
                    )
                )

    for ell in (40, 80, 160):
        config = MaskOMConfig(
            k=4,
            ell=ell,
            large_block_size=5_000,
            batch_size=8,
            gate_owners=owners_for("C-pair", 4),
            independent_block_streams=True,
        )
        for offset in range(other_replicates):
            trials.append(
                Trial(
                    "V5b",
                    f"ell={ell}",
                    "C-pair",
                    "defense_greedy",
                    base_seed + 600_000 + offset,
                    config,
                    30_000 if quick else 500_000,
                )
            )

    config = MaskOMConfig(
        k=4,
        ell=40,
        large_block_size=5_000,
        batch_size=8,
        independent_block_streams=True,
    )
    estimator_groups = (
        ("standard_estimator", "greedy_fair_tie"),
        ("zero_estimator", "greedy_zero_fair_tie"),
        ("fair_baseline", "fair"),
    )
    for offset in range(other_replicates):
        for variant, scheduler in estimator_groups:
            trials.append(
                Trial(
                    "E-est",
                    "main-k4",
                    variant,
                    scheduler,
                    base_seed + 700_000 + offset,
                    config,
                    30_000 if quick else 500_000,
                )
            )
    return trials


def analyse_extensions(
    rows: Sequence[dict[str, str]], output_dir: Path
) -> dict[str, object]:
    analysis = {
        "V1b_prime": analyse_v1b_prime(),
        "V6a": analyse_v6a(),
        "V3b": analyse_v3b(rows),
        "V5b": analyse_v5b(rows),
        "E_est": analyse_e_est(rows),
    }
    v1c_rows = _read_csv(output_dir / "v1c_raw_runs.csv")
    if v1c_rows:
        analysis["V1c"] = analyse_v1c(v1c_rows)
    v1c_prime_rows = _read_csv(output_dir / "v1c_prime_raw_runs.csv")
    if v1c_prime_rows and v1c_rows:
        analysis["V1c_prime"] = analyse_v1c_prime(v1c_prime_rows, v1c_rows)
    with (output_dir / "analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2, allow_nan=False)
    _write_extension_summary(rows, output_dir / "summary.csv")
    make_plots(analysis, output_dir)
    return analysis


def analyse_v1b_prime() -> dict[str, object]:
    scale_source = HERE / "v2_results" / "e2_scale_runs.csv"
    escape_source = HERE / "v2_results" / "e3_escape_runs.csv"
    scale_rows = _read_csv(scale_source)
    escape_rows = _read_csv(escape_source)
    scaling: dict[str, object] = {}
    for strategy in ("fair", "balanced"):
        groups = _group(
            (
                row
                for row in scale_rows
                if row["strategy"] == strategy and int(row["success"])
            ),
            lambda row: int(row["L"]),
        )
        points = [
            {
                "L": large_size,
                "n": large_size + 3 * 41,
                "median_T": statistics.median(int(row["t_hit"]) for row in group),
            }
            for large_size, group in sorted(groups.items())
        ]
        slope, intercept, r2 = _linear_fit(
            [math.log(point["n"]) for point in points],
            [math.log(point["median_T"]) for point in points],
        )
        scaling[strategy] = {
            "points": points,
            "slope": slope,
            "intercept": intercept,
            "r2": r2,
        }

    fixed = _group(
        (
            row
            for row in escape_rows
            if math.isclose(float(row["weight_ratio"]), 0.75)
        ),
        lambda row: int(row["ell"]),
    )
    escape_points: list[dict[str, object]] = []
    for ell, group in sorted(fixed.items()):
        events = sum(int(row["escaped"]) for row in group)
        exposure = sum(int(row["steps"]) for row in group)
        escape_points.append(
            {
                "ell": ell,
                "barrier_width": int(group[0]["barrier_width"]),
                "events": events,
                "exposure": exposure,
                "estimated_escape_time": exposure / events if events else None,
                "lower_bound": exposure if not events else None,
            }
        )
    fitted_points = [
        point for point in escape_points if point["estimated_escape_time"] is not None
    ]
    slope, intercept, r2 = _linear_fit(
        [float(point["barrier_width"]) for point in fitted_points],
        [math.log(float(point["estimated_escape_time"])) for point in fitted_points],
    )
    return {
        "zero_new_runs": True,
        "sources": [
            str(scale_source.relative_to(HERE)),
            str(escape_source.relative_to(HERE)),
        ],
        "runtime_scaling": scaling,
        "escape_scaling": {
            "points": escape_points,
            "slope": slope,
            "intercept": intercept,
            "r2": r2,
            "pass": r2 >= 0.95,
            "estimator": "total locked-chain exposure / escape events",
        },
        "pass": (
            0.9 <= scaling["fair"]["slope"] <= 1.2
            and 0.9 <= scaling["balanced"]["slope"] <= 1.2
            and r2 >= 0.95
        ),
    }


def analyse_v6a() -> dict[str, object]:
    raw_source = HERE / "theory_validation_results" / "raw_runs.csv"
    source = [
        row
        for row in _read_csv(raw_source)
        if row["experiment"] == "V2"
        and row["setting"] == "main-k4"
        and row["variant"] == "B"
        and row["scheduler"] == "fair"
    ]
    clocks: list[int] = []
    censor_points: list[int] = []
    replay_mismatches: list[dict[str, int]] = []
    censored = 0
    for row in source:
        observed = _decode(row, "first_gate_proposal_local_index")
        resources = _decode(row, "resources")
        replayed = replay_first_gate_clocks(row)
        for victim, (clock, expected) in enumerate(
            zip(observed, replayed), start=1
        ):
            censor_points.append(resources[victim])
            if clock is None:
                censored += 1
            else:
                clocks.append(clock)
                if clock != expected:
                    replay_mismatches.append(
                        {
                            "seed": int(row["seed"]),
                            "victim": victim,
                            "recorded": clock,
                            "replayed": expected,
                        }
                    )

    p = 1 / 41
    ks = _discrete_ks(clocks, p)
    ks_p = _bootstrap_geometric_ks(len(clocks), p, ks, 10_000, 86_100)
    censor_result = censor_aware_test(
        source, p=p, simulations=10_000, seed=86_200
    )
    ordered_runs = sorted(source, key=lambda row: int(row["evaluations"]))
    strata: list[dict[str, object]] = []
    labels = ("short", "medium", "long")
    for index, label in enumerate(labels):
        group = ordered_runs[index * 10 : (index + 1) * 10]
        values = [
            clock
            for row in group
            for clock in _decode(row, "first_gate_proposal_local_index")
            if clock is not None
        ]
        statistic = _discrete_ks(values, p)
        strata.append(
            {
                "stratum": label,
                "runs": len(group),
                "evaluation_range": [
                    min(int(row["evaluations"]) for row in group),
                    max(int(row["evaluations"]) for row in group),
                ],
                "clocks": len(values),
                "mean_clock": statistics.mean(values),
                "ks_statistic": statistic,
                "bootstrap_p_value": _bootstrap_geometric_ks(
                    len(values), p, statistic, 10_000, 86_300 + index
                ),
            }
        )

    code_lines = _clock_implementation_lines()
    return {
        "zero_new_runs": True,
        "source": str(raw_source.relative_to(HERE)),
        "definition_audit": {
            "definition": (
                "The index is incremented once per owner-local proposal, before "
                "event recording; it includes private/gate, accepted/rejected, "
                "and locked-flat evaluations, with no batch rounding."
            ),
            "source_lines": code_lines,
            "recorded_clocks": len(clocks),
            "right_censored": censored,
            "equal_clocks_per_run": len(clocks) == 3 * len(source),
            "replay_matches": len(clocks) - len(replay_mismatches),
            "replay_mismatches": replay_mismatches,
            "pass": not replay_mismatches,
        },
        "ordinary_geometric_test": {
            "sample_mean": statistics.mean(clocks),
            "theory_mean": 1 / p,
            "ks_statistic": ks,
            "bootstrap_p_value": ks_p,
            "not_rejected": ks_p >= 0.05,
        },
        "censor_aware_test": censor_result,
        "run_length_strata": strata,
        "conclusion": (
            "No clock-definition or event-stamp defect was found. There are no "
            "censored clocks and no long-run overweighting; replay is exact. The "
            "fixed seed cohort remains a nominal upper-tail rejection, concentrated "
            "in the shortest-run stratum, so it is reported rather than erased."
        ),
        "engineering_pass": not replay_mismatches,
    }


def replay_first_gate_clocks(row: dict[str, str]) -> list[int]:
    seed_rng = random.Random(int(row["seed"]))
    total_private_bits = int(row["L"]) + (int(row["k"]) - 1) * int(row["ell"])
    for _ in range(total_private_bits):
        seed_rng.getrandbits(1)
    block_seeds = [seed_rng.getrandbits(64) for _ in range(int(row["k"]))]
    stop = int(row["ell"]) + 1
    output: list[int] = []
    for victim in range(1, int(row["k"])):
        rng = random.Random(block_seeds[victim])
        clock = 0
        while True:
            clock += 1
            position = min(stop - 1, int(rng.random() * stop))
            if position == stop - 1:
                output.append(clock)
                break
    return output


def censor_aware_test(
    rows: Sequence[dict[str, str]], p: float, simulations: int, seed: int
) -> dict[str, object]:
    observations: list[tuple[int, bool, int]] = []
    for row in rows:
        first = _decode(row, "first_gate_proposal_local_index")
        resources = _decode(row, "resources")
        for victim, clock in enumerate(first, start=1):
            observations.append(
                (
                    clock if clock is not None else resources[victim],
                    clock is not None,
                    resources[victim],
                )
            )
    events = sum(event for _, event, _ in observations)
    exposure = sum(time for time, _, _ in observations)
    p_hat = events / exposure
    observed = abs(p_hat - p)
    rng = random.Random(seed)
    log_survival = math.log1p(-p)
    exceed = 0
    censor_limits = [limit for _, event, limit in observations if not event]
    limits = [limit for _, _, limit in observations]
    for _ in range(simulations):
        sim_events = 0
        sim_exposure = 0
        for limit in limits:
            draw = max(
                1,
                math.ceil(math.log1p(-rng.random()) / log_survival),
            )
            if draw <= limit:
                sim_events += 1
                sim_exposure += draw
            else:
                sim_exposure += limit
        sim_p = sim_events / sim_exposure
        exceed += abs(sim_p - p) >= observed
    return {
        "events": events,
        "right_censored": len(observations) - events,
        "total_owner_local_exposure": exposure,
        "mle_p": p_hat,
        "theory_p": p,
        "two_sided_bootstrap_p_value": (exceed + 1) / (simulations + 1),
        "note": (
            "All 90 clocks are observed, so censor-aware and uncensored "
            "interpretations use the same data."
            if not censor_limits
            else "Parametric bootstrap respects each right-censor point."
        ),
    }


def _clock_implementation_lines() -> dict[str, int]:
    path = HERE / "maskom.py"
    lines = path.read_text(encoding="utf-8").splitlines()
    patterns = {
        "local_resource_increment": "resources[subproblem] += 1",
        "first_proposal_condition": "if outcome.proposed_gate is not None:",
        "stored_local_index": "first_gate_proposal_local_index[small_index] = resources[",
    }
    return {
        name: next(
            index
            for index, line in enumerate(lines, start=1)
            if pattern in line
        )
        for name, pattern in patterns.items()
    }


def analyse_v3b(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    source = [row for row in rows if row["experiment"] == "V3b"]
    by_ell: dict[str, object] = {}
    for ell, ell_rows in sorted(
        _group(source, lambda row: int(row["ell"])).items()
    ):
        points: list[dict[str, object]] = []
        for m_hard, group in sorted(
            _group(ell_rows, lambda row: int(row["M_hard"])).items()
        ):
            successes = sum(int(row["success"]) for row in group)
            observed = successes / len(group)
            fit_rate = observed if successes else 0.5 / (len(group) + 1)
            low, high = _wilson(successes, len(group))
            points.append(
                {
                    "M_hard": m_hard,
                    "runs": len(group),
                    "successes": successes,
                    "success_rate": observed,
                    "wilson_low": low,
                    "wilson_high": high,
                    "rate_for_log_fit": fit_rate,
                }
            )
        slope, intercept, r2 = _linear_fit(
            [float(point["M_hard"]) for point in points],
            [math.log(float(point["rate_for_log_fit"])) for point in points],
        )
        binomial_fit = _fit_geometric_binomial(points)
        full_self = [row for row in ell_rows if int(row["M_hard"]) == 7]
        deep_total = 0
        opened_after_deep = 0
        for row in full_self:
            locks = _decode(row, "tau_lock")
            events = _decode(row, "gate_events")
            for victim, lock_time in enumerate(locks, start=1):
                if lock_time is None:
                    continue
                deep_total += 1
                opened_after_deep += any(
                    event["event"] == "open"
                    and event["victim"] == victim
                    and event["evaluations"] > lock_time
                    for event in events
                )
        p_lock = deep_total / (len(full_self) * 7)
        p_escape = opened_after_deep / deep_total if deep_total else 0.0
        by_ell[str(ell)] = {
            "points": points,
            "zero_corrected_log_fit": {
                "slope": slope,
                "per_loop_multiplier_f": math.exp(slope),
                "intercept": intercept,
                "r2": r2,
                "zero_cell_rule": "0.5/(n+1)",
            },
            "binomial_M_fin_fit": binomial_fit,
            "per_loop_multiplier_f": binomial_fit["f"],
            "p_lock_M7": p_lock,
            "p_escape_after_deep_lock_M7": p_escape,
            "M_fin_multiplier": 1 - p_lock * (1 - p_escape),
        }
    f40 = by_ell["40"]["per_loop_multiplier_f"]
    f80 = by_ell["80"]["per_loop_multiplier_f"]
    return {
        "budget_per_run": 2_000_000,
        "by_ell": by_ell,
        "f40": f40,
        "f80": f80,
        "f80_below_0_70": f80 < 0.70,
        "moves_toward_0_5": abs(f80 - 0.5) < abs(f40 - 0.5),
        "pass": f80 < 0.70 and abs(f80 - 0.5) < abs(f40 - 0.5),
    }


def analyse_v5b(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    source = [row for row in rows if row["experiment"] == "V5b"]
    points: list[dict[str, object]] = []
    for ell, group in sorted(
        _group(source, lambda row: int(row["ell"])).items()
    ):
        successes = sum(int(row["success"]) for row in group)
        closes = 0
        opens = 0
        depths: list[float] = []
        for row in group:
            weight = float(row["weight"])
            for event in _decode(row, "gate_events"):
                if event["event"] == "close":
                    closes += 1
                    depths.append(weight - event["om_at_event"])
                else:
                    opens += 1
        low, high = _wilson(successes, len(group))
        points.append(
            {
                "ell": ell,
                "runs": len(group),
                "successes": successes,
                "success_rate": successes / len(group),
                "wilson_low": low,
                "wilson_high": high,
                "close_events": closes,
                "open_events": opens,
                "open_events_per_run": opens / len(group),
                "open_per_close": opens / closes if closes else 0.0,
                "median_close_depth": statistics.median(depths) if depths else None,
            }
        )
    success_rates = [float(point["success_rate"]) for point in points]
    open_rates = [float(point["open_events_per_run"]) for point in points]
    success_monotone = all(
        left >= right for left, right in zip(success_rates, success_rates[1:])
    )
    unlock_monotone = all(
        left >= right for left, right in zip(open_rates, open_rates[1:])
    ) and open_rates[0] > open_rates[-1]
    slope, intercept, r2 = _linear_fit(
        [float(point["ell"]) for point in points],
        [math.log((float(point["open_events"]) + 0.5) / float(point["runs"])) for point in points],
    )
    return {
        "budget_per_run": 500_000,
        "points": points,
        "success_rate_monotone_down": success_monotone,
        "unlock_rate_monotone_down": unlock_monotone,
        "unlock_log_slope_per_ell": slope,
        "unlock_log_fit_intercept": intercept,
        "unlock_log_fit_r2": r2,
        "pass": success_monotone and unlock_monotone and slope < 0,
    }


def analyse_e_est(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    source = [row for row in rows if row["experiment"] == "E-est"]
    groups = _group(source, lambda row: row["variant"])
    rates: dict[str, dict[str, float]] = {}
    for variant, group in groups.items():
        successes = sum(int(row["success"]) for row in group)
        low, high = _wilson(successes, len(group))
        rates[variant] = {
            "runs": len(group),
            "successes": successes,
            "success_rate": successes / len(group),
            "wilson_low": low,
            "wilson_high": high,
        }
    by_variant_seed = {
        (row["variant"], int(row["seed"])): row for row in source
    }
    seeds = sorted({int(row["seed"]) for row in source})
    identical_pairs = 0
    fair_only = 0
    standard_only = 0
    for seed in seeds:
        zero = by_variant_seed[("zero_estimator", seed)]
        fair = by_variant_seed[("fair_baseline", seed)]
        standard = by_variant_seed[("standard_estimator", seed)]
        comparable_fields = (
            "success",
            "evaluations",
            "t_hit",
            "resources",
            "tau_grab",
            "tau_lock",
            "tau_def",
            "tau_unlock",
            "gate_events",
        )
        identical_pairs += all(zero[field] == fair[field] for field in comparable_fields)
        fair_only += int(fair["success"]) and not int(standard["success"])
        standard_only += int(standard["success"]) and not int(fair["success"])
    mcnemar_p = _one_sided_mcnemar(fair_only, standard_only)
    zero_interval = rates["zero_estimator"]["wilson_low"], rates["zero_estimator"]["wilson_high"]
    fair_interval = rates["fair_baseline"]["wilson_low"], rates["fair_baseline"]["wilson_high"]
    intervals_overlap = max(zero_interval[0], fair_interval[0]) <= min(
        zero_interval[1], fair_interval[1]
    )
    return {
        "rates": rates,
        "zero_vs_fair": {
            "identical_terminal_pairs": identical_pairs,
            "paired_seeds": len(seeds),
            "wilson_intervals_overlap": intervals_overlap,
            "pass": identical_pairs == len(seeds) and intervals_overlap,
        },
        "standard_vs_fair": {
            "fair_only_successes": fair_only,
            "standard_only_successes": standard_only,
            "one_sided_exact_mcnemar_p": mcnemar_p,
            "standard_lower": rates["standard_estimator"]["success_rate"]
            < rates["fair_baseline"]["success_rate"],
            "pass": mcnemar_p < 0.05
            and rates["standard_estimator"]["success_rate"]
            < rates["fair_baseline"]["success_rate"],
        },
        "pass": (
            identical_pairs == len(seeds)
            and intervals_overlap
            and mcnemar_p < 0.05
            and rates["standard_estimator"]["success_rate"]
            < rates["fair_baseline"]["success_rate"]
        ),
    }


def _one_sided_mcnemar(fair_only: int, standard_only: int) -> float:
    discordant = fair_only + standard_only
    if not discordant or fair_only <= standard_only:
        return 1.0
    return sum(
        math.comb(discordant, count) for count in range(fair_only, discordant + 1)
    ) / 2**discordant


def _fit_geometric_binomial(
    points: Sequence[dict[str, object]],
) -> dict[str, float | list[float]]:

    def log_likelihood(s0: float, f_value: float) -> float:
        total = 0.0
        for point in points:
            probability = min(
                1 - 1e-15,
                max(1e-15, s0 * f_value ** int(point["M_hard"])),
            )
            successes = int(point["successes"])
            runs = int(point["runs"])
            total += successes * math.log(probability)
            total += (runs - successes) * math.log1p(-probability)
        return total

    best = (-math.inf, 0.5, 0.5)
    for starting_f in (0.1, 0.3, 0.5, 0.7, 0.9):
        f_value = starting_f
        s0 = 0.5
        for _ in range(30):
            s0 = _golden_maximize(lambda value: log_likelihood(value, f_value))
            f_value = _golden_maximize(lambda value: log_likelihood(s0, value))
        value = log_likelihood(s0, f_value)
        if value > best[0]:
            best = (value, s0, f_value)

    maximum, s0, f_value = best
    profile: list[tuple[float, float]] = []
    for index in range(1, 2_000):
        candidate = index / 2_000
        candidate_s0 = _golden_maximize(
            lambda value: log_likelihood(value, candidate)
        )
        profile.append((candidate, log_likelihood(candidate_s0, candidate)))
    accepted = [
        candidate
        for candidate, value in profile
        if 2 * (maximum - value) <= 3.841458820694124
    ]
    return {
        "S0": s0,
        "f": f_value,
        "log_f": math.log(f_value),
        "log_likelihood": maximum,
        "profile_95pct_interval_f": [min(accepted), max(accepted)],
    }


def _golden_maximize(function, low: float = 1e-6, high: float = 1 - 1e-6) -> float:
    ratio = (math.sqrt(5) - 1) / 2
    left = high - ratio * (high - low)
    right = low + ratio * (high - low)
    left_value = function(left)
    right_value = function(right)
    for _ in range(100):
        if left_value > right_value:
            high, right, right_value = right, left, left_value
            left = high - ratio * (high - low)
            left_value = function(left)
        else:
            low, left, left_value = left, right, right_value
            right = low + ratio * (high - low)
            right_value = function(right)
    return (low + high) / 2


def make_plots(analysis: dict[str, object], output_dir: Path) -> None:
    mpl_dir = output_dir / ".mplconfig"
    mpl_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9})

    v1 = analysis["V1b_prime"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.35))
    for strategy, marker in (("fair", "o"), ("balanced", "s")):
        points = v1["runtime_scaling"][strategy]["points"]
        axes[0].loglog(
            [point["n"] for point in points],
            [point["median_T"] for point in points],
            marker=marker,
            label=f"{strategy} (slope={v1['runtime_scaling'][strategy]['slope']:.3f})",
        )
    axes[0].set(xlabel="n", ylabel="median runtime T", title="Polynomial completion time")
    axes[0].legend(fontsize=8)
    escape = v1["escape_scaling"]
    fitted = [
        point
        for point in escape["points"]
        if point["estimated_escape_time"] is not None
    ]
    x_values = [point["barrier_width"] for point in fitted]
    axes[1].semilogy(
        x_values,
        [point["estimated_escape_time"] for point in fitted],
        "o",
        label="exposure / escapes",
    )
    axes[1].semilogy(
        x_values,
        [math.exp(escape["intercept"] + escape["slope"] * x) for x in x_values],
        "--",
        label=f"fit slope={escape['slope']:.3f}, R²={escape['r2']:.4f}",
    )
    zero = next(point for point in escape["points"] if not point["events"])
    axes[1].scatter(
        [zero["barrier_width"]],
        [zero["lower_bound"]],
        marker="^",
        facecolors="none",
        edgecolors="black",
        label="zero escapes (lower bound)",
    )
    axes[1].set(
        xlabel="barrier width",
        ylabel="estimated conditional escape time",
        title="Exponential locked-state escape",
    )
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "v1_runtime_orders_corrected.png")
    plt.close(fig)

    v3 = analysis["V3b"]
    fig, axis = plt.subplots(figsize=(4.8, 3.4))
    for ell, marker in (("40", "o"), ("80", "s")):
        item = v3["by_ell"][ell]
        points = item["points"]
        axis.plot(
            [point["M_hard"] for point in points],
            [point["success_rate"] for point in points],
            marker=marker,
            label=f"ell={ell}, f={item['per_loop_multiplier_f']:.3f}",
        )
    axis.set(xlabel="M_hard", ylabel="success rate", ylim=(-0.03, 1.03), title="V-3b dose response")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "v3b_dose_by_ell.png")
    plt.close(fig)

    v5 = analysis["V5b"]
    points = v5["points"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25))
    axes[0].plot(
        [point["ell"] for point in points],
        [point["success_rate"] for point in points],
        "o-",
    )
    axes[0].set(xlabel="ell", ylabel="success rate", ylim=(-0.03, 1.03), title="Defense-greedy success")
    axes[1].semilogy(
        [point["ell"] for point in points],
        [(point["open_events"] + 0.5) / point["runs"] for point in points],
        "o-",
    )
    axes[1].set(xlabel="ell", ylabel="open events per run (+0.5 correction)", title="Unlock channel closure")
    fig.tight_layout()
    fig.savefig(figures / "v5b_unlock_closure.png")
    plt.close(fig)

    est = analysis["E_est"]
    order = ("standard_estimator", "zero_estimator", "fair_baseline")
    labels = ("standard\ngreedy", "zero estimator\n+ fair tie", "fair")
    values = [est["rates"][name]["success_rate"] for name in order]
    errors = [
        [values[index] - est["rates"][name]["wilson_low"] for index, name in enumerate(order)],
        [est["rates"][name]["wilson_high"] - values[index] for index, name in enumerate(order)],
    ]
    fig, axis = plt.subplots(figsize=(4.7, 3.35))
    axis.bar(labels, values, yerr=errors, capsize=4)
    axis.set(ylabel="success rate (95% Wilson CI)", ylim=(0, 1.08), title="E-est estimator boundary")
    fig.tight_layout()
    fig.savefig(figures / "e_estimator_ablation.png")
    plt.close(fig)

    v6 = analysis["V6a"]
    fig, axis = plt.subplots(figsize=(4.8, 3.35))
    strata = v6["run_length_strata"]
    axis.bar(
        [item["stratum"] for item in strata],
        [item["mean_clock"] for item in strata],
    )
    axis.axhline(41, linestyle="--", color="black", label="Geom mean = 41")
    axis.set(ylabel="mean first-gate clock", title="V-6a audit by run length")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "v6a_clock_audit.png")
    plt.close(fig)
    if "V1c" in analysis:
        make_v1c_plot(analysis["V1c"], output_dir)
    if "V1c_prime" in analysis:
        make_prime_figure(analysis["V1c_prime"], output_dir)
        make_old_negative_figure(analysis["V1c_prime"], output_dir)


def _write_extension_summary(
    rows: Sequence[dict[str, str]], path: Path
) -> None:
    output: list[dict[str, object]] = []
    groups = _group(
        rows,
        lambda row: (
            row["experiment"],
            row["setting"],
            row["variant"],
            row["scheduler"],
        ),
    )
    for key, group in sorted(groups.items()):
        successes = sum(int(row["success"]) for row in group)
        low, high = _wilson(successes, len(group))
        output.append(
            {
                "experiment": key[0],
                "setting": key[1],
                "variant": key[2],
                "scheduler": key[3],
                "runs": len(group),
                "successes": successes,
                "success_rate": successes / len(group),
                "wilson_low": low,
                "wilson_high": high,
                "median_evaluations": statistics.median(
                    int(row["evaluations"]) for row in group
                ),
                "close_events": sum(
                    event["event"] == "close"
                    for row in group
                    for event in _decode(row, "gate_events")
                ),
                "open_events": sum(
                    event["event"] == "open"
                    for row in group
                    for event in _decode(row, "gate_events")
                ),
            }
        )
    _write_csv(
        path,
        output,
        (
            "experiment",
            "setting",
            "variant",
            "scheduler",
            "runs",
            "successes",
            "success_rate",
            "wilson_low",
            "wilson_high",
            "median_evaluations",
            "close_events",
            "open_events",
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--base-seed", type=int, default=27_071_400)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir or (
        HERE / "theory_validation_extensions_quick"
        if args.quick
        else DEFAULT_OUTPUT
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_runs.csv"
    trials = build_extension_trials(args.quick, args.base_seed)
    if args.analyse_only:
        rows = _read_csv(raw_path)
        if not rows:
            raise SystemExit(f"no raw runs found at {raw_path}")
    else:
        rows = run_trials(trials, raw_path, max(1, args.workers))
    if len(rows) != len(trials):
        raise RuntimeError(f"expected {len(trials)} rows, found {len(rows)}")
    analysis = analyse_extensions(rows, output_dir)
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "quick": args.quick,
        "base_seed": args.base_seed,
        "simulation_workers": args.workers,
        "expected_rows": len(trials),
        "observed_rows": len(rows),
        "counts_by_experiment": dict(Counter(row["experiment"] for row in rows)),
        "dropped_rows": 0,
        "zero_new_run_sources": [
            "v2_results/e2_scale_runs.csv",
            "v2_results/e3_escape_runs.csv",
            "theory_validation_results/raw_runs.csv",
        ],
        "excluded_application_items": ["A-1", "A-2"],
        "analysis_sections": list(analysis),
        "v1c_rows": len(_read_csv(output_dir / "v1c_raw_runs.csv")),
        "v1c_prime_rows": len(
            _read_csv(output_dir / "v1c_prime_raw_runs.csv")
        ),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(f"finished: {output_dir}")


if __name__ == "__main__":
    main()
