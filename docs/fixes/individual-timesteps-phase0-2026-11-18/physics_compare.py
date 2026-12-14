#!/usr/bin/env python3
"""Quantitative physics verification suite for RICH Wave 1 (and beyond).

Compares candidate runs against baseline runs (and optional baseline repeat
spread or global reference) across both text run logs and HDF5 full snapshots.

Subcommands:
  logs       Parse stdout (+ auto-detected companion stderr) logs and compare
             conserved totals, TDE_SINK accretion, momentum-positivity closures,
             positivity continuations, radiation rejections/retries, min dt,
             AMR/cell counts, FMM direct-sum errors, and phase timing breakdowns.
  snapshots  Compare multi-rank HDF5 snapshots (snap_full_*.h5) for NaN/Inf/sign
             sanity, global conserved integrals, log-spaced radial shell profiles
             around the BH origin (0,0,0), stable-ID matched L1/L2 norms, and
             radial-bin volume/mass-weighted L1/L2 norms.
  report     Combined logs + snapshots verification report with overall verdict.

Examples:
  physics_compare.py logs \\
      --baseline C1=runs/.../exp_ARM_C1_10525926.txt C2=runs/.../exp_ARM_C2_10525926.txt \\
      --candidate C3=runs/.../exp_ARM_C3_10525926.txt

  physics_compare.py snapshots \\
      --baseline /data/users/elads/TDE_F51_ADAPT/.../snap_full_76.h5 \\
      --candidate /data/users/elads/TDE_F47_ADAPT/.../snap_full_76.h5 \\
      --global-ref /data/users/elads/TDE_G50_GLOBAL/.../snap_full_76.h5
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

import h5py
import numpy as np


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

FLOAT_RE = r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|nan|NaN|inf|Inf|-inf|-Inf'
KV_RE = re.compile(r'([A-Za-z0-9_.-]+)=([^\s|]+)')


def ParseFloat(Text, Default=float('nan')):
    if Text is None or Text == 'none':
        return Default
    try:
        return float(Text)
    except ValueError:
        return Default


def ParseInt(Text, Default=0):
    if Text is None or Text == 'none':
        return Default
    try:
        return int(float(Text))
    except ValueError:
        return Default


def ParseKV(Line):
    return dict(KV_RE.findall(Line))


def RelDiff(Cand, Base, Floor=1e-300):
    if not (math.isfinite(Cand) and math.isfinite(Base)):
        return float('nan')
    Denom = max(abs(Base), Floor)
    if abs(Cand - Base) == 0.0:
        return 0.0
    return (Cand - Base) / Denom


def AbsRelDiff(Cand, Base, Floor=1e-300):
    R = RelDiff(Cand, Base, Floor=Floor)
    return abs(R) if math.isfinite(R) else float('nan')


def FmtSci(Val, Prec=4):
    if Val is None or (isinstance(Val, float) and not math.isfinite(Val)):
        return 'N/A'
    if isinstance(Val, int):
        return str(Val)
    return f'{Val:.{Prec}e}'


def FmtFix(Val, Prec=4):
    if Val is None or (isinstance(Val, float) and not math.isfinite(Val)):
        return 'N/A'
    if isinstance(Val, int):
        return str(Val)
    return f'{Val:.{Prec}f}'


def FmtPct(Val, Prec=3):
    if Val is None or (isinstance(Val, float) and not math.isfinite(Val)):
        return 'N/A'
    return f'{100.0 * Val:+.{Prec}f}%'


def SafeMedian(Values):
    Clean = [V for V in Values if V is not None and math.isfinite(V)]
    return statistics.median(Clean) if Clean else float('nan')


def SafeMean(Values):
    Clean = [V for V in Values if V is not None and math.isfinite(V)]
    return sum(Clean) / len(Clean) if Clean else float('nan')


def AutoFindCompanionErr(StdoutPath):
    """Find matching RICH *err_<jobid>.txt companion file if present."""
    Dir = os.path.dirname(StdoutPath)
    Base = os.path.basename(StdoutPath)
    # Match e.g. exp_ARM_C1_10525926.txt -> exp_ARM_C1err_10525926.txt
    # or exp_L50TADAPT_10525917.txt -> exp_L50TADAPTerr_10525917.txt
    Match = re.match(r'^(.+?)(_[0-9]+\.txt)$', Base)
    if Match:
        Cand = os.path.join(Dir, Match.group(1) + 'err' + Match.group(2))
        if os.path.exists(Cand) and os.path.abspath(Cand) != os.path.abspath(StdoutPath):
            return Cand
    # Also try .out -> .err
    if Base.endswith('.out'):
        Cand = os.path.join(Dir, Base[:-4] + '.err')
        if os.path.exists(Cand):
            return Cand
    return None


def ParseLabeledLogSpec(Spec):
    """Parse LABEL=PATH[,ERR_PATH] or plain PATH."""
    if '=' in Spec:
        Label, Rest = Spec.split('=', 1)
    else:
        Rest = Spec
        Label = os.path.splitext(os.path.basename(Rest.split(',')[0]))[0]
    Parts = [P for P in Rest.split(',') if P]
    StdoutPath = Parts[0]
    ErrPath = Parts[1] if len(Parts) > 1 else AutoFindCompanionErr(StdoutPath)
    return Label, StdoutPath, ErrPath


# ---------------------------------------------------------------------------
# Log parser
# ---------------------------------------------------------------------------

def ParseLogRun(Label, StdoutPath, ErrPath=None):
    """Parse a RICH run's stdout (and optional stderr) into structured records."""
    Data = {
        'label': Label,
        'stdout': StdoutPath,
        'stderr': ErrPath,
        'steps': [],                 # dicts per RICH_STEP
        'conserved_samples': [],     # dicts from INDIVIDUAL_STATE_HASH or RICH_MODE_SWITCH_STATE
        'sink_events': [],           # dicts from TDE_SINK
        'positivity_matrix': [],     # dicts from RICH_RADIATION_MOMENTUM_POSITIVITY stage=matrix
        'positivity_exchange': [],   # dicts from RICH_RADIATION_MOMENTUM_POSITIVITY stage=exchange
        'zero_scale_events': [],     # dicts from RICH_RADIATION_MOMENTUM_ZERO_SCALE
        'pos_cont_opens': 0,
        'pos_cont_closes': Counter(),
        'pos_floor_failures': Counter(),
        'failures': [],              # dicts from 'failure |'
        'rad_retry_lines': [],       # dicts from 'Individual radiation retries:'
        'amr_events': [],            # dicts from RICH_AMR
        'fmm_direct_errors': [],     # dicts from fmm_tde_sample_error / FMM_DIRECT_ERROR
        'fmm_verify': [],            # dicts from RICH_FMM_VERIFY
        'fmm_traces': [],            # dicts from fmm_solve_trace
        'mesh_builds': [],           # dicts from INDIVIDUAL_MESH_BUILD
        'step_details': defaultdict(list),  # phase -> list of (t, max_val)
        'd2_rad': [],                # dicts from RICH_D2_RAD
        'active_hilbert': [],        # dicts from RICH_ACTIVE_HILBERT_SEGMENT_DECISION
    }

    CurStep = None
    LastT = None
    LastCycle = None

    def FlushStep():
        nonlocal CurStep
        if CurStep is not None and CurStep.get('step_s') is not None:
            Data['steps'].append(CurStep)
        CurStep = None

    with open(StdoutPath, 'r', errors='replace') as Handle:
        for Line in Handle:
            Stripped = Line.strip()
            if not Stripped:
                continue

            if Stripped.startswith('RICH_STEP '):
                FlushStep()
                KV = ParseKV(Stripped)
                CurStep = {
                    'mode': KV.get('mode', 'unknown'),
                    'cycle': ParseInt(KV.get('cycle'), -1),
                    't_start': None,
                    't_end': None,
                    'event_dt': None,
                    'applied_dt_min': None,
                    'applied_dt_max': None,
                    'next_event_dt': None,
                    'active_cells': None,
                    'total_cells': None,
                    'step_s': None,
                    'phases': {},
                    'mesh_s': 0.0,
                    'mesh_builds': 0,
                    'full_builds': 0,
                    'source_s': 0.0,
                }
                LastCycle = CurStep['cycle']
                continue

            if CurStep is not None:
                if Stripped.startswith('time') and '| t_start=' in Stripped:
                    KV = ParseKV(Stripped)
                    CurStep['t_start'] = ParseFloat(KV.get('t_start'))
                    CurStep['t_end'] = ParseFloat(KV.get('t_end'))
                    CurStep['event_dt'] = ParseFloat(KV.get('event_dt'))
                    CurStep['applied_dt_min'] = ParseFloat(KV.get('applied_dt_min'))
                    CurStep['applied_dt_max'] = ParseFloat(KV.get('applied_dt_max'))
                    CurStep['next_event_dt'] = ParseFloat(KV.get('next_event_dt'))
                    if math.isfinite(CurStep['t_end']):
                        LastT = CurStep['t_end']
                    continue
                if Stripped.startswith('work') and '| active_cells=' in Stripped:
                    KV = ParseKV(Stripped)
                    CurStep['active_cells'] = ParseInt(KV.get('active_cells'), 0)
                    CurStep['total_cells'] = ParseInt(KV.get('total_cells'), 0)
                    continue
                if Stripped.startswith('phases') and '| step_s=' in Stripped:
                    KV = ParseKV(Stripped)
                    CurStep['step_s'] = ParseFloat(KV.get('step_s'))
                    for Key, Val in KV.items():
                        if Key.endswith('_s'):
                            CurStep['phases'][Key] = ParseFloat(Val, 0.0)
                    continue
                if Stripped.startswith('mesh') and '| mesh_s=' in Stripped:
                    KV = ParseKV(Stripped)
                    CurStep['mesh_s'] = ParseFloat(KV.get('mesh_s'), 0.0)
                    CurStep['mesh_builds'] = ParseInt(KV.get('mesh_builds'), 0)
                    CurStep['full_builds'] = ParseInt(KV.get('full_builds'), 0)
                    continue
                if Stripped.startswith('source') and '| source_s=' in Stripped:
                    KV = ParseKV(Stripped)
                    CurStep['source_s'] = ParseFloat(KV.get('source_s'), 0.0)
                    FlushStep()
                    continue

            if Stripped.startswith('failure |'):
                KV = ParseKV(Stripped)
                Data['failures'].append({
                    'time': LastT,
                    'cycle': LastCycle,
                    'retry_s': ParseFloat(KV.get('retry_s'), 0.0),
                    'reason': KV.get('reason', 'unknown'),
                    'cell': KV.get('cell', ''),
                })
                continue

            if Stripped.startswith('INDIVIDUAL_STATE_HASH '):
                FlushStep()
                KV = ParseKV(Stripped)
                Mom = [ParseFloat(X) for X in KV.get('momentum', 'nan,nan,nan').split(',')]
                if len(Mom) != 3:
                    Mom = [float('nan')] * 3
                Px, Py, Pz = Mom
                Pmag = math.sqrt(Px * Px + Py * Py + Pz * Pz) if all(math.isfinite(X) for X in Mom) else float('nan')
                Data['conserved_samples'].append({
                    'source': 'state_hash',
                    'time': LastT,
                    'cycle': ParseInt(KV.get('cycle'), -1),
                    'active': ParseInt(KV.get('active'), 0),
                    'total': ParseInt(KV.get('total'), 0),
                    'state_hash': KV.get('state_hash', ''),
                    'mass': ParseFloat(KV.get('mass')),
                    'momentum_x': Px,
                    'momentum_y': Py,
                    'momentum_z': Pz,
                    'momentum_mag': Pmag,
                    'energy': ParseFloat(KV.get('energy')),
                    'internal_energy': ParseFloat(KV.get('internal_energy')),
                    'erad': ParseFloat(KV.get('erad')),
                })
                continue

            if Stripped.startswith('RICH_MODE_SWITCH_STATE '):
                KV = ParseKV(Stripped)
                Px = ParseFloat(KV.get('momentum_x'))
                Py = ParseFloat(KV.get('momentum_y'))
                Pz = ParseFloat(KV.get('momentum_z'))
                Pmag = math.sqrt(Px * Px + Py * Py + Pz * Pz) if all(math.isfinite(X) for X in (Px, Py, Pz)) else float('nan')
                T = ParseFloat(KV.get('time'))
                if math.isfinite(T):
                    LastT = T
                Data['conserved_samples'].append({
                    'source': 'mode_switch',
                    'phase': KV.get('phase', ''),
                    'direction': KV.get('direction', ''),
                    'time': T,
                    'cycle': ParseInt(KV.get('cycle'), -1),
                    'total': ParseInt(KV.get('owned_cells'), 0),
                    'mass': ParseFloat(KV.get('mass')),
                    'momentum_x': Px,
                    'momentum_y': Py,
                    'momentum_z': Pz,
                    'momentum_mag': Pmag,
                    'energy': ParseFloat(KV.get('energy')),
                    'internal_energy': float('nan'),
                    'erad': ParseFloat(KV.get('erad')),
                })
                continue

            if Stripped.startswith('TDE_SINK '):
                KV = ParseKV(Stripped)
                Data['sink_events'].append({
                    'time': LastT,
                    'event_tick': ParseInt(KV.get('event_tick'), 0),
                    'changed_cells': ParseInt(KV.get('changed_cells'), 0),
                    'applied_cells': ParseInt(KV.get('applied_cells'), 0),
                    'removed_mass': ParseFloat(KV.get('removed_mass'), 0.0),
                    'removed_fraction': ParseFloat(KV.get('removed_fraction'), 0.0),
                    'cumulative_individual_removed_mass': ParseFloat(KV.get('cumulative_individual_removed_mass'), float('nan')),
                })
                continue

            if Stripped.startswith('RICH_RADIATION_MOMENTUM_POSITIVITY '):
                KV = ParseKV(Stripped)
                Stage = KV.get('stage', '')
                if Stage == 'matrix':
                    Data['positivity_matrix'].append({
                        'time': ParseFloat(KV.get('time'), LastT if LastT is not None else float('nan')),
                        'rows_changed': ParseFloat(KV.get('rows_changed'), 0.0),
                        'faces_lumped': ParseFloat(KV.get('faces_lumped'), 0.0),
                        'unexplained_positive_rows': ParseInt(KV.get('unexplained_positive_rows'), 0),
                        'positive_diffusion_rows': ParseInt(KV.get('positive_diffusion_rows'), 0),
                        'certificate_violations': ParseInt(KV.get('certificate_violations'), 0),
                        'boundary_row_violations': ParseInt(KV.get('boundary_row_violations'), 0),
                        'max_excess_over_diagonal': ParseFloat(KV.get('max_excess_over_diagonal'), 0.0),
                        'min_row_margin': ParseFloat(KV.get('min_row_margin'), float('nan')),
                    })
                elif Stage == 'exchange':
                    Data['positivity_exchange'].append({
                        'time': LastT,
                        'stage_success': ParseInt(KV.get('stage_success'), 1),
                        'lumping_energy': ParseFloat(KV.get('lumping_energy'), 0.0),
                        'lumping_energy_abs': ParseFloat(KV.get('lumping_energy_abs'), 0.0),
                        'kinetic_capped_cells': ParseInt(KV.get('kinetic_capped_cells'), 0),
                        'thermal_capped_cells': ParseInt(KV.get('thermal_capped_cells'), 0),
                        'no_radiation_available_cells': ParseInt(KV.get('no_radiation_available_cells'), 0),
                        'min_impulse_scale': ParseFloat(KV.get('min_impulse_scale'), 1.0),
                        'coefficient_closure_abs': ParseFloat(KV.get('coefficient_closure_abs'), 0.0),
                        'max_row_coefficient_closure': ParseFloat(KV.get('max_row_coefficient_closure'), 0.0),
                        'reservoir_closure_abs': ParseFloat(KV.get('reservoir_closure_abs'), 0.0),
                        'max_row_reservoir_closure': ParseFloat(KV.get('max_row_reservoir_closure'), 0.0),
                        'zero_scale_rows': ParseInt(KV.get('zero_scale_rows'), 0),
                    })
                continue

            if Stripped.startswith('RICH_RADIATION_MOMENTUM_ZERO_SCALE '):
                KV = ParseKV(Stripped)
                Data['zero_scale_events'].append({
                    'time': LastT,
                    'rows': ParseInt(KV.get('rows'), 0),
                })
                continue

            if Stripped.startswith('RICH_AMR '):
                KV = ParseKV(Stripped)
                Data['amr_events'].append({
                    'time': ParseFloat(KV.get('time'), LastT if LastT is not None else float('nan')),
                    'mode': KV.get('mode', 'unknown'),
                    'cycle': ParseInt(KV.get('cycle'), -1),
                    'cells_before': ParseInt(KV.get('cells_before'), 0),
                    'added_cells': ParseInt(KV.get('added_cells'), 0),
                    'removed_cells': ParseInt(KV.get('removed_cells'), 0),
                    'cells_after': ParseInt(KV.get('cells_after'), 0),
                })
                continue

            if Stripped.startswith('fmm_tde_sample_error ') or Stripped.startswith('FMM_DIRECT_ERROR '):
                KV = ParseKV(Stripped)
                Data['fmm_direct_errors'].append({
                    'time': LastT,
                    'solve': ParseInt(KV.get('solve'), 0),
                    'samples': ParseInt(KV.get('samples'), 0),
                    'mean_rel': ParseFloat(KV.get('mean_relative_acceleration_error', KV.get('mean'))),
                    'rms_rel': ParseFloat(KV.get('rms_relative_acceleration_error', KV.get('rms'))),
                    'median_rel': ParseFloat(KV.get('median_relative_acceleration_error', KV.get('median'))),
                    'p90_rel': ParseFloat(KV.get('p90_relative_acceleration_error', KV.get('p90'))),
                    'p99_rel': ParseFloat(KV.get('p99_relative_acceleration_error', KV.get('p99'))),
                    'max_rel': ParseFloat(KV.get('max_relative_acceleration_error', KV.get('max'))),
                })
                continue

            if Stripped.startswith('RICH_FMM_VERIFY ') or Stripped.startswith('RICH_FMM_VERIFY_MISMATCH '):
                KV = ParseKV(Stripped)
                Mismatches = ParseInt(KV.get('mismatches'), 1 if Stripped.startswith('RICH_FMM_VERIFY_MISMATCH ') else 0)
                Data['fmm_verify'].append({
                    'switch': KV.get('switch', 'unknown'),
                    'checks': ParseInt(KV.get('checks'), 0),
                    'mismatches': Mismatches,
                })
                continue

            if Stripped.startswith('fmm_solve_trace '):
                KV = ParseKV(Stripped)
                Data['fmm_traces'].append({
                    'time': LastT,
                    'call': ParseInt(KV.get('call'), 0),
                    'total_max': ParseFloat(KV.get('total_max'), 0.0),
                    'redistribution_max': ParseFloat(KV.get('redistribution_max'), 0.0),
                    'redistribution_forward_max': ParseFloat(KV.get('redistribution_forward_max'), 0.0),
                    'redistribution_return_max': ParseFloat(KV.get('redistribution_return_max'), 0.0),
                    'topology_max': ParseFloat(KV.get('topology_max'), 0.0),
                    'let_plan_max': ParseFloat(KV.get('let_plan_max'), 0.0),
                    'local_traversal_max': ParseFloat(KV.get('local_traversal_max'), 0.0),
                    'let_execute_max': ParseFloat(KV.get('let_execute_max'), 0.0),
                    'process_rebuilt': ParseInt(KV.get('process_rebuilt'), 0),
                    'let_rebuilt': ParseInt(KV.get('let_rebuilt'), 0),
                    'local_plan_reused_all': ParseInt(KV.get('local_plan_reused_all'), 0),
                    'persistent_empty_leaves': ParseInt(KV.get('persistent_empty_leaves'), 0),
                })
                continue

            if Stripped.startswith('INDIVIDUAL_MESH_BUILD '):
                KV = ParseKV(Stripped)
                Data['mesh_builds'].append({
                    'time': LastT,
                    'mesh': KV.get('mesh', 'unknown'),
                    'result': KV.get('result', 'unknown'),
                    'reason': KV.get('reason', ''),
                    'seconds_max': ParseFloat(KV.get('seconds_max'), 0.0),
                })
                continue

            if Stripped.startswith('RICH_STEP_DETAIL '):
                KV = ParseKV(Stripped)
                Phase = KV.get('phase', '')
                if Phase:
                    Data['step_details'][Phase].append((LastT, ParseFloat(KV.get('max'), 0.0)))
                continue

            # Also check positivity continuation / D2 / Hilbert lines if merged into stdout
            _ParseDiagnosticLine(Stripped, LastT, Data)

    FlushStep()

    # Parse companion stderr file (where clog/cerr diagnostics go: Active-Hilbert, D2_RAD, positivity continuation, retries)
    if ErrPath and os.path.exists(ErrPath):
        CycleTimeMap = {S['cycle']: S['t_end'] for S in Data['steps'] if S.get('cycle', -1) >= 0 and S.get('t_end') is not None}
        with open(ErrPath, 'r', errors='replace') as Handle:
            ErrT = None
            for Line in Handle:
                Stripped = Line.strip()
                if not Stripped:
                    continue
                if 'cycle=' in Stripped:
                    Match = re.search(r'cycle=(\d+)', Stripped)
                    if Match:
                        Cyc = int(Match.group(1))
                        if Cyc in CycleTimeMap:
                            ErrT = CycleTimeMap[Cyc]
                _ParseDiagnosticLine(Stripped, ErrT, Data)

    return Data


def _ParseDiagnosticLine(Stripped, CurT, Data):
    if Stripped.startswith('MG_BICGSTAB_POSITIVITY_CONTINUATION_OPEN'):
        Data['pos_cont_opens'] += 1
        return
    if Stripped.startswith('MG_BICGSTAB_POSITIVITY_CONTINUATION_CLOSE'):
        KV = ParseKV(Stripped)
        Data['pos_cont_closes'][KV.get('outcome', 'unknown')] += 1
        return
    if 'historical_positive_floor_' in Stripped or 'historical_residual_correction_post_cap_nonphysical' in Stripped:
        Match = re.search(r'(historical_(?:positive_floor_[a-z_]+|residual_correction_post_cap_nonphysical))', Stripped)
        Data['pos_floor_failures'][Match.group(1) if Match else 'positive_floor_failure'] += 1
        return
    if Stripped.startswith('RICH_D2_RAD '):
        KV = ParseKV(Stripped)
        Data['d2_rad'].append({
            'time': CurT,
            'event_tick': ParseInt(KV.get('event_tick'), 0),
            'solves': ParseInt(KV.get('solves'), 0),
            'fast_solves': ParseInt(KV.get('fast_solves'), 0),
            'rejected': ParseInt(KV.get('rejected'), 0),
            'iterations': ParseInt(KV.get('iterations'), 0),
            'event_s_max': ParseFloat(KV.get('event_s_max'), 0.0),
            'driver_s_max': ParseFloat(KV.get('driver_s_max'), 0.0),
            'setup_s_max': ParseFloat(KV.get('setup_s_max'), 0.0),
            'solver_s_max': ParseFloat(KV.get('solver_s_max'), 0.0),
            'post_s_max': ParseFloat(KV.get('post_s_max'), 0.0),
            'fast_s_max': ParseFloat(KV.get('fast_s_max'), 0.0),
            'matvec_s_max': ParseFloat(KV.get('matvec_s_max'), 0.0),
            'exchange_s_max': ParseFloat(KV.get('exchange_s_max'), 0.0),
            'reduction_s_max': ParseFloat(KV.get('reduction_s_max'), 0.0),
            'precond_s_max': ParseFloat(KV.get('precond_s_max'), 0.0),
            'accept_s_max': ParseFloat(KV.get('accept_s_max'), 0.0),
        })
        return
    if Stripped.startswith('RICH_ACTIVE_HILBERT_SEGMENT_DECISION '):
        KV = ParseKV(Stripped)
        Action = KV.get('action', '')
        # Handle empty 'reason=' cleanly (KV_RE skips empty value; check explicitly)
        ReasonMatch = re.search(r'\breason=([^\s]*)', Stripped)
        Reason = ReasonMatch.group(1) if ReasonMatch else ''
        Data['active_hilbert'].append({
            'time': CurT,
            'cycle': ParseInt(KV.get('cycle'), -1),
            'action': Action,
            'reason': Reason,
            'bin_skew': ParseFloat(KV.get('bin_skew'), float('nan')),
            'last_event_mesh': ParseFloat(KV.get('last_event_mesh'), float('nan')),
        })
        return
    if Stripped.startswith('Individual radiation retries:'):
        MRetries = re.search(r'Individual radiation retries:\s*(\d+)', Stripped)
        MIters = re.search(r'maximum solver iterations\s*(\d+)', Stripped)
        MLimited = re.search(r'limited cells\s*(\d+)', Stripped)
        MReason = re.search(r'representative reason:\s*([^,]+)', Stripped)
        Data['rad_retry_lines'].append({
            'time': CurT,
            'retries': int(MRetries.group(1)) if MRetries else 1,
            'max_iters': int(MIters.group(1)) if MIters else 0,
            'limited_cells': int(MLimited.group(1)) if MLimited else 0,
            'reason': MReason.group(1).strip() if MReason else 'unknown',
        })
        return
    if Stripped.startswith('RICH_FMM_VERIFY '):
        KV = ParseKV(Stripped)
        Data['fmm_verify'].append({
            'switch': KV.get('switch', 'unknown'),
            'checks': ParseInt(KV.get('checks'), 0),
            'mismatches': ParseInt(KV.get('mismatches'), 0),
        })


def _WithinTime(SampleT, TMatch, Eps=1e-12):
    if TMatch is None or SampleT is None or not math.isfinite(SampleT):
        return True
    return SampleT <= TMatch + Eps


def SummarizeLogRun(Data, TMatch=None):
    """Compute scalar metrics for one parsed log up to TMatch (nearest common time)."""
    StepsAll = Data['steps']
    Steps = [S for S in StepsAll if _WithinTime(S.get('t_end'), TMatch)]
    TStart = StepsAll[0]['t_start'] if StepsAll and StepsAll[0]['t_start'] is not None else float('nan')
    TEndFull = StepsAll[-1]['t_end'] if StepsAll and StepsAll[-1]['t_end'] is not None else float('nan')
    TEndMatched = Steps[-1]['t_end'] if Steps and Steps[-1]['t_end'] is not None else float('nan')
    DeltaT = TEndMatched - TStart if (math.isfinite(TEndMatched) and math.isfinite(TStart)) else float('nan')

    # --- Step / phase summary ---
    ByMode = defaultdict(lambda: {'events': 0, 'step_s': 0.0})
    PhaseSums = Counter()
    PartialEvents = 0
    PartialS = 0.0
    AllActiveEvents = 0
    AllActiveS = 0.0
    MeshS = 0.0
    SourceS = 0.0
    MinDtAll = float('inf')
    MinDtIndiv = float('inf')
    MinEventDtIndiv = float('inf')
    FinalCells = 0
    for S in Steps:
        Mode = S['mode']
        StepS = S['step_s'] or 0.0
        ByMode[Mode]['events'] += 1
        ByMode[Mode]['step_s'] += StepS
        for K, V in S['phases'].items():
            PhaseSums[K] += V
        MeshS += S.get('mesh_s', 0.0)
        SourceS += S.get('source_s', 0.0)
        DtMin = S.get('applied_dt_min')
        EvDt = S.get('event_dt')
        if DtMin is not None and math.isfinite(DtMin) and DtMin > 0:
            MinDtAll = min(MinDtAll, DtMin)
            if Mode == 'individual':
                MinDtIndiv = min(MinDtIndiv, DtMin)
        if Mode == 'individual' and EvDt is not None and math.isfinite(EvDt) and EvDt > 0:
            MinEventDtIndiv = min(MinEventDtIndiv, EvDt)
        if Mode == 'individual':
            Act = S.get('active_cells')
            Tot = S.get('total_cells')
            if Act is not None and Tot is not None and Act < Tot:
                PartialEvents += 1
                PartialS += StepS
            else:
                AllActiveEvents += 1
                AllActiveS += StepS
        if S.get('total_cells'):
            FinalCells = S['total_cells']

    if not math.isfinite(MinDtAll):
        MinDtAll = float('nan')
    if not math.isfinite(MinDtIndiv):
        MinDtIndiv = float('nan')
    if not math.isfinite(MinEventDtIndiv):
        MinEventDtIndiv = float('nan')

    # --- Conserved totals at t_start and nearest to TMatch ---
    # Prefer INDIVIDUAL_STATE_HASH (has internal_energy too); fall back to RICH_MODE_SWITCH_STATE.
    HashSamples = [C for C in Data['conserved_samples'] if C['source'] == 'state_hash' and C['time'] is not None and math.isfinite(C['time'])]
    AllConserved = [C for C in Data['conserved_samples'] if C['time'] is not None and math.isfinite(C['time'])]
    Pool = HashSamples if HashSamples else AllConserved

    ConsStart = None
    ConsMatched = None
    if Pool:
        ConsStart = Pool[0]
        if TMatch is not None:
            ConsMatched = min(Pool, key=lambda C: abs(C['time'] - TMatch))
        else:
            ConsMatched = Pool[-1]

    ConservedSummary = {}
    if ConsMatched is not None and ConsStart is not None:
        ConservedSummary['t_start_sample'] = ConsStart['time']
        ConservedSummary['t_match_sample'] = ConsMatched['time']
        ConservedSummary['t_match_offset'] = (ConsMatched['time'] - TMatch) if TMatch is not None else 0.0
        for Field in ('mass', 'momentum_x', 'momentum_y', 'momentum_z', 'momentum_mag', 'energy', 'internal_energy', 'erad'):
            V0 = ConsStart[Field]
            V1 = ConsMatched[Field]
            ConservedSummary[Field] = V1
            ConservedSummary[Field + '_start'] = V0
            ConservedSummary[Field + '_drift_rel'] = RelDiff(V1, V0)

    # --- TDE_SINK integrated removed mass & accretion rate ---
    SinkEvents = [E for E in Data['sink_events'] if _WithinTime(E['time'], TMatch)]
    SinkRemovedTotal = sum(E['removed_mass'] for E in SinkEvents)
    SinkCumLast = SinkEvents[-1]['cumulative_individual_removed_mass'] if SinkEvents else float('nan')
    SinkTimes = [E['time'] for E in SinkEvents if E['time'] is not None and math.isfinite(E['time'])]
    SinkSpan = (SinkTimes[-1] - SinkTimes[0]) if len(SinkTimes) >= 2 else DeltaT
    SinkRate = (SinkRemovedTotal / SinkSpan) if (SinkSpan is not None and math.isfinite(SinkSpan) and SinkSpan > 0) else float('nan')

    # --- RICH_RADIATION_MOMENTUM_POSITIVITY ---
    PosMat = [E for E in Data['positivity_matrix'] if _WithinTime(E['time'], TMatch)]
    PosExc = [E for E in Data['positivity_exchange'] if _WithinTime(E['time'], TMatch)]
    PosZeroScale = [E for E in Data['zero_scale_events'] if _WithinTime(E['time'], TMatch)]

    PosSummary = {
        'matrix_events': len(PosMat),
        'unexplained_positive_rows': sum(E['unexplained_positive_rows'] for E in PosMat),
        'positive_diffusion_rows': sum(E['positive_diffusion_rows'] for E in PosMat),
        'certificate_violations': sum(E['certificate_violations'] for E in PosMat),
        'boundary_row_violations': sum(E['boundary_row_violations'] for E in PosMat),
        'min_row_margin': min((E['min_row_margin'] for E in PosMat if math.isfinite(E['min_row_margin'])), default=float('nan')),
        'exchange_events': len(PosExc),
        'exchange_failures': sum(1 for E in PosExc if E['stage_success'] == 0),
        'max_coeff_closure_abs': max((E['coefficient_closure_abs'] for E in PosExc), default=float('nan')),
        'max_row_coeff_closure': max((E['max_row_coefficient_closure'] for E in PosExc), default=float('nan')),
        'max_reservoir_closure_abs': max((E['reservoir_closure_abs'] for E in PosExc), default=float('nan')),
        'max_row_reservoir_closure': max((E['max_row_reservoir_closure'] for E in PosExc), default=float('nan')),
        'zero_scale_rows_sum': sum(E['zero_scale_rows'] for E in PosExc),
        'zero_scale_rows_max': max((E['zero_scale_rows'] for E in PosExc), default=0),
        'zero_scale_events': len(PosZeroScale) if PosZeroScale else sum(1 for E in PosExc if E['zero_scale_rows'] > 0),
        'kinetic_capped_cells': sum(E['kinetic_capped_cells'] for E in PosExc),
        'thermal_capped_cells': sum(E['thermal_capped_cells'] for E in PosExc),
        'min_impulse_scale': min((E['min_impulse_scale'] for E in PosExc), default=float('nan')),
        'lumping_energy_sum': sum(E['lumping_energy'] for E in PosExc),
        'lumping_energy_abs_sum': sum(E['lumping_energy_abs'] for E in PosExc),
        'continuation_opens': Data['pos_cont_opens'],
        'continuation_closes': dict(Data['pos_cont_closes']),
        'positive_floor_failures': dict(Data['pos_floor_failures']),
    }

    # --- Failures / radiation rejections & retries ---
    Failures = [F for F in Data['failures'] if _WithinTime(F['time'], TMatch)]
    FailureReasons = Counter(F['reason'] for F in Failures)
    RetrySeconds = sum(F['retry_s'] for F in Failures)
    RadFailureCount = sum(
        1 for F in Failures
        if any(K in F['reason'].lower() for K in ('radiation', 'momentum_positivity', 'positivity', 'compton', 'bicgstab', 'mg_', 'spectral'))
    )
    HydroFailureCount = len(Failures) - RadFailureCount
    RadRate = (RadFailureCount / len(Steps)) if Steps else float('nan')
    RadRetryLines = [R for R in Data['rad_retry_lines'] if _WithinTime(R['time'], TMatch)]
    RadRetryTotal = sum(R['retries'] for R in RadRetryLines)
    RadMaxIters = max((R['max_iters'] for R in RadRetryLines), default=0)

    # --- AMR ---
    Amr = [A for A in Data['amr_events'] if _WithinTime(A['time'], TMatch)]
    AmrAdded = sum(A['added_cells'] for A in Amr)
    AmrRemoved = sum(A['removed_cells'] for A in Amr)

    # --- FMM direct-sum error samples & verify lines ---
    FmmErrs = [E for E in Data['fmm_direct_errors'] if _WithinTime(E['time'], TMatch)]
    FmmErrSummary = {
        'samples_logged': len(FmmErrs),
        'rms_mean': SafeMean([E['rms_rel'] for E in FmmErrs]),
        'rms_max': max((E['rms_rel'] for E in FmmErrs if math.isfinite(E['rms_rel'])), default=float('nan')),
        'p99_mean': SafeMean([E['p99_rel'] for E in FmmErrs]),
        'p99_max': max((E['p99_rel'] for E in FmmErrs if math.isfinite(E['p99_rel'])), default=float('nan')),
        'max_mean': SafeMean([E['max_rel'] for E in FmmErrs]),
        'max_max': max((E['max_rel'] for E in FmmErrs if math.isfinite(E['max_rel'])), default=float('nan')),
    }
    FmmVerifySummary = {}
    for V in Data['fmm_verify']:
        Sw = V['switch']
        Prev = FmmVerifySummary.get(Sw, {'checks': 0, 'mismatches': 0})
        Prev['checks'] = max(Prev['checks'], V['checks'])
        Prev['mismatches'] += V['mismatches']
        FmmVerifySummary[Sw] = Prev

    # --- FMM solve trace breakdown ---
    FmmTraces = [F for F in Data['fmm_traces'] if _WithinTime(F['time'], TMatch)]
    FmmWarm = [F for F in FmmTraces if F['let_rebuilt'] == 0 and F['process_rebuilt'] == 0]
    FmmReb = [F for F in FmmTraces if F['let_rebuilt'] != 0 or F['process_rebuilt'] != 0]
    FmmTraceSummary = {
        'calls': len(FmmTraces),
        'warm_calls': len(FmmWarm),
        'rebuild_calls': len(FmmReb),
        'total_s': sum(F['total_max'] for F in FmmTraces),
        'warm_s': sum(F['total_max'] for F in FmmWarm),
        'rebuild_s': sum(F['total_max'] for F in FmmReb),
        'redistribution_s': sum(F['redistribution_max'] for F in FmmTraces),
        'redistribution_forward_s': sum(F['redistribution_forward_max'] for F in FmmTraces),
        'redistribution_return_s': sum(F['redistribution_return_max'] for F in FmmTraces),
        'topology_s': sum(F['topology_max'] for F in FmmTraces),
        'let_plan_s': sum(F['let_plan_max'] for F in FmmTraces),
        'local_traversal_s': sum(F['local_traversal_max'] for F in FmmTraces),
        'let_execute_s': sum(F['let_execute_max'] for F in FmmTraces),
        'local_plan_reused_all': sum(F['local_plan_reused_all'] for F in FmmTraces),
        'max_empty_leaves': max((F['persistent_empty_leaves'] for F in FmmTraces), default=0),
    }

    # --- Event mesh breakdown ---
    MeshBuilds = [M for M in Data['mesh_builds'] if _WithinTime(M['time'], TMatch)]
    EventMesh = [M for M in MeshBuilds if M['mesh'] == 'event']
    FirstHalfMesh = [M for M in MeshBuilds if M['mesh'] == 'first_half']
    MeshSummary = {
        'event_mesh_calls': len(EventMesh),
        'event_mesh_s': sum(M['seconds_max'] for M in EventMesh),
        'event_mesh_partial': sum(1 for M in EventMesh if M['result'] == 'partial'),
        'event_mesh_full': sum(1 for M in EventMesh if M['result'] == 'full'),
        'first_half_mesh_s': sum(M['seconds_max'] for M in FirstHalfMesh),
    }

    # --- RICH_STEP_DETAIL phase sums ---
    DetailSums = {}
    PeakRssMiB = float('nan')
    for Phase, Entries in Data['step_details'].items():
        Filt = [V for T, V in Entries if _WithinTime(T, TMatch)]
        if not Filt:
            continue
        if Phase == 'peak-rss':
            PeakRssMiB = max(Filt) / 1024.0
        elif Phase != 'current-rss':
            DetailSums[Phase] = sum(Filt)

    # --- RICH_D2_RAD summary (when RICH_D2_TIMERS=1) ---
    D2Rad = [R for R in Data['d2_rad'] if _WithinTime(R['time'], TMatch)]
    D2Summary = {
        'events': len(D2Rad),
        'solves': sum(R['solves'] for R in D2Rad),
        'fast_solves': sum(R['fast_solves'] for R in D2Rad),
        'rejected': sum(R['rejected'] for R in D2Rad),
        'iterations': sum(R['iterations'] for R in D2Rad),
        'solver_s': sum(R['solver_s_max'] for R in D2Rad),
        'setup_s': sum(R['setup_s_max'] for R in D2Rad),
        'post_s': sum(R['post_s_max'] for R in D2Rad),
        'fast_s': sum(R['fast_s_max'] for R in D2Rad),
        'driver_s': sum(R['driver_s_max'] for R in D2Rad),
        'matvec_s': sum(R['matvec_s_max'] for R in D2Rad),
        'reduction_s': sum(R['reduction_s_max'] for R in D2Rad),
    }

    # --- Active-Hilbert decisions ---
    AH = [A for A in Data['active_hilbert'] if _WithinTime(A['time'], TMatch)]
    AHActions = Counter(A['action'] for A in AH)
    AHReasons = Counter(A['reason'] for A in AH if A['reason'])

    return {
        'label': Data['label'],
        'stdout': Data['stdout'],
        'stderr': Data['stderr'],
        't_start': TStart,
        't_end_full': TEndFull,
        't_end_matched': TEndMatched,
        'delta_t': DeltaT,
        'events': len(Steps),
        'events_full': len(StepsAll),
        'by_mode': {K: dict(V) for K, V in ByMode.items()},
        'partial_events': PartialEvents,
        'partial_s': PartialS,
        'all_active_events': AllActiveEvents,
        'all_active_s': AllActiveS,
        'step_s': PhaseSums.get('step_s', 0.0),
        'phases': dict(PhaseSums),
        'mesh_s': MeshS,
        'source_s': SourceS,
        'final_cells': FinalCells,
        'min_dt_all': MinDtAll,
        'min_dt_indiv': MinDtIndiv,
        'min_event_dt_indiv': MinEventDtIndiv,
        'conserved': ConservedSummary,
        'sink': {
            'events': len(SinkEvents),
            'removed_mass_sum': SinkRemovedTotal,
            'cumulative_last': SinkCumLast,
            'accretion_rate_dMdt': SinkRate,
        },
        'positivity': PosSummary,
        'failures': {
            'total': len(Failures),
            'radiation': RadFailureCount,
            'hydro': HydroFailureCount,
            'rad_rejection_rate': RadRate,
            'retry_s': RetrySeconds,
            'reasons': dict(FailureReasons),
            'stderr_rad_retries': RadRetryTotal,
            'stderr_rad_max_iters': RadMaxIters,
        },
        'amr': {
            'events': len(Amr),
            'added_cells': AmrAdded,
            'removed_cells': AmrRemoved,
            'net_cells': AmrAdded - AmrRemoved,
        },
        'fmm_direct_error': FmmErrSummary,
        'fmm_verify': FmmVerifySummary,
        'fmm_trace': FmmTraceSummary,
        'mesh_build': MeshSummary,
        'detail_s': DetailSums,
        'peak_rss_mib': PeakRssMiB,
        'd2_rad': D2Summary,
        'active_hilbert': {
            'events': len(AH),
            'actions': dict(AHActions),
            'reasons': dict(AHReasons),
        },
    }


def _GetNested(Summary, KeyPath):
    Cur = Summary
    for Part in KeyPath.split('.'):
        if not isinstance(Cur, dict) or Part not in Cur:
            return float('nan')
        Cur = Cur[Part]
    return float(Cur) if isinstance(Cur, (int, float)) else float('nan')


def CompareLogsReport(BaselineSpecs, CandidateSpecs, TMatchOverride=None):
    BaseParsed = [ParseLogRun(*ParseLabeledLogSpec(S)) for S in BaselineSpecs]
    CandParsed = [ParseLogRun(*ParseLabeledLogSpec(S)) for S in CandidateSpecs]
    AllParsed = BaseParsed + CandParsed

    EndTimes = []
    for D in AllParsed:
        if D['steps'] and D['steps'][-1]['t_end'] is not None:
            EndTimes.append(D['steps'][-1]['t_end'])
    TMatch = TMatchOverride if TMatchOverride is not None else (min(EndTimes) if EndTimes else None)

    BaseSums = [SummarizeLogRun(D, TMatch) for D in BaseParsed]
    CandSums = [SummarizeLogRun(D, TMatch) for D in CandParsed]
    AllSums = BaseSums + CandSums

    Flags = []

    print('=' * 100)
    print(f'RICH PHYSICS LOG COMPARISON  (matched t_end <= {FmtFix(TMatch, 6)})')
    print('=' * 100)
    for S in AllSums:
        Role = 'BASE' if S in BaseSums else 'CAND'
        ErrNote = os.path.basename(S['stderr']) if S['stderr'] else 'none'
        print(f"  [{Role}] {S['label']:10s} stdout={os.path.basename(S['stdout'])} stderr={ErrNote} "
              f"t=[{FmtFix(S['t_start'], 5)}, {FmtFix(S['t_end_matched'], 5)}] (full {FmtFix(S['t_end_full'], 5)}) "
              f"events={S['events']} cells={S['final_cells']}")

    HasSpread = len(BaseSums) >= 2

    def PrintMetricTable(Title, MetricRows):
        print(f'\n--- {Title} ---')
        if HasSpread:
            Hdr = f"{'Metric':34s} | {'BaseMed':>13s} | {'BaseSpread':>11s} | {'RelSpread':>10s}"
        else:
            Hdr = f"{'Metric':34s} | {'Baseline':>13s}"
        for C in CandSums:
            Hdr += f" | {C['label']:>13s} {'RelDiff':>10s}"
            if HasSpread:
                Hdr += f" {'vsSpread':>9s}"
        print(Hdr)
        print('-' * len(Hdr))

        TableOut = {}
        for Name, KeyPath, Mode in MetricRows:
            BaseVals = [_GetNested(B, KeyPath) for B in BaseSums]
            CleanBase = [V for V in BaseVals if math.isfinite(V)]
            BMed = SafeMedian(CleanBase)
            BSpread = (max(CleanBase) - min(CleanBase)) if len(CleanBase) >= 2 else float('nan')
            BRelSpread = (BSpread / max(abs(BMed), 1e-300)) if (len(CleanBase) >= 2 and math.isfinite(BMed)) else float('nan')

            Fmt = FmtFix if Mode == 'fix' else FmtSci
            Line = f"{Name:34s} | {Fmt(BMed):>13s}"
            if HasSpread:
                Line += f" | {FmtSci(BSpread, 2):>11s} | {FmtSci(BRelSpread, 2):>10s}"

            RowRec = {'base_median': BMed, 'base_spread': BSpread, 'base_rel_spread': BRelSpread, 'candidates': {}}
            for C in CandSums:
                CVal = _GetNested(C, KeyPath)
                RD = RelDiff(CVal, BMed)
                Line += f" | {Fmt(CVal):>13s} {FmtSci(RD, 2):>10s}"
                RatioStr = 'N/A'
                SpreadRatio = float('nan')
                if HasSpread and math.isfinite(CVal) and math.isfinite(BMed):
                    Diff = abs(CVal - BMed)
                    if Diff == 0.0:
                        RatioStr = '0.0x'
                        SpreadRatio = 0.0
                    elif math.isfinite(BSpread) and BSpread > 0:
                        SpreadRatio = Diff / BSpread
                        RatioStr = f'{SpreadRatio:.2f}x'
                    else:
                        RatioStr = 'inf'
                        SpreadRatio = float('inf')
                    Line += f" {RatioStr:>9s}"
                RowRec['candidates'][C['label']] = {'value': CVal, 'rel_diff': RD, 'spread_ratio': SpreadRatio}
            print(Line)
            TableOut[Name] = RowRec
        return TableOut

    Results = {'t_match': TMatch, 'baselines': BaseSums, 'candidates': CandSums, 'tables': {}, 'flags': Flags}

    # 1. Conserved totals & drift
    Results['tables']['conserved'] = PrintMetricTable('1. Conserved Totals at Matched t_end & Drift from t_start', [
        ('mass', 'conserved.mass', 'sci'),
        ('mass_rel_drift', 'conserved.mass_drift_rel', 'sci'),
        ('momentum_mag', 'conserved.momentum_mag', 'sci'),
        ('momentum_x', 'conserved.momentum_x', 'sci'),
        ('momentum_y', 'conserved.momentum_y', 'sci'),
        ('momentum_z', 'conserved.momentum_z', 'sci'),
        ('momentum_mag_rel_drift', 'conserved.momentum_mag_drift_rel', 'sci'),
        ('energy (hydro)', 'conserved.energy', 'sci'),
        ('energy_rel_drift', 'conserved.energy_drift_rel', 'sci'),
        ('internal_energy', 'conserved.internal_energy', 'sci'),
        ('internal_energy_rel_drift', 'conserved.internal_energy_drift_rel', 'sci'),
        ('Erad', 'conserved.erad', 'sci'),
        ('Erad_rel_drift', 'conserved.erad_drift_rel', 'sci'),
        ('t_sample_offset', 'conserved.t_match_offset', 'sci'),
    ])

    # 2. TDE_SINK accretion
    Results['tables']['sink'] = PrintMetricTable('2. TDE_SINK Integrated Removed Mass & Accretion Rate', [
        ('sink_events', 'sink.events', 'fix'),
        ('sink_removed_mass_sum', 'sink.removed_mass_sum', 'sci'),
        ('sink_cumulative_last', 'sink.cumulative_last', 'sci'),
        ('sink_accretion_dMdt', 'sink.accretion_rate_dMdt', 'sci'),
    ])

    # 3. Radiation momentum positivity & continuations
    Results['tables']['positivity'] = PrintMetricTable('3. Radiation Momentum Positivity Closures & Continuations', [
        ('matrix_certificate_violations', 'positivity.certificate_violations', 'fix'),
        ('matrix_unexplained_pos_rows', 'positivity.unexplained_positive_rows', 'fix'),
        ('matrix_min_row_margin', 'positivity.min_row_margin', 'sci'),
        ('exchange_failures', 'positivity.exchange_failures', 'fix'),
        ('max_coeff_closure_abs', 'positivity.max_coeff_closure_abs', 'sci'),
        ('max_row_coeff_closure', 'positivity.max_row_coeff_closure', 'sci'),
        ('max_reservoir_closure_abs', 'positivity.max_reservoir_closure_abs', 'sci'),
        ('max_row_reservoir_closure', 'positivity.max_row_reservoir_closure', 'sci'),
        ('zero_scale_rows_sum', 'positivity.zero_scale_rows_sum', 'fix'),
        ('zero_scale_events', 'positivity.zero_scale_events', 'fix'),
        ('min_impulse_scale', 'positivity.min_impulse_scale', 'sci'),
        ('lumping_energy_sum', 'positivity.lumping_energy_sum', 'sci'),
        ('positivity_continuation_opens', 'positivity.continuation_opens', 'fix'),
    ])
    for S in AllSums:
        if S['positivity']['continuation_opens'] > 0 or S['positivity']['positive_floor_failures']:
            print(f"  [{S['label']}] continuation_closes={S['positivity']['continuation_closes']} "
                  f"positive_floor_failures={S['positivity']['positive_floor_failures']}")
        P = S['positivity']
        if (P['exchange_failures'] > 0 or P['unexplained_positive_rows'] > 0 or
                P['positive_diffusion_rows'] > 0 or P['boundary_row_violations'] > 0):
            Flags.append(
                f"FAIL [{S['label']}]: positivity exchange_failures={P['exchange_failures']} "
                f"unexplained_positive_rows={P['unexplained_positive_rows']} "
                f"positive_diffusion_rows={P['positive_diffusion_rows']} "
                f"boundary_row_violations={P['boundary_row_violations']}")
        if P['zero_scale_rows_sum'] > 0:
            Flags.append(f"WARN [{S['label']}]: zero_scale_rows_sum={P['zero_scale_rows_sum']} "
                         f"events={P['zero_scale_events']}")

    # 4. Rejections, retries, min dt, cell count, AMR
    Results['tables']['stability'] = PrintMetricTable('4. Rejections, Retries, Min dt, Cell Count & AMR', [
        ('total_failures', 'failures.total', 'fix'),
        ('radiation_failures', 'failures.radiation', 'fix'),
        ('hydro_failures', 'failures.hydro', 'fix'),
        ('rad_rejection_rate', 'failures.rad_rejection_rate', 'sci'),
        ('retry_s', 'failures.retry_s', 'fix'),
        ('stderr_rad_retries', 'failures.stderr_rad_retries', 'fix'),
        ('stderr_rad_max_iters', 'failures.stderr_rad_max_iters', 'fix'),
        ('run_min_dt_all', 'min_dt_all', 'sci'),
        ('run_min_dt_indiv', 'min_dt_indiv', 'sci'),
        ('run_min_event_dt_indiv', 'min_event_dt_indiv', 'sci'),
        ('final_cells', 'final_cells', 'fix'),
        ('amr_events', 'amr.events', 'fix'),
        ('amr_added_cells', 'amr.added_cells', 'fix'),
        ('amr_removed_cells', 'amr.removed_cells', 'fix'),
        ('amr_net_cells', 'amr.net_cells', 'fix'),
    ])

    # Check min_dt ratio < 0.70 rule
    BaseMinDtAll = SafeMedian([B['min_dt_all'] for B in BaseSums])
    BaseMinDtIndiv = SafeMedian([B['min_dt_indiv'] for B in BaseSums])
    for C in CandSums:
        if math.isfinite(BaseMinDtAll) and BaseMinDtAll > 0 and math.isfinite(C['min_dt_all']):
            RatioAll = C['min_dt_all'] / BaseMinDtAll
            if RatioAll < 0.70:
                Flags.append(f"WARN [{C['label']}]: run_min_dt_all ratio={RatioAll:.3f} < 0.70 "
                             f"({C['min_dt_all']:.3e} vs {BaseMinDtAll:.3e})")
        if math.isfinite(BaseMinDtIndiv) and BaseMinDtIndiv > 0 and math.isfinite(C['min_dt_indiv']):
            RatioInd = C['min_dt_indiv'] / BaseMinDtIndiv
            if RatioInd < 0.70:
                Flags.append(f"WARN [{C['label']}]: run_min_dt_indiv ratio={RatioInd:.3f} < 0.70 "
                             f"({C['min_dt_indiv']:.3e} vs {BaseMinDtIndiv:.3e})")

    # 5. FMM direct error & verify checks
    Results['tables']['fmm_error'] = PrintMetricTable('5. FMM Direct-Sum Relative Acceleration Error', [
        ('fmm_error_samples', 'fmm_direct_error.samples_logged', 'fix'),
        ('fmm_rms_rel_mean', 'fmm_direct_error.rms_mean', 'sci'),
        ('fmm_rms_rel_max', 'fmm_direct_error.rms_max', 'sci'),
        ('fmm_p99_rel_mean', 'fmm_direct_error.p99_mean', 'sci'),
        ('fmm_p99_rel_max', 'fmm_direct_error.p99_max', 'sci'),
        ('fmm_max_rel_mean', 'fmm_direct_error.max_mean', 'sci'),
        ('fmm_max_rel_max', 'fmm_direct_error.max_max', 'sci'),
    ])
    for S in AllSums:
        for Sw, Rec in S['fmm_verify'].items():
            print(f"  [{S['label']}] RICH_FMM_VERIFY {Sw}: checks={Rec['checks']} mismatches={Rec['mismatches']}")
            if Rec['mismatches'] > 0:
                Flags.append(f"FAIL [{S['label']}]: RICH_FMM_VERIFY {Sw} mismatches={Rec['mismatches']}")

    # 6. Phase breakdown summary
    Results['tables']['phases'] = PrintMetricTable('6. Phase Timing Breakdown (seconds up to matched t_end)', [
        ('total_step_s', 'step_s', 'fix'),
        ('partial_indiv_s', 'partial_s', 'fix'),
        ('all_active_indiv_s', 'all_active_s', 'fix'),
        ('hydro_s', 'phases.hydro_s', 'fix'),
        ('radiation_s', 'phases.radiation_s', 'fix'),
        ('radiation_driver_s (detail)', 'detail_s.radiation-driver', 'fix'),
        ('radiation_prestep_s (detail)', 'detail_s.radiation-prestep', 'fix'),
        ('radiation_gather_remap_s', 'detail_s.radiation-gather-remap', 'fix'),
        ('radiation_commit_scatter_s', 'detail_s.radiation-commit-scatter', 'fix'),
        ('d2_rad_solver_s', 'd2_rad.solver_s', 'fix'),
        ('d2_rad_setup_s', 'd2_rad.setup_s', 'fix'),
        ('d2_rad_post_s', 'd2_rad.post_s', 'fix'),
        ('d2_rad_iterations', 'd2_rad.iterations', 'fix'),
        ('fmm_total_s (trace)', 'fmm_trace.total_s', 'fix'),
        ('fmm_warm_s (trace)', 'fmm_trace.warm_s', 'fix'),
        ('fmm_rebuild_s (trace)', 'fmm_trace.rebuild_s', 'fix'),
        ('fmm_warm_calls', 'fmm_trace.warm_calls', 'fix'),
        ('fmm_rebuild_calls', 'fmm_trace.rebuild_calls', 'fix'),
        ('fmm_redistribution_s', 'fmm_trace.redistribution_s', 'fix'),
        ('fmm_local_traversal_s', 'fmm_trace.local_traversal_s', 'fix'),
        ('fmm_local_plan_reused_all', 'fmm_trace.local_plan_reused_all', 'fix'),
        ('mesh_s (RICH_STEP)', 'mesh_s', 'fix'),
        ('event_mesh_s (MESH_BUILD)', 'mesh_build.event_mesh_s', 'fix'),
        ('active_hilbert_balance_s', 'detail_s.individual-active-hilbert-balance', 'fix'),
        ('wake_s', 'phases.wake_s', 'fix'),
        ('amr_s', 'phases.amr_s', 'fix'),
        ('peak_rss_MiB', 'peak_rss_mib', 'fix'),
    ])

    print('\n--- Active-Hilbert Segment Decisions & Failure Reasons ---')
    for S in AllSums:
        print(f"  [{S['label']}] AH actions={S['active_hilbert']['actions']} reasons={S['active_hilbert']['reasons']} | "
              f"failures={S['failures']['reasons']}")

    if Flags:
        print('\n--- FLAGS ---')
        for F in Flags:
            print('  ' + F)
    else:
        print('\n--- FLAGS: NONE (all hard log checks clean) ---')

    return Results


# ---------------------------------------------------------------------------
# HDF5 Snapshot loader & comparison
# ---------------------------------------------------------------------------

def LoadSnapshot(Path):
    """Load all ranks of a RICH HDF5 snapshot into flat float64/uint64 numpy arrays."""
    with h5py.File(Path, 'r') as File:
        Time = float(File['Time'][()]) if 'Time' in File else float('nan')
        Cycle = int(File['Cycle'][()]) if 'Cycle' in File else -1
        Box = np.array(File['Box'][:], dtype=np.float64) if 'Box' in File else None

        RankKeys = [K for K in File.keys() if K.startswith('rank')]
        RankKeys.sort(key=lambda K: int(K[4:]) if K[4:].isdigit() else K)
        Groups = [File[K] for K in RankKeys] if RankKeys else [File]

        Counts = [int(G['Density'].shape[0]) for G in Groups]
        Total = sum(Counts)

        HasCM = 'CMx' in Groups[0]
        HasID = 'ID' in Groups[0]
        HasStar = ('tracers' in Groups[0]) and ('Star' in Groups[0]['tracers'])

        Fields = ['Density', 'Pressure', 'InternalEnergy', 'Erad', 'Temperature', 'Volume', 'Vx', 'Vy', 'Vz']
        CoordFields = ('CMx', 'CMy', 'CMz') if HasCM else ('X', 'Y', 'Z')

        Arrays = {F: np.empty(Total, dtype=np.float64) for F in Fields}
        for C in CoordFields:
            Arrays[C] = np.empty(Total, dtype=np.float64)
        if HasID:
            Arrays['ID'] = np.empty(Total, dtype=np.uint64)
        if HasStar:
            Arrays['Star'] = np.empty(Total, dtype=np.float64)

        Offset = 0
        for G, N in zip(Groups, Counts):
            End = Offset + N
            for F in Fields:
                Arrays[F][Offset:End] = G[F][:]
            for C in CoordFields:
                Arrays[C][Offset:End] = G[C][:]
            if HasID:
                Arrays['ID'][Offset:End] = G['ID'][:]
            if HasStar:
                Arrays['Star'][Offset:End] = G['tracers']['Star'][:]
            Offset = End

    # Derived arrays
    Arrays['Mass'] = Arrays['Density'] * Arrays['Volume']
    Arrays['Speed'] = np.sqrt(Arrays['Vx'] ** 2 + Arrays['Vy'] ** 2 + Arrays['Vz'] ** 2)
    Cx, Cy, Cz = CoordFields
    Arrays['R'] = np.sqrt(Arrays[Cx] ** 2 + Arrays[Cy] ** 2 + Arrays[Cz] ** 2)
    Arrays['CoordX'] = Arrays[Cx]
    Arrays['CoordY'] = Arrays[Cy]
    Arrays['CoordZ'] = Arrays[Cz]

    return {
        'path': Path,
        'time': Time,
        'cycle': Cycle,
        'box': Box.tolist() if Box is not None else None,
        'n_ranks': len(Groups),
        'n_cells': Total,
        'has_id': HasID,
        'has_star': HasStar,
        'arrays': Arrays,
    }


def SnapshotSanityAndIntegrals(Snap):
    """Run NaN/Inf/sign sanity checks and compute exact global conserved integrals."""
    A = Snap['arrays']
    PosFields = ('Density', 'Pressure', 'InternalEnergy', 'Erad', 'Temperature', 'Volume')
    CheckFields = PosFields + ('Vx', 'Vy', 'Vz', 'CoordX', 'CoordY', 'CoordZ')

    NonFinite = {}
    Negative = {}
    Zero = {}
    for F in CheckFields:
        Arr = A[F]
        NF = int(np.sum(~np.isfinite(Arr)))
        if NF > 0:
            NonFinite[F] = NF
    for F in PosFields:
        Arr = A[F]
        Neg = int(np.sum(Arr < 0.0))
        Zer = int(np.sum(Arr == 0.0))
        Negative[F] = Neg
        Zero[F] = Zer

    M = A['Mass']
    V = A['Volume']
    TotalMass = float(np.sum(M, dtype=np.float64))
    TotalVol = float(np.sum(V, dtype=np.float64))
    Px = float(np.sum(M * A['Vx'], dtype=np.float64))
    Py = float(np.sum(M * A['Vy'], dtype=np.float64))
    Pz = float(np.sum(M * A['Vz'], dtype=np.float64))
    Pmag = math.sqrt(Px * Px + Py * Py + Pz * Pz)

    InvM = (1.0 / TotalMass) if TotalMass > 0 else float('nan')
    ComX = float(np.sum(M * A['CoordX'], dtype=np.float64)) * InvM
    ComY = float(np.sum(M * A['CoordY'], dtype=np.float64)) * InvM
    ComZ = float(np.sum(M * A['CoordZ'], dtype=np.float64)) * InvM
    ComR = math.sqrt(ComX * ComX + ComY * ComY + ComZ * ComZ) if math.isfinite(InvM) else float('nan')

    Ekin = float(0.5 * np.sum(M * (A['Vx'] ** 2 + A['Vy'] ** 2 + A['Vz'] ** 2), dtype=np.float64))
    Eint = float(np.sum(M * A['InternalEnergy'], dtype=np.float64))
    # Verified against INDIVIDUAL_STATE_HASH: HDF5 Erad is specific radiation energy (E_rad / rho).
    Erad = float(np.sum(M * A['Erad'], dtype=np.float64))
    Ehydro = Ekin + Eint
    Etot = Ehydro + Erad
    StarMass = float(np.sum(M * A['Star'], dtype=np.float64)) if Snap['has_star'] else float('nan')

    return {
        'time': Snap['time'],
        'cycle': Snap['cycle'],
        'n_cells': Snap['n_cells'],
        'non_finite': NonFinite,
        'negative': Negative,
        'zero': Zero,
        'sanity_ok': (len(NonFinite) == 0) and all(V == 0 for V in Negative.values()),
        'integrals': {
            'mass': TotalMass,
            'volume': TotalVol,
            'momentum_x': Px,
            'momentum_y': Py,
            'momentum_z': Pz,
            'momentum_mag': Pmag,
            'com_x': ComX,
            'com_y': ComY,
            'com_z': ComZ,
            'com_r': ComR,
            'E_kin': Ekin,
            'E_int': Eint,
            'E_rad': Erad,
            'E_hydro': Ehydro,
            'E_total': Etot,
            'star_mass': StarMass,
        },
    }


def ComputeRadialProfiles(Snap, Edges):
    """Compute radial shell integrals, quantiles, and volume/mass-weighted means."""
    A = Snap['arrays']
    R = A['R']
    # Bin index 0..len(Edges)-2; include < Edges[0] in bin 0? No: caller provides full edges [0, r_min, ..., r_max, inf].
    BinIdx = np.searchsorted(Edges, R, side='right') - 1
    NBins = len(Edges) - 1
    BinIdx = np.clip(BinIdx, 0, NBins - 1)

    M = A['Mass']
    V = A['Volume']
    EkinCell = 0.5 * M * (A['Vx'] ** 2 + A['Vy'] ** 2 + A['Vz'] ** 2)
    EintCell = M * A['InternalEnergy']
    EradCell = M * A['Erad']

    Counts = np.bincount(BinIdx, minlength=NBins)
    ShellVol = np.bincount(BinIdx, weights=V, minlength=NBins)
    ShellMass = np.bincount(BinIdx, weights=M, minlength=NBins)
    ShellEkin = np.bincount(BinIdx, weights=EkinCell, minlength=NBins)
    ShellEint = np.bincount(BinIdx, weights=EintCell, minlength=NBins)
    ShellErad = np.bincount(BinIdx, weights=EradCell, minlength=NBins)

    NormFields = ('Density', 'Pressure', 'Erad', 'Temperature', 'Speed')
    VolMeans = {}
    MassMeans = {}
    for F in NormFields:
        Arr = A[F]
        SumV = np.bincount(BinIdx, weights=V * Arr, minlength=NBins)
        SumM = np.bincount(BinIdx, weights=M * Arr, minlength=NBins)
        VolMeans[F] = np.where(ShellVol > 0, SumV / np.where(ShellVol > 0, ShellVol, 1.0), np.nan)
        MassMeans[F] = np.where(ShellMass > 0, SumM / np.where(ShellMass > 0, ShellMass, 1.0), np.nan)

    # Sort indices once by bin so p10/p50/p90 computation is O(N) instead of NBins full scans
    Order = np.argsort(BinIdx, kind='mergesort')
    Starts = np.zeros(NBins + 1, dtype=np.int64)
    np.cumsum(Counts, out=Starts[1:])

    QuantFields = ('Density', 'Temperature', 'Erad', 'Speed')
    Quantiles = {F: {'p10': np.full(NBins, np.nan), 'p50': np.full(NBins, np.nan), 'p90': np.full(NBins, np.nan)}
                 for F in QuantFields}
    for F in QuantFields:
        SortedVals = A[F][Order]
        for B in range(NBins):
            S, E = int(Starts[B]), int(Starts[B + 1])
            if E > S:
                Q10, Q50, Q90 = np.percentile(SortedVals[S:E], [10.0, 50.0, 90.0])
                Quantiles[F]['p10'][B] = float(Q10)
                Quantiles[F]['p50'][B] = float(Q50)
                Quantiles[F]['p90'][B] = float(Q90)

    return {
        'edges': Edges.tolist(),
        'counts': Counts,
        'volume': ShellVol,
        'mass': ShellMass,
        'E_kin': ShellEkin,
        'E_int': ShellEint,
        'E_rad': ShellErad,
        'vol_means': VolMeans,
        'mass_means': MassMeans,
        'quantiles': Quantiles,
    }


def ComputeRadialBinNorms(ProfBase, ProfCand):
    """Volume- and mass-weighted L1/L2 norms comparing radial-shell mean profiles."""
    Fields = ('Density', 'Pressure', 'Erad', 'Temperature', 'Speed')
    WVol = 0.5 * (ProfBase['volume'] + ProfCand['volume'])
    WMass = 0.5 * (ProfBase['mass'] + ProfCand['mass'])
    Out = {}
    for F in Fields:
        BaseV = ProfBase['vol_means'][F]
        CandV = ProfCand['vol_means'][F]
        ValidV = np.isfinite(BaseV) & np.isfinite(CandV) & (WVol > 0)
        if np.any(ValidV):
            DV = CandV[ValidV] - BaseV[ValidV]
            BV = BaseV[ValidV]
            W = WVol[ValidV]
            Den1 = float(np.sum(W * np.abs(BV)))
            Den2 = float(np.sum(W * BV * BV))
            L1V = float(np.sum(W * np.abs(DV)) / Den1) if Den1 > 0 else float('nan')
            L2V = float(math.sqrt(np.sum(W * DV * DV) / Den2)) if Den2 > 0 else float('nan')
        else:
            L1V = L2V = float('nan')

        BaseM = ProfBase['mass_means'][F]
        CandM = ProfCand['mass_means'][F]
        ValidM = np.isfinite(BaseM) & np.isfinite(CandM) & (WMass > 0)
        if np.any(ValidM):
            DM = CandM[ValidM] - BaseM[ValidM]
            BM = BaseM[ValidM]
            W = WMass[ValidM]
            Den1 = float(np.sum(W * np.abs(BM)))
            Den2 = float(np.sum(W * BM * BM))
            L1M = float(np.sum(W * np.abs(DM)) / Den1) if Den1 > 0 else float('nan')
            L2M = float(math.sqrt(np.sum(W * DM * DM) / Den2)) if Den2 > 0 else float('nan')
        else:
            L1M = L2M = float('nan')

        Out[F] = {'vol_L1': L1V, 'vol_L2': L2V, 'mass_L1': L1M, 'mass_L2': L2M}
    return Out


def ComputeStableIdNorms(SnapBase, SnapCand):
    """Match cells by stable uint64 ID and compute volume/mass-weighted L1 & L2 norms."""
    if not (SnapBase['has_id'] and SnapCand['has_id']):
        return {'available': False, 'reason': 'missing ID dataset'}

    IdB = SnapBase['arrays']['ID']
    IdC = SnapCand['arrays']['ID']
    OrdB = np.argsort(IdB)
    OrdC = np.argsort(IdC)
    SortedB = IdB[OrdB]
    SortedC = IdC[OrdC]

    # Guard against any duplicate IDs (keep first occurrence if any exist)
    DupB = int(np.sum(SortedB[1:] == SortedB[:-1])) if SortedB.size > 1 else 0
    DupC = int(np.sum(SortedC[1:] == SortedC[:-1])) if SortedC.size > 1 else 0
    if DupB > 0:
        KeepB = np.concatenate(([True], SortedB[1:] != SortedB[:-1]))
        SortedB = SortedB[KeepB]
        OrdB = OrdB[KeepB]
    if DupC > 0:
        KeepC = np.concatenate(([True], SortedC[1:] != SortedC[:-1]))
        SortedC = SortedC[KeepC]
        OrdC = OrdC[KeepC]

    Common, PosB, PosC = np.intersect1d(SortedB, SortedC, assume_unique=True, return_indices=True)
    IdxB = OrdB[PosB]
    IdxC = OrdC[PosC]
    Overlap = int(Common.size)
    if Overlap == 0:
        return {'available': True, 'overlap': 0, 'frac_base': 0.0, 'frac_cand': 0.0, 'norms': {}}

    AB = SnapBase['arrays']
    AC = SnapCand['arrays']
    WV = 0.5 * (AB['Volume'][IdxB] + AC['Volume'][IdxC])
    WM = 0.5 * (AB['Mass'][IdxB] + AC['Mass'][IdxC])

    Norms = {}
    for F in ('Density', 'Pressure', 'Erad', 'Temperature', 'Speed'):
        VB = AB[F][IdxB]
        VC = AC[F][IdxC]
        Diff = VC - VB
        AbsDiff = np.abs(Diff)

        DenV1 = float(np.sum(WV * np.abs(VB)))
        DenV2 = float(np.sum(WV * VB * VB))
        DenM1 = float(np.sum(WM * np.abs(VB)))
        DenM2 = float(np.sum(WM * VB * VB))

        RelPt = AbsDiff / np.maximum(np.abs(VB), 1e-300)
        P50, P99 = np.percentile(RelPt, [50.0, 99.0])

        Norms[F] = {
            'vol_L1': float(np.sum(WV * AbsDiff) / DenV1) if DenV1 > 0 else float('nan'),
            'vol_L2': float(math.sqrt(np.sum(WV * Diff * Diff) / DenV2)) if DenV2 > 0 else float('nan'),
            'mass_L1': float(np.sum(WM * AbsDiff) / DenM1) if DenM1 > 0 else float('nan'),
            'mass_L2': float(math.sqrt(np.sum(WM * Diff * Diff) / DenM2)) if DenM2 > 0 else float('nan'),
            'pt_median_rel': float(P50),
            'pt_p99_rel': float(P99),
        }

    return {
        'available': True,
        'overlap': Overlap,
        'dup_base': DupB,
        'dup_cand': DupC,
        'frac_base': Overlap / max(1, SnapBase['n_cells']),
        'frac_cand': Overlap / max(1, SnapCand['n_cells']),
        'norms': Norms,
    }


def CompareSnapshotsReport(BaselinePath, CandidatePath, RepeatPair=None, GlobalRefPath=None,
                           RMin=0.5, RMax=2000.0, NBins=16):
    print('=' * 100)
    print('RICH PHYSICS HDF5 SNAPSHOT COMPARISON')
    print('=' * 100)

    BaseSnap = LoadSnapshot(BaselinePath)
    CandSnap = LoadSnapshot(CandidatePath)
    BaseMeta = SnapshotSanityAndIntegrals(BaseSnap)
    CandMeta = SnapshotSanityAndIntegrals(CandSnap)

    Flags = []
    for Label, Meta, Path in (('BASE', BaseMeta, BaselinePath), ('CAND', CandMeta, CandidatePath)):
        print(f"  [{Label}] {Path}")
        print(f"         Time={Meta['time']:.10f}  Cycle={Meta['cycle']}  N_cells={Meta['n_cells']}  "
              f"sanity_ok={Meta['sanity_ok']}  non_finite={Meta['non_finite']}  negative={Meta['negative']}")
        if not Meta['sanity_ok']:
            Flags.append(f"FAIL [{Label}]: snapshot sanity failed non_finite={Meta['non_finite']} negative={Meta['negative']}")

    DtSnap = CandMeta['time'] - BaseMeta['time']
    CellRel = RelDiff(CandMeta['n_cells'], BaseMeta['n_cells'])
    print(f"  [DIFF] delta_t={DtSnap:+.6e}  delta_cells={CandMeta['n_cells'] - BaseMeta['n_cells']:+d} ({FmtPct(CellRel)})")

    # Optional repeat-spread pair and global reference
    RepMetaA = RepMetaB = None
    RepProfA = RepProfB = None
    RepIdNorms = RepRadNorms = None
    GlobMeta = GlobProf = GlobRadNorms = GlobIdNorms = None

    # Build radial edges: [0, RMin, ...log-spaced..., RMax, inf]
    LogEdges = np.geomspace(RMin, RMax, NBins + 1)
    Edges = np.concatenate(([0.0], LogEdges, [np.inf]))

    BaseProf = ComputeRadialProfiles(BaseSnap, Edges)
    CandProf = ComputeRadialProfiles(CandSnap, Edges)
    RadNorms = ComputeRadialBinNorms(BaseProf, CandProf)
    IdNorms = ComputeStableIdNorms(BaseSnap, CandSnap)

    if RepeatPair:
        RepSnapA = LoadSnapshot(RepeatPair[0])
        RepSnapB = LoadSnapshot(RepeatPair[1])
        RepMetaA = SnapshotSanityAndIntegrals(RepSnapA)
        RepMetaB = SnapshotSanityAndIntegrals(RepSnapB)
        RepProfA = ComputeRadialProfiles(RepSnapA, Edges)
        RepProfB = ComputeRadialProfiles(RepSnapB, Edges)
        RepRadNorms = ComputeRadialBinNorms(RepProfA, RepProfB)
        RepIdNorms = ComputeStableIdNorms(RepSnapA, RepSnapB)
        print(f"  [REP ] pair=({os.path.basename(RepeatPair[0])}, {os.path.basename(RepeatPair[1])}) "
              f"delta_t={RepMetaB['time'] - RepMetaA['time']:+.6e}")

    if GlobalRefPath:
        GlobSnap = LoadSnapshot(GlobalRefPath)
        GlobMeta = SnapshotSanityAndIntegrals(GlobSnap)
        GlobProf = ComputeRadialProfiles(GlobSnap, Edges)
        GlobRadNorms = ComputeRadialBinNorms(GlobProf, BaseProf)
        GlobIdNorms = ComputeStableIdNorms(GlobSnap, BaseSnap)
        print(f"  [GLOB] {GlobalRefPath}  Time={GlobMeta['time']:.10f}  N_cells={GlobMeta['n_cells']}")

    # 1. Global conserved integrals
    print('\n--- 1. Global Conserved Integrals ---')
    Hdr = f"{'Quantity':16s} | {'Baseline':>15s} | {'Candidate':>15s} | {'RelDiff':>11s}"
    if RepeatPair:
        Hdr += f" | {'RepSpread':>11s}"
    if GlobalRefPath:
        Hdr += f" | {'BaseVsGlob':>11s} | {'CandVsGlob':>11s}"
    print(Hdr)
    print('-' * len(Hdr))

    IntegralKeys = ('mass', 'volume', 'E_kin', 'E_int', 'E_rad', 'E_hydro', 'E_total',
                    'momentum_x', 'momentum_y', 'momentum_z', 'momentum_mag', 'com_x', 'com_y', 'com_z', 'com_r', 'star_mass')
    IntegralComp = {}
    for K in IntegralKeys:
        BV = BaseMeta['integrals'][K]
        CV = CandMeta['integrals'][K]
        RD = RelDiff(CV, BV)
        Line = f"{K:16s} | {FmtSci(BV, 6):>15s} | {FmtSci(CV, 6):>15s} | {FmtSci(RD, 3):>11s}"
        Rec = {'baseline': BV, 'candidate': CV, 'rel_diff': RD}
        if RepeatPair:
            RR = AbsRelDiff(RepMetaB['integrals'][K], RepMetaA['integrals'][K])
            Line += f" | {FmtSci(RR, 3):>11s}"
            Rec['repeat_rel_diff'] = RR
        if GlobalRefPath:
            GV = GlobMeta['integrals'][K]
            BG = RelDiff(BV, GV)
            CG = RelDiff(CV, GV)
            Line += f" | {FmtSci(BG, 3):>11s} | {FmtSci(CG, 3):>11s}"
            Rec['base_vs_global'] = BG
            Rec['cand_vs_global'] = CG
        print(Line)
        IntegralComp[K] = Rec

    # 2. Radial shell profiles around BH (0,0,0)
    print('\n--- 2. Log-Spaced Radial Shell Profiles Around BH (0,0,0) ---')
    print(f"{'r_shell':15s} | {'N_base':>9s} {'dN%':>7s} | {'M_base':>10s} {'dM%':>8s} | "
          f"{'dErad%':>8s} {'dEint%':>8s} {'dEkin%':>8s} | {'dMedRho%':>8s} {'dMedT%':>8s} {'dMedErad%':>9s} {'dMed|v|%':>8s}")
    print('-' * 124)
    TotalBaseMass = BaseMeta['integrals']['mass']
    ShellRows = []
    MaxSigShellDiffs = defaultdict(float)
    for B in range(len(Edges) - 1):
        NB = int(BaseProf['counts'][B])
        NC = int(CandProf['counts'][B])
        if NB == 0 and NC == 0:
            continue
        Lo, Hi = Edges[B], Edges[B + 1]
        Tag = f"[{Lo:.2g},{Hi:.2g})" if math.isfinite(Hi) else f"[{Lo:.2g},inf)"
        MB = float(BaseProf['mass'][B])
        MC = float(CandProf['mass'][B])
        DN = RelDiff(NC, NB) if NB > 0 else float('nan')
        DM = RelDiff(MC, MB) if MB > 0 else float('nan')
        DErad = RelDiff(float(CandProf['E_rad'][B]), float(BaseProf['E_rad'][B])) if BaseProf['E_rad'][B] > 0 else float('nan')
        DEint = RelDiff(float(CandProf['E_int'][B]), float(BaseProf['E_int'][B])) if BaseProf['E_int'][B] > 0 else float('nan')
        DEkin = RelDiff(float(CandProf['E_kin'][B]), float(BaseProf['E_kin'][B])) if BaseProf['E_kin'][B] > 0 else float('nan')
        DRho = RelDiff(float(CandProf['quantiles']['Density']['p50'][B]), float(BaseProf['quantiles']['Density']['p50'][B]))
        DT = RelDiff(float(CandProf['quantiles']['Temperature']['p50'][B]), float(BaseProf['quantiles']['Temperature']['p50'][B]))
        DErM = RelDiff(float(CandProf['quantiles']['Erad']['p50'][B]), float(BaseProf['quantiles']['Erad']['p50'][B]))
        DV = RelDiff(float(CandProf['quantiles']['Speed']['p50'][B]), float(BaseProf['quantiles']['Speed']['p50'][B]))

        print(f"{Tag:15s} | {NB:9d} {FmtPct(DN, 1):>7s} | {FmtSci(MB, 3):>10s} {FmtPct(DM, 2):>8s} | "
              f"{FmtPct(DErad, 2):>8s} {FmtPct(DEint, 2):>8s} {FmtPct(DEkin, 2):>8s} | "
              f"{FmtPct(DRho, 2):>8s} {FmtPct(DT, 2):>8s} {FmtPct(DErM, 2):>9s} {FmtPct(DV, 2):>8s}")

        # Track worst relative shell difference over significant shells (>= 1e-4 of total mass)
        if TotalBaseMass > 0 and MB >= 1e-4 * TotalBaseMass:
            for Key, Val in (('M', DM), ('E_rad', DErad), ('E_int', DEint), ('E_kin', DEkin),
                             ('med_rho', DRho), ('med_T', DT), ('med_Erad', DErM), ('med_|v|', DV)):
                if math.isfinite(Val):
                    MaxSigShellDiffs[Key] = max(MaxSigShellDiffs[Key], abs(Val))

        ShellRows.append({
            'r_lo': float(Lo), 'r_hi': float(Hi) if math.isfinite(Hi) else None,
            'n_base': NB, 'n_cand': NC, 'mass_base': MB, 'mass_cand': MC,
            'E_rad_base': float(BaseProf['E_rad'][B]), 'E_rad_cand': float(CandProf['E_rad'][B]),
            'E_int_base': float(BaseProf['E_int'][B]), 'E_int_cand': float(CandProf['E_int'][B]),
            'E_kin_base': float(BaseProf['E_kin'][B]), 'E_kin_cand': float(CandProf['E_kin'][B]),
            'quantiles_base': {F: {Q: float(BaseProf['quantiles'][F][Q][B]) for Q in ('p10', 'p50', 'p90')}
                               for F in ('Density', 'Temperature', 'Erad', 'Speed')},
            'quantiles_cand': {F: {Q: float(CandProf['quantiles'][F][Q][B]) for Q in ('p10', 'p50', 'p90')}
                               for F in ('Density', 'Temperature', 'Erad', 'Speed')},
            'rel_diff': {'N': DN, 'M': DM, 'E_rad': DErad, 'E_int': DEint, 'E_kin': DEkin,
                         'med_rho': DRho, 'med_T': DT, 'med_Erad': DErM, 'med_|v|': DV},
        })

    print('  Max |rel_diff| over mass-significant shells (M_shell >= 1e-4 M_tot): ' +
          ' '.join(f'{K}={FmtPct(V, 2)}' for K, V in sorted(MaxSigShellDiffs.items())))

    # Also print compact p10/p50/p90 baseline profile table for reference
    print('\n--- 2b. Baseline Radial Quantiles (p10 / p50 / p90) ---')
    print(f"{'r_shell':15s} | {'rho p10/p50/p90':29s} | {'T p10/p50/p90':29s} | {'|v| p10/p50/p90':29s}")
    print('-' * 111)
    for Row in ShellRows:
        Lo = Row['r_lo']
        Hi = Row['r_hi']
        Tag = f"[{Lo:.2g},{Hi:.2g})" if Hi is not None else f"[{Lo:.2g},inf)"
        QB = Row['quantiles_base']
        def Triple(F):
            return f"{FmtSci(QB[F]['p10'], 1)}/{FmtSci(QB[F]['p50'], 1)}/{FmtSci(QB[F]['p90'], 1)}"
        print(f"{Tag:15s} | {Triple('Density'):29s} | {Triple('Temperature'):29s} | {Triple('Speed'):29s}")

    # 3. Radial-bin L1/L2 norms
    print('\n--- 3. Radial-Bin Volume/Mass-Weighted L1 & L2 Norms ---')
    Hdr3 = f"{'Field':12s} | {'Vol_L1':>10s} {'Vol_L2':>10s} | {'Mass_L1':>10s} {'Mass_L2':>10s}"
    if RepRadNorms:
        Hdr3 += f" | {'Rep_ML1':>10s} {'Rep_ML2':>10s}"
    if GlobRadNorms:
        Hdr3 += f" | {'BaseVsG_ML1':>11s} {'BaseVsG_ML2':>11s}"
    print(Hdr3)
    print('-' * len(Hdr3))
    for F in ('Density', 'Pressure', 'Erad', 'Temperature', 'Speed'):
        R = RadNorms[F]
        Line = f"{F:12s} | {FmtSci(R['vol_L1'], 3):>10s} {FmtSci(R['vol_L2'], 3):>10s} | " \
               f"{FmtSci(R['mass_L1'], 3):>10s} {FmtSci(R['mass_L2'], 3):>10s}"
        if RepRadNorms:
            RR = RepRadNorms[F]
            Line += f" | {FmtSci(RR['mass_L1'], 3):>10s} {FmtSci(RR['mass_L2'], 3):>10s}"
        if GlobRadNorms:
            GR = GlobRadNorms[F]
            Line += f" | {FmtSci(GR['mass_L1'], 3):>11s} {FmtSci(GR['mass_L2'], 3):>11s}"
        print(Line)

    # 4. Stable-ID matched L1/L2 norms
    print('\n--- 4. Stable-ID Matched Volume/Mass-Weighted L1 & L2 Norms ---')
    if IdNorms.get('available') and IdNorms.get('overlap', 0) > 0:
        print(f"  ID overlap: {IdNorms['overlap']} cells "
              f"({100.0 * IdNorms['frac_base']:.2f}% of base, {100.0 * IdNorms['frac_cand']:.2f}% of cand)")
        Hdr4 = f"{'Field':12s} | {'Vol_L1':>10s} {'Vol_L2':>10s} | {'Mass_L1':>10s} {'Mass_L2':>10s} | {'Pt_p50':>10s} {'Pt_p99':>10s}"
        if RepIdNorms and RepIdNorms.get('overlap', 0) > 0:
            Hdr4 += f" | {'Rep_ML1':>10s}"
        if GlobIdNorms and GlobIdNorms.get('overlap', 0) > 0:
            Hdr4 += f" | {'BaseVsG_ML1':>11s}"
        print(Hdr4)
        print('-' * len(Hdr4))
        for F in ('Density', 'Pressure', 'Erad', 'Temperature', 'Speed'):
            N = IdNorms['norms'][F]
            Line = f"{F:12s} | {FmtSci(N['vol_L1'], 3):>10s} {FmtSci(N['vol_L2'], 3):>10s} | " \
                   f"{FmtSci(N['mass_L1'], 3):>10s} {FmtSci(N['mass_L2'], 3):>10s} | " \
                   f"{FmtSci(N['pt_median_rel'], 3):>10s} {FmtSci(N['pt_p99_rel'], 3):>10s}"
            if RepIdNorms and RepIdNorms.get('overlap', 0) > 0:
                Line += f" | {FmtSci(RepIdNorms['norms'][F]['mass_L1'], 3):>10s}"
            if GlobIdNorms and GlobIdNorms.get('overlap', 0) > 0:
                Line += f" | {FmtSci(GlobIdNorms['norms'][F]['mass_L1'], 3):>11s}"
            print(Line)
    else:
        print(f"  ID matching unavailable or zero overlap: {IdNorms}")

    if Flags:
        print('\n--- SNAPSHOT FLAGS ---')
        for F in Flags:
            print('  ' + F)
    else:
        print('\n--- SNAPSHOT FLAGS: NONE (0 NaN/Inf, 0 negative physical fields) ---')

    return {
        'baseline': BaseMeta,
        'candidate': CandMeta,
        'integrals': IntegralComp,
        'radial_shells': ShellRows,
        'max_sig_shell_diffs': dict(MaxSigShellDiffs),
        'radial_norms': RadNorms,
        'id_norms': IdNorms,
        'repeat_radial_norms': RepRadNorms,
        'repeat_id_norms': RepIdNorms,
        'global_radial_norms': GlobRadNorms,
        'global_id_norms': GlobIdNorms,
        'flags': Flags,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def Main():
    Parser = argparse.ArgumentParser(description='Quantitative physics comparison suite for RICH logs & HDF5 snapshots.')
    Sub = Parser.add_subparsers(dest='command', required=True)

    PLogs = Sub.add_parser('logs', help='Compare candidate vs baseline run logs (+ natural repeat spread).')
    PLogs.add_argument('--baseline', nargs='+', required=True, metavar='LABEL=LOG[,ERR]',
                       help='One or more baseline logs (pass >=2 to measure natural repeat spread).')
    PLogs.add_argument('--candidate', nargs='*', default=[], metavar='LABEL=LOG[,ERR]',
                       help='Zero or more candidate logs to compare against baseline(s).')
    PLogs.add_argument('--t-match', type=float, default=None, help='Override matched simulation end time.')
    PLogs.add_argument('--json', dest='json_out', default=None, help='Write machine-readable JSON report.')

    PSnap = Sub.add_parser('snapshots', help='Compare two HDF5 snapshots (snap_full_*.h5).')
    PSnap.add_argument('--baseline', required=True, help='Baseline HDF5 snapshot path.')
    PSnap.add_argument('--candidate', required=True, help='Candidate HDF5 snapshot path.')
    PSnap.add_argument('--repeat-pair', nargs=2, default=None, metavar=('SNAP_A', 'SNAP_B'),
                       help='Optional baseline live-repeat pair to calibrate natural spread.')
    PSnap.add_argument('--global-ref', default=None, help='Optional global-timestepping reference snapshot (e.g. G50/J1).')
    PSnap.add_argument('--r-min', type=float, default=0.5, help='Inner log-bin radius (default 0.5).')
    PSnap.add_argument('--r-max', type=float, default=2000.0, help='Outer log-bin radius (default 2000.0).')
    PSnap.add_argument('--nbins', type=int, default=16, help='Number of log-spaced radial shells (default 16).')
    PSnap.add_argument('--json', dest='json_out', default=None, help='Write machine-readable JSON report.')

    PRep = Sub.add_parser('report', help='Combined logs + snapshots verification report.')
    PRep.add_argument('--baseline-logs', nargs='+', required=True, metavar='LABEL=LOG[,ERR]')
    PRep.add_argument('--candidate-logs', nargs='+', required=True, metavar='LABEL=LOG[,ERR]')
    PRep.add_argument('--baseline-snap', required=True)
    PRep.add_argument('--candidate-snap', required=True)
    PRep.add_argument('--repeat-pair', nargs=2, default=None, metavar=('SNAP_A', 'SNAP_B'))
    PRep.add_argument('--global-ref', default=None)
    PRep.add_argument('--t-match', type=float, default=None)
    PRep.add_argument('--r-min', type=float, default=0.5)
    PRep.add_argument('--r-max', type=float, default=2000.0)
    PRep.add_argument('--nbins', type=int, default=16)
    PRep.add_argument('--json', dest='json_out', default=None)

    Args = Parser.parse_args()
    ExitCode = 0
    OutObj = {}

    if Args.command == 'logs':
        OutObj = CompareLogsReport(Args.baseline, Args.candidate, TMatchOverride=Args.t_match)
        if any(F.startswith('FAIL') for F in OutObj['flags']):
            ExitCode = 1
    elif Args.command == 'snapshots':
        OutObj = CompareSnapshotsReport(
            Args.baseline, Args.candidate, RepeatPair=Args.repeat_pair, GlobalRefPath=Args.global_ref,
            RMin=Args.r_min, RMax=Args.r_max, NBins=Args.nbins)
        if any(F.startswith('FAIL') for F in OutObj['flags']):
            ExitCode = 1
    elif Args.command == 'report':
        LogRes = CompareLogsReport(Args.baseline_logs, Args.candidate_logs, TMatchOverride=Args.t_match)
        print()
        SnapRes = CompareSnapshotsReport(
            Args.baseline_snap, Args.candidate_snap, RepeatPair=Args.repeat_pair, GlobalRefPath=Args.global_ref,
            RMin=Args.r_min, RMax=Args.r_max, NBins=Args.nbins)
        AllFlags = LogRes['flags'] + SnapRes['flags']
        OutObj = {'logs': LogRes, 'snapshots': SnapRes, 'flags': AllFlags}
        print('\n' + '=' * 100)
        Verdict = 'FAIL' if any(F.startswith('FAIL') for F in AllFlags) else ('WARN' if AllFlags else 'PASS')
        print(f'COMBINED PHYSICS VERDICT: {Verdict} (flags={len(AllFlags)})')
        print('=' * 100)
        if Verdict == 'FAIL':
            ExitCode = 1

    if Args.json_out:
        with open(Args.json_out, 'w') as Handle:
            json.dump(OutObj, Handle, indent=2, default=str)

    sys.exit(ExitCode)


if __name__ == '__main__':
    Main()
