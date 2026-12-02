# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/OpenAlphaDiffract/blob/main/LICENSE

import numpy as np
import sys
import os
from pathlib import Path
import traceback
import shutil

from pymatgen.symmetry.groups import SpaceGroup

# --- Configuration ---
# Container-only: insert parent GSAS-II directory and import package
GSAS_II_PARENT = os.environ.get("GSAS_II_PATH", "/opt/conda/envs/sim/GSAS-II")
if GSAS_II_PARENT not in sys.path:
    sys.path.insert(0, GSAS_II_PARENT)
try:
    from GSASII import GSASIIscriptable as G2sc
except ImportError:
    sys.exit(f"FATAL ERROR: Could not import GSASII.GSASIIscriptable. Checked parent '{GSAS_II_PARENT}'. Ensure gsas2pkg is installed or set GSAS_II_PATH correctly.")

def suppress_worker_stdout():
    """
    Redirect stdout to /dev/null in worker processes without affecting stderr.
    This silences Python-level prints and C-extension writes to fd=1.
    """
    # Redirect Python-level prints
    try:
        sys.stdout = open(os.devnull, 'w')
    except Exception:
        pass
    # Redirect OS-level fd 1 (stdout) to /dev/null for any C-level writes
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 1)
        os.close(devnull_fd)
    except Exception:
        pass

# --- START: Metadata Parsing Logic ---
# This section contains all functions needed to parse metadata directly from
# the source .cif and .dif/.txt files, which is more reliable than using
# the GSAS-II object model after the fact.

def get_crystal_system(x):
    """Converts a space group number to a crystal system category."""
    if not isinstance(x, (int, float)): return None
    if x <= 2: return 1      # Triclinic
    elif x <= 15: return 2   # Monoclinic
    elif x <= 74: return 3   # Orthorhombic
    elif x <= 142: return 4  # Tetragonal
    elif x <= 167: return 5  # Trigonal
    elif x <= 194: return 6  # Hexagonal
    elif x <= 230: return 7  # Cubic
    else: return None

# Define conversion dictionary between space group symbols and numbers
sg_num_dict = {k['short_h_m']:k['number'] for k in SpaceGroup.SYMM_OPS}
# Maintain a list of syntax differences and their corrections
altSG_dict = {'Pn3': 'Pn-3', 'Fm3m': 'Fm-3m', 'Pa3':'Pa-3', 'Fd3c': 'Fd-3c', 'Ia3d': 'Ia-3d', 'Fd3m': 'Fd-3m', 'Im3': 'Im-3',
              'Ia3': 'Ia-3', 'Pm3m': 'Pm-3m', 'Fd3': 'Fd-3', 'Pn3m': 'Pn-3m', 'Pm3n': 'Pm-3n', 'Im3m': 'Im-3m',
              'P2_12_12_': 'P2_12_12', 'Cmca': 'Cmce'}

def no_extra_chars(string): return ' '.join(list(string))
def extra_chars(sg):
    s, sub_flag, div_flag, neg_flag = [], 0, 0, 0
    for i in range(len(sg)):
        if sub_flag == 1: sub_flag = 0; continue
        if neg_flag == 1: neg_flag = 0; continue
        if div_flag == 1: div_flag = 0; continue
        if sg[i] == '_':
            if i + 1 < len(sg): s[-1] = s[-1] + sg[i+1]; sub_flag = 1
        elif sg[i] == '-':
            if i + 1 < len(sg): s.append(sg[i] + sg[i+1]); neg_flag = 1
        elif sg[i] == '/':
            if i + 1 < len(sg): s[-1] = s[-1] + '/' + sg[i+1]; div_flag = 1
        else: s.append(sg[i])
    return ' '.join(s)

def convert_space_group_for_gsas(sg):
    if sg.endswith(('-H', '-R')): sg = sg.split('-')[0]
    if '_' in sg or '-' in sg or '/' in sg: return extra_chars(sg)
    else: return no_extra_chars(sg)

def get_sg_num_from_symbol(sg_symbol):
    if sg_symbol in altSG_dict: sg_symbol = altSG_dict[sg_symbol]
    try: return sg_num_dict[sg_symbol]
    except KeyError:
        try: return SpaceGroup.sg_encoding[sg_symbol]['int_number']
        except KeyError: return None

def _parse_cif_file(file_path, parse_from_comment: bool = False):
    """Parses a CIF file to get the space group number."""
    sg_num = None
    with open(file_path, 'r', errors='ignore') as f:
        for raw_line in f:
            line = raw_line.strip()

            if parse_from_comment:
                # Prefer provenance comment inserted by downloader, e.g.:
                # # _original__symmetry_space_group_name_H-M   'I-43m'
                if line.startswith("# _original_symmetry_space_group_name_H-M"):
                    if '"' in line:
                        sg_sym = line.split('"')[1].replace(' ', '')
                    elif "'" in line:
                        sg_sym = line.split("'")[1].replace(' ', '')
                    sg_num = get_sg_num_from_symbol(sg_sym)
                    return sg_num, get_crystal_system(sg_num)
                
            else:
                # Standard CIF tags (non-comment)
                if '_symmetry_Int_Tables_number' in line or '_space_group_IT_number' in line:
                    try:
                        sg_num = int(line.split()[-1])
                        return sg_num, get_crystal_system(sg_num)
                    except (ValueError, IndexError): continue

                # H-M name tag with quoted values (ignore commented lines)
                if '_symmetry_space_group_name_H-M' in line and not line.startswith("#"):
                    if '"' in line:
                        sg_sym = line.split('"')[1].replace(' ', '')
                    elif "'" in line:
                        sg_sym = line.split("'")[1].replace(' ', '')
                    sg_num = get_sg_num_from_symbol(sg_sym)
                    return sg_num, get_crystal_system(sg_num)

    return None, None

def _parse_rruff_file(file_path):
    """Parses a RRUFF DIF/TXT file for all simulation data."""
    cell_data, raw_sg, atoms, gsas_sg, sg_num, cs = [], None, [], None, None, None
    in_atom_block = False
    try:
        with open(file_path, 'r', errors='ignore') as f:
            for line in f:
                clean_line = line.replace('\\par', '').strip()
                if not clean_line and in_atom_block: in_atom_block = False; continue
                if 'CELL PARAMETERS' in clean_line:
                    parts = clean_line.split()
                    if len(parts) >= 8: cell_data = [float(p) for p in parts[2:8]]
                elif 'SPACE GROUP' in clean_line: raw_sg = clean_line.split()[-1]
                elif 'ATOM' in clean_line and 'X' in clean_line: in_atom_block = True; continue
                if in_atom_block:
                    parts = clean_line.split()
                    try:
                        if parts[0] in ['Oh','Wa','Ow','Oa','Ob','Oc','Od','Sl', 'OH','Oo','Op','Ol','Oe'] or len(parts) < 6: continue
                        iso_b = float(parts[5]); uiso = iso_b / (8 * np.pi**2)
                        atoms.append([parts[0], float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), uiso])
                    except (ValueError, IndexError): continue
    except Exception as e: print(f"Error parsing {file_path}: {e}")
    
    if raw_sg:
        gsas_sg = convert_space_group_for_gsas(raw_sg)
        sg_num = get_sg_num_from_symbol(raw_sg)
        if sg_num: cs = get_crystal_system(sg_num)

    return cell_data, gsas_sg, atoms, sg_num, cs

# --- END of Parsing Logic ---

def _parse_cif_lattice_params(file_path):
    """
    Light-weight parser to extract lattice constants and angles from a CIF file.
    Returns (a, b, c, alpha, beta, gamma) or None if parsing fails.
    """
    d = {}
    try:
        with open(file_path, 'r', errors='ignore') as f:
            for l in f:
                if '_cell_length' in l or '_cell_angle' in l:
                    parts = l.strip().split()
                    if not parts:
                        continue
                    key = parts[0]
                    val = parts[-1]
                    # Trim uncertainty parentheses e.g. 5.431(2)
                    if '(' in val:
                        val = val[:val.find('(')]
                    # Correct occasional quote artifacts
                    val = val.replace("'", "")
                    try:
                        d[key] = float(val)
                    except Exception:
                        # Failed to parse a numeric value; abort parsing
                        return None
    except Exception:
        return None

    required = ['_cell_length_a', '_cell_length_b', '_cell_length_c',
                '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma']
    if all(k in d for k in required):
        return (d['_cell_length_a'], d['_cell_length_b'], d['_cell_length_c'],
                d['_cell_angle_alpha'], d['_cell_angle_beta'], d['_cell_angle_gamma'])
    return None

def _compute_invariants(a, b, c, alpha, beta, gamma):
    """
    Compute lattice invariants I1 and I2 from lattice parameters.
    Mirrors the logic used in tools/add_cif_params_to_training_data.py.
    Returns numpy float64 values.
    """
    alpha_rad = np.deg2rad(alpha)
    beta_rad = np.deg2rad(beta)
    gamma_rad = np.deg2rad(gamma)

    a2 = np.square(a)
    b2 = np.square(b)
    c2 = np.square(c)

    # I1 = sqrt(a^2 + b^2 + c^2)
    I1 = np.sqrt(a2 + b2 + c2)

    sin2_alpha = np.square(np.sin(alpha_rad))
    sin2_beta = np.square(np.sin(beta_rad))
    sin2_gamma = np.square(np.sin(gamma_rad))

    # I2 = sqrt(b^2 c^2 sin^2(alpha) + a^2 c^2 sin^2(beta) + a^2 b^2 sin^2(gamma))
    I2 = np.sqrt(b2 * c2 * sin2_alpha + a2 * c2 * sin2_beta + a2 * b2 * sin2_gamma)
    return I1, I2

def run_single_simulation(params):
    job_id = params['job_id']
    input_file = Path(params['input_file'])
    worker_dir = Path(params['worker_dir'])
    worker_dir.mkdir(parents=True, exist_ok=True)
    
    file_type, cs, sg_num, sim_data = None, None, None, {}

    try:
        # Directory sharding by stem
        stem = input_file.stem
        base_out_dir = Path(params['output_data_dir'])
        shard_dir = base_out_dir / stem
        shard_dir.mkdir(parents=True, exist_ok=True)
        out_filename = params['output_filename']
        out_path = shard_dir / out_filename

        # Early skip if file exists
        if out_path.exists():
            if params['cleanup_worker_dir']:
                try:
                    shutil.rmtree(worker_dir)
                except Exception:
                    pass
            return True

        # Generate parameters inside worker from seed and ranges
        rng = np.random.default_rng(params['seed'])
        pr = params['param_ranges']
        # Populate params with concrete values expected by downstream code
        params['strain'] = float(rng.uniform(*pr['strain_range']))
        params['size'] = float(rng.uniform(*pr['size_range']))
        params['U'] = float(rng.uniform(*pr['U_range']))
        params['V'] = float(rng.uniform(*pr['V_range']))
        params['W'] = float(rng.uniform(*pr['W_range']))
        params['st'] = float(rng.uniform(*pr['st_range']))
        params['en'] = float(rng.uniform(*pr['en_range']))
        params['Npoints'] = int(rng.uniform(*pr['Npoints_range']))
        params['scaler'] = float(rng.uniform(*pr['scaler_range']))
        params['wl'] = float(rng.uniform(*pr['wl_range']))
        params['proportional_noise_range'] = tuple(pr['proportional_noise_range'])
        params['constant_noise_range'] = tuple(pr['constant_noise_range'])
        params['noise_seed'] = int(rng.integers(1_000_000_000))

        if input_file.suffix.lower() == '.cif':
            file_type = 'cif'
            sg_num, cs = _parse_cif_file(input_file, parse_from_comment=params['parse_from_comment'])
            if sg_num is None: raise ValueError("Could not parse space group number from CIF.")
        elif input_file.suffix.lower() in ['.dif', '.txt']:
            file_type = 'dif'
            cell, gsas_sg, atoms, sg_num, cs = _parse_rruff_file(input_file)
            if not all([cell, gsas_sg, atoms, sg_num, cs]): raise ValueError("Incomplete data in DIF file.")
            sim_data = {'cell': cell, 'sg': gsas_sg, 'atoms': atoms}
        else: return False

        gpx = G2sc.G2Project(newgpx=(worker_dir / 'project.gpx'))
        phase = None
        if file_type == 'cif': phase = gpx.add_phase(str(input_file), phasename=input_file.stem, fmthint='CIF')
        elif file_type == 'dif':
            phase = gpx.add_phase(phasename=input_file.stem, spacegroup=sim_data['sg'], cell=sim_data['cell'])
            for i, atom in enumerate(sim_data['atoms']):
                phase.add_atom(lbl=f'{atom[0]}{i+1}', element=atom[0], x=atom[1], y=atom[2], z=atom[3], uiso=atom[5], occ=atom[4])

        hist = gpx.add_simulated_powder_histogram('simulation', params['instprm_file'],
            params['st'], params['en'], Npoints=params['Npoints'],
            phases=gpx.phases(), scale=params['scaler'], wavelength=params['wl'])
        
        hist.InstrumentParameters['U'] = [params['U'], params['U'], False]
        hist.InstrumentParameters['V'] = [params['V'], params['V'], False]
        hist.InstrumentParameters['W'] = [params['W'], params['W'], False]
        if params['strain'] > 0: phase.setSampleProfile(hist, 'm', 'u', params['strain'], 10000, [0,0,1], 1)
        if params['size'] > 0: phase.setSampleProfile(hist, 's', 'i', params['size'])
        phase.HAPvalue('Scale', 1.0)
        gpx.data['Controls']['data']['max cyc'] = 0
        gpx.do_refinements()
        
        # Use ycalc for noise-free patterns and yobs for patterns with default noise
        y_clean = gpx.histogram(0).getdata('ycalc').data
        
        # --- NOISE INJECTION ---
        noise_rng = np.random.default_rng(params['noise_seed'])
        y_noisy = y_clean.copy()

        p_low, p_high = params['proportional_noise_range']
        if p_high > p_low:
            proportional_noise = y_noisy * noise_rng.uniform(p_low, p_high, size=y_noisy.shape)
            y_noisy += proportional_noise

        c_low, c_high = params['constant_noise_range']
        if c_high > c_low:
            constant_noise = noise_rng.uniform(c_low, c_high, size=y_noisy.shape)
            y_noisy += constant_noise
            
        y_noisy[y_noisy < 0] = 0
        # --- END OF NOISE INJECTION ---

        # Extract lattice parameters and compute invariants to include in output
        a = b = c = alpha = beta = gamma = None
        if file_type == 'dif':
            try:
                a, b, c, alpha, beta, gamma = sim_data['cell']
            except Exception:
                pass
        elif file_type == 'cif':
            try:
                res = _parse_cif_lattice_params(input_file)
                if res is not None:
                    a, b, c, alpha, beta, gamma = res
            except Exception:
                pass

        I1 = I2 = None
        if all(v is not None for v in (a, b, c, alpha, beta, gamma)):
            I1, I2 = _compute_invariants(a, b, c, alpha, beta, gamma)

        output_data = {'dp': y_noisy, 'simulation_parameters': params,
                       'cs': cs, 'sg': sg_num}
        # Add lattice parameters and invariants if available
        if a is not None: output_data['_cell_length_a'] = a
        if b is not None: output_data['_cell_length_b'] = b
        if c is not None: output_data['_cell_length_c'] = c
        if alpha is not None: output_data['_cell_angle_alpha'] = alpha
        if beta is not None: output_data['_cell_angle_beta'] = beta
        if gamma is not None: output_data['_cell_angle_gamma'] = gamma
        if I1 is not None: output_data['I1'] = I1
        if I2 is not None: output_data['I2'] = I2
        
        np.save(out_path, output_data, allow_pickle=True)
        if params['cleanup_worker_dir']: shutil.rmtree(worker_dir)
        return True

    except Exception as e:
        error_dir = Path(params['error_dir'])
        error_dir.mkdir(parents=True, exist_ok=True)
        # Name the error file to match the .npy scheme (same stem + variation index)
        out_filename = params['output_filename']
        err_name = f"{Path(out_filename).stem}.error.txt"
        with open(error_dir / err_name, 'w') as f:
            f.write(
                f"--- ERROR Job {job_id} ---\n"
                f"File: {input_file.name}\n"
                f"Planned Output: {out_filename}\n"
                f"Error: {e}\n"
                f"Traceback:\n{traceback.format_exc()}"
            )
        return False
