"""
Qm9 dataset:
    - "mol_id" - Molecule ID (gdb9 index) (gdb9 index of the .xyz file)
    - "A" - Rotational constant (unit: GHz)
    - "B" - Rotational constant (unit: GHz)
    - "C" - Rotational constant (unit: GHz)
    - "mu" - Dipole moment (unit: D)
    - "alpha" - Isotropic polarizability (unit: Bohr^3)
    - "homo" - Highest occupied molecular orbital energy (unit: Hartree)
    - "lumo" - Lowest unoccupied molecular orbital energy (unit: Hartree)
    - "gap" - Gap between HOMO and LUMO (unit: Hartree)
    - "r2" - Electronic spatial extent (unit: Bohr^2)
    - "zpve" - Zero point vibrational energy (unit: Hartree)
    - "u0" - Internal energy at 0K (unit: Hartree)
    - "u298" - Internal energy at 298.15K (unit: Hartree)
    - "h298" - Enthalpy at 298.15K (unit: Hartree)
    - "g298" - Free energy at 298.15K (unit: Hartree)
    - "cv" - Heat capacity at 298.15K (unit: cal/(mol*K))
    - "u0_atom" - Atomization energy at 0K (unit: kcal/mol)
    - "u298_atom" - Atomization energy at 298.15K (unit: kcal/mol)
    - "h298_atom" - Atomization enthalpy at 298.15K (unit: kcal/mol)
    - "g298_atom" - Atomization free energy at 298.15K (unit: kcal/mol)

information source: https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/qm9_datasets.py
data source: https://figshare.com/collections/Quantum_chemistry_structures_and_properties_of_134_kilo_molecules/978904
More information :https://www.nature.com/articles/sdata201422#Tab3
"""

import os
import numpy as np
import re

# Only these 12 targets
TARGET_NAMES = [
    "mu", "alpha", "homo", "lumo", "gap", "r2",
    "zpve", "u0", "u298", "h298", "g298", "cv"
]

def fix_values(value):
    # converts things like 1.23*^5 to 1.23e5
    return float(re.sub(r'(\d+)\*\^([-+]?\d+)', r'\1e\2', value))

def extract_qm9_data_and_targets(file_path):
    try:
        with open(file_path, 'r') as file:
            lines = file.readlines()

        # line 1: number of atoms
        num_atoms = int(lines[0].strip())

        # line 2: QM9 properties line, e.g.
        #   "gdb 1  157.7118  157.70997  157.70699  0.  13.21  -0.3877  0.1171  0.5048  35.3641  0.044749 ..."
        # The molecule tag is TWO tokens ("gdb" and the index), so the properties start at position 2:
        # 2: A, 3: B, 4: C, 5: mu, 6: alpha, 7: homo, 8: lumo, 9: gap, 10: r2,
        # 11: zpve, 12: u0, 13: u298, 14: h298, 15: g298, 16: cv
        props = lines[1].strip().split()
        start = 2 if props[0] == "gdb" else 1   # also accept files where the tag is one token ("gdb_1")
        values = props[start:]
        if len(values) < 15:
            raise ValueError(f"Property line has only {len(values)} values after the tag, expected 15.")

        names_in_file = ["A", "B", "C", "mu", "alpha", "homo", "lumo", "gap", "r2",
                         "zpve", "u0", "u298", "h298", "g298", "cv"]
        parsed = {name: fix_values(v) for name, v in zip(names_in_file, values)}
        targets = {name: parsed[name] for name in TARGET_NAMES}

        atom_data = []
        for line in lines[2:2 + num_atoms]:
            parts = line.strip().split()
            if len(parts) >= 4:
                element = parts[0]
                x, y, z = map(fix_values, parts[1:4])
                atom_data.append((element, np.array([x, y, z], dtype=np.float32)))

        return atom_data, targets

    except Exception as e:
        print(f"Error processing file {file_path}: {e}")
        return None, None


def process_qm9_files(directory, max_molecules=None):
    """Read QM9 .xyz files from `directory`.

    The 3D coordinates are taken directly from the .xyz files (DFT-optimized QM9 geometries).

    Parameters
    ----------
    directory : str
        Folder containing the QM9 .xyz files.
    max_molecules : int or None
        Read only the first `max_molecules` files (sorted by name). None reads all files.

    Returns
    -------
    all_molecules : list of lists of (element, xyz) tuples
    all_targets : np.ndarray of shape (n_molecules, 12), in the original QM9 units
    """
    all_molecules = []
    all_targets = []

    filenames = sorted([f for f in os.listdir(directory) if f.endswith(".xyz")])
    if max_molecules is not None:
        filenames = filenames[:max_molecules]

    for filename in filenames:
        file_path = os.path.join(directory, filename)
        atom_data, targets = extract_qm9_data_and_targets(file_path)

        if atom_data is not None and targets is not None:
            all_molecules.append(atom_data)
            all_targets.append([targets[name] for name in TARGET_NAMES])

    all_targets = np.array(all_targets, dtype=np.float32)

    print(f"Total .xyz files processed: {len(all_molecules)}")
    print(f"Target array shape: {all_targets.shape}")  

    return all_molecules, all_targets


if __name__ == "__main__":
    # Quick check on the sample data included in the repository.
    all_molecules, y = process_qm9_files("qm9_sample_dataset")
