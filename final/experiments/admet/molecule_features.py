"""Drug-chemistry features from the provided `drug_smiles` column (HINT's molecule/ADMET idea, rule-based).

No outside data and no labels are used: every feature is computed from one trial's own SMILES strings
with RDKit's built-in descriptors and published closed-form rules.

Per molecule
  physchem : MolWt, Crippen logP, TPSA, H-bond donors/acceptors, rotatable bonds, rings, aromatic rings,
             fraction sp3, heavy atoms, formal charge, QED drug-likeness
  admet    : A  Lipinski rule-of-5 violations, Veber pass, ESOL solubility (Delaney 2004),
                GI absorption (TPSA <= 142 and -2.3 <= logP <= 6.8, a box version of the BOILED-Egg)
             D  BBB permeation (TPSA <= 79 and 0.4 <= logP <= 6.0, box version of the BOILED-Egg yolk)
             T  structural alerts: Brenk (toxic/reactive groups) and PAINS counts
             (M and E have no reliable closed-form rule, so they are not covered.)
Per trial: mean / max / min over the trial's molecules, number of molecules, has-molecule flag.
Trials without SMILES get NaN (the trees handle missing values natively) or median + flag (imputation).
Fingerprints: Morgan radius 2, 1024 bits, OR over the trial's molecules (compressed later, fit rows only).
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

RDLogger.DisableLog("rdApp.*")

_params = FilterCatalogParams()
_params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
BRENK = FilterCatalog(_params)
_params = FilterCatalogParams()
_params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
PAINS = FilterCatalog(_params)
FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

PHYSCHEM = ["mw", "logp", "tpsa", "hbd", "hba", "rotb", "rings", "arom_rings", "fsp3", "heavy", "charge", "qed"]
ADMET = ["lipinski_viol", "veber_pass", "esol_logS", "gi_absorb", "bbb", "brenk_alerts", "pains_alerts"]


def molecule_row(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    mw, logp, tpsa = Descriptors.MolWt(m), Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m)
    hbd, hba, rotb = Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m), Lipinski.NumRotatableBonds(m)
    heavy = m.GetNumHeavyAtoms()
    arom_atoms = sum(a.GetIsAromatic() for a in m.GetAtoms())
    row = {"mw": mw, "logp": logp, "tpsa": tpsa, "hbd": hbd, "hba": hba, "rotb": rotb,
           "rings": rdMolDescriptors.CalcNumRings(m), "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
           "fsp3": rdMolDescriptors.CalcFractionCSP3(m), "heavy": heavy,
           "charge": Chem.GetFormalCharge(m), "qed": QED.qed(m)}
    row["lipinski_viol"] = (mw > 500) + (logp > 5) + (hbd > 5) + (hba > 10)
    row["veber_pass"] = float(rotb <= 10 and tpsa <= 140)
    row["esol_logS"] = 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rotb - 0.74 * (arom_atoms / max(heavy, 1))
    row["gi_absorb"] = float(tpsa <= 142 and -2.3 <= logp <= 6.8)
    row["bbb"] = float(tpsa <= 79 and 0.4 <= logp <= 6.0)
    row["brenk_alerts"] = len(BRENK.GetMatches(m))
    row["pains_alerts"] = len(PAINS.GetMatches(m))
    return row, np.array(FPGEN.GetFingerprintAsNumPy(m), dtype=np.uint8)


def trial_features(smiles_column):
    """Returns (dense DataFrame of per-trial features with NaN when no molecule, fingerprint matrix)."""
    cache = {}
    names = PHYSCHEM + ADMET
    dense = np.full((len(smiles_column), 3 * len(names) + 2), np.nan)
    fps = np.zeros((len(smiles_column), 1024), dtype=np.uint8)
    for i, value in enumerate(smiles_column):
        mols = [s.strip() for s in str(value).split(";") if s.strip()] if isinstance(value, str) else []
        rows = []
        for s in mols:
            if s not in cache:
                cache[s] = molecule_row(s)
            if cache[s] is not None:
                rows.append(cache[s])
        dense[i, -2] = len(rows)
        dense[i, -1] = float(len(rows) > 0)
        if rows:
            table = np.array([[r[0][n] for n in names] for r in rows], dtype=float)
            dense[i, :3 * len(names)] = np.concatenate([table.mean(0), table.max(0), table.min(0)])
            fps[i] = np.bitwise_or.reduce(np.stack([r[1] for r in rows]), axis=0)
    cols = [f"{n}_{agg}" for agg in ("mean", "max", "min") for n in names] + ["n_molecules", "has_molecule"]
    return pd.DataFrame(dense, columns=cols), fps


def column_groups():
    agg = ("mean", "max", "min")
    return {"physchem": [f"{n}_{a}" for a in agg for n in PHYSCHEM],
            "admet": [f"{n}_{a}" for a in agg for n in ADMET],
            "count": ["n_molecules", "has_molecule"]}
