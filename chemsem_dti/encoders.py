#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Chemical token features, graph/set encoders, and expert initialization modules.

The initialization scaffold preserves the constructor order and state-dict keys
of the independently trained experts. Prediction uses SingleViewDTINet.
"""

import hashlib
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


ESM_LAYERS = {
    "esm2_t6_8M_UR50D": 6,
    "esm2_t12_35M_UR50D": 12,
    "esm2_t30_150M_UR50D": 30,
    "esm2_t33_650M_UR50D": 33,
    "esm2_t36_3B_UR50D": 36,
}

ESM_DIMS = {
    "esm2_t6_8M_UR50D": 320,
    "esm2_t12_35M_UR50D": 480,
    "esm2_t30_150M_UR50D": 640,
    "esm2_t33_650M_UR50D": 1280,
    "esm2_t36_3B_UR50D": 2560,
}

COMMON_ATOMS = [1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

FUNCTIONAL_GROUP_SMARTS = [
    ("hydroxyl", "[OX2H]"),
    ("phenol", "c[OX2H]"),
    ("amine", "[NX3;H2,H1,H0;!$(NC=O)]"),
    ("amide", "C(=O)N"),
    ("carboxyl", "C(=O)[OX2H1]"),
    ("ester", "C(=O)O[#6]"),
    ("ether", "[OD2]([#6])[#6]"),
    ("carbonyl", "[CX3]=[OX1]"),
    ("aromatic", "a1aaaaa1"),
    ("hetero_aromatic", "[a;!c]"),
    ("sulfonamide", "S(=O)(=O)N"),
    ("sulfone", "S(=O)(=O)"),
    ("halogen", "[F,Cl,Br,I]"),
    ("nitrile", "C#N"),
    ("nitro", "[NX3](=O)=O"),
    ("phosphate", "P(=O)(O)O"),
    ("thiol", "[SX2H]"),
    ("thioether", "[SX2]([#6])[#6]"),
    ("alkyne", "C#C"),
    ("alkene", "C=C"),
    ("lactone", "[O;R][C;R](=O)"),
    ("glycoside_like", "O[C;R]O"),
]
FG_PATTERNS = [(name, Chem.MolFromSmarts(smarts)) for name, smarts in FUNCTIONAL_GROUP_SMARTS]

ATOM_PROPERTY_TOKENS = ["aromatic_atom", "ring_atom", "chiral_atom", "hetero_atom"]
DESCRIPTOR_BINS = {
    "mol_weight": [200, 300, 400, 500, 650, 800, 1000],
    "logp": [-1, 0, 1, 2, 3, 5, 7],
    "tpsa": [20, 40, 60, 90, 120, 160, 220],
    "h_acceptors": [1, 2, 4, 6, 8, 10, 12],
    "h_donors": [0, 1, 2, 3, 5, 7, 9],
    "rotatable_bonds": [0, 1, 3, 5, 8, 12, 16],
    "rings": [0, 1, 2, 3, 4, 5, 7],
    "aromatic_rings": [0, 1, 2, 3, 4, 5, 7],
    "fraction_csp3": [0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90],
}


def set_seed(seed=42, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available() and hasattr(torch.backends, "cuda"):
            for name in ("enable_flash_sdp", "enable_mem_efficient_sdp"):
                fn = getattr(torch.backends.cuda, name, None)
                if fn is not None:
                    try:
                        fn(False)
                    except Exception:
                        pass
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:
                pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(False)
            except Exception:
                pass


def stable_hash_bucket(value, num_bins):
    if num_bins <= 1:
        return 0
    digest = hashlib.sha1(str(value).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % int(num_bins)


def murcko_scaffold_key(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return "invalid"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold if scaffold else "acyclic"


def environment_key(smiles, sequence, source="scaffold"):
    scaffold = murcko_scaffold_key(smiles)
    if source == "scaffold":
        return scaffold
    if source == "target":
        return sequence_hash(sequence)
    if source == "pair":
        return f"{scaffold}|{sequence_hash(sequence)}"
    return scaffold


def _one_hot(value, choices):
    out = [0.0] * len(choices)
    try:
        out[choices.index(value)] = 1.0
    except ValueError:
        pass
    return out


def atom_features(atom):
    feats = []
    feats += _one_hot(atom.GetAtomicNum(), COMMON_ATOMS)
    feats += _one_hot(min(atom.GetDegree(), 5), list(range(6)))
    feats += [float(atom.GetFormalCharge()) / 4.0]
    feats += [1.0 if atom.GetIsAromatic() else 0.0]
    feats += _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
    feats += _one_hot(min(atom.GetTotalNumHs(), 4), list(range(5)))
    feats += [1.0 if atom.IsInRing() else 0.0]
    feats += [
        1.0 if atom.HasProp("_ChiralityPossible") else 0.0,
        float(atom.GetMass()) / 200.0,
    ]
    return np.asarray(feats, dtype=np.float32)


ATOM_FDIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREOS = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
]


def bond_features(bond):
    feats = []
    feats += _one_hot(bond.GetBondType(), BOND_TYPES)
    feats += [
        1.0 if bond.GetIsConjugated() else 0.0,
        1.0 if bond.IsInRing() else 0.0,
    ]
    feats += _one_hot(bond.GetStereo(), BOND_STEREOS)
    return np.asarray(feats, dtype=np.float32)


BOND_FDIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_graph(smiles, max_nodes=128, max_edges=None):
    if max_edges is None:
        max_edges = max_nodes * 4
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        node_feats = np.zeros((max_nodes, ATOM_FDIM), dtype=np.float32)
        adj = np.zeros((max_nodes, max_nodes), dtype=np.float32)
        edge_index = np.zeros((max_edges, 2), dtype=np.int64)
        edge_attr = np.zeros((max_edges, BOND_FDIM), dtype=np.float32)
        edge_mask = np.zeros((max_edges,), dtype=np.bool_)
        mask = np.zeros((max_nodes,), dtype=np.bool_)
        return node_feats, adj, edge_index, edge_attr, edge_mask, mask

    num_atoms = min(mol.GetNumAtoms(), max_nodes)
    node_feats = np.zeros((max_nodes, ATOM_FDIM), dtype=np.float32)
    adj = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    edge_index = np.zeros((max_edges, 2), dtype=np.int64)
    edge_attr = np.zeros((max_edges, BOND_FDIM), dtype=np.float32)
    edge_mask = np.zeros((max_edges,), dtype=np.bool_)
    mask = np.zeros((max_nodes,), dtype=np.bool_)

    for idx in range(num_atoms):
        node_feats[idx] = atom_features(mol.GetAtomWithIdx(idx))
        mask[idx] = True

    edge_pos = 0
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i < max_nodes and j < max_nodes:
            adj[i, j] = 1.0
            adj[j, i] = 1.0
            feat = bond_features(bond)
            if edge_pos < max_edges:
                edge_index[edge_pos] = (i, j)
                edge_attr[edge_pos] = feat
                edge_mask[edge_pos] = True
                edge_pos += 1
            if edge_pos < max_edges:
                edge_index[edge_pos] = (j, i)
                edge_attr[edge_pos] = feat
                edge_mask[edge_pos] = True
                edge_pos += 1
    return node_feats, adj, edge_index, edge_attr, edge_mask, mask


def _bucketize(value, thresholds):
    for idx, threshold in enumerate(thresholds):
        if value <= threshold:
            return idx
    return len(thresholds)


def _descriptor_values(mol):
    return {
        "mol_weight": Descriptors.MolWt(mol),
        "logp": Crippen.MolLogP(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "h_acceptors": Lipinski.NumHAcceptors(mol),
        "h_donors": Lipinski.NumHDonors(mol),
        "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "fraction_csp3": rdMolDescriptors.CalcFractionCSP3(mol),
    }


def smiles_to_chemical_semantic_tokens(smiles, max_tokens=128, ecfp_bins=0):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.zeros((max_tokens,), dtype=np.int64), np.zeros((max_tokens,), dtype=np.bool_)

    tokens = []

    # Functional groups: SAR-relevant motifs without exposing the full graph path.
    for fg_idx, (_, patt) in enumerate(FG_PATTERNS, start=1):
        if patt is None:
            continue
        matches = mol.GetSubstructMatches(patt)
        tokens.extend([fg_idx] * min(len(matches), 4))

    atom_offset = 1 + len(FG_PATTERNS)
    for atom in mol.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        atom_token = atom_offset + (COMMON_ATOMS.index(atomic_num) if atomic_num in COMMON_ATOMS else len(COMMON_ATOMS))
        tokens.append(atom_token)
        prop_offset = atom_offset + len(COMMON_ATOMS) + 1
        if atom.GetIsAromatic():
            tokens.append(prop_offset + ATOM_PROPERTY_TOKENS.index("aromatic_atom"))
        if atom.IsInRing():
            tokens.append(prop_offset + ATOM_PROPERTY_TOKENS.index("ring_atom"))
        if atom.HasProp("_ChiralityPossible"):
            tokens.append(prop_offset + ATOM_PROPERTY_TOKENS.index("chiral_atom"))
        if atomic_num not in (1, 6):
            tokens.append(prop_offset + ATOM_PROPERTY_TOKENS.index("hetero_atom"))

    descriptor_offset = atom_offset + len(COMMON_ATOMS) + 1 + len(ATOM_PROPERTY_TOKENS)
    values = _descriptor_values(mol)
    for desc_idx, (name, thresholds) in enumerate(DESCRIPTOR_BINS.items()):
        bucket = _bucketize(values[name], thresholds)
        tokens.append(descriptor_offset + desc_idx * (len(thresholds) + 1) + bucket)

    if ecfp_bins and ecfp_bins > 0:
        ecfp_offset = descriptor_offset + sum(len(thresholds) + 1 for thresholds in DESCRIPTOR_BINS.values())
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=ecfp_bins)
        tokens.extend([ecfp_offset + bit for bit in fp.GetOnBits()])

    tokens = tokens[:max_tokens]
    padded = np.zeros((max_tokens,), dtype=np.int64)
    mask = np.zeros((max_tokens,), dtype=np.bool_)
    if tokens:
        padded[: len(tokens)] = np.asarray(tokens, dtype=np.int64)
        mask[: len(tokens)] = True
    return padded, mask


def chemical_semantic_vocab_size(ecfp_bins=0):
    descriptor_count = sum(len(thresholds) + 1 for thresholds in DESCRIPTOR_BINS.values())
    return 1 + len(FG_PATTERNS) + len(COMMON_ATOMS) + 1 + len(ATOM_PROPERTY_TOKENS) + descriptor_count + max(0, ecfp_bins)


def fragment_vocab_size(ecfp_bins=0):
    return chemical_semantic_vocab_size(ecfp_bins)


def sequence_hash(seq):
    return hashlib.sha1(str(seq).encode("utf-8")).hexdigest()


def fit_feature_dim(arr, out_dim):
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    fitted = np.zeros((out_dim,), dtype=np.float32)
    fitted[: min(out_dim, len(arr))] = arr[:out_dim]
    return fitted


def fit_token_dim(arr, out_dim):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    fitted = np.zeros((arr.shape[0], out_dim), dtype=np.float32)
    width = min(out_dim, arr.shape[1])
    if width > 0:
        fitted[:, :width] = arr[:, :width]
    return fitted


def compress_residue_tokens(residue_reps, max_tokens=128, out_dim=512):
    residue_reps = np.asarray(residue_reps, dtype=np.float32)
    tokens = np.zeros((max_tokens, out_dim), dtype=np.float32)
    mask = np.zeros((max_tokens,), dtype=np.bool_)
    if residue_reps.ndim != 2 or residue_reps.shape[0] == 0 or max_tokens <= 0:
        return tokens, mask

    seq_len = residue_reps.shape[0]
    if seq_len <= max_tokens:
        compressed = residue_reps
    else:
        bounds = np.linspace(0, seq_len, num=max_tokens + 1).astype(np.int64)
        chunks = []
        for i in range(max_tokens):
            start, end = int(bounds[i]), int(bounds[i + 1])
            end = max(end, start + 1)
            chunks.append(residue_reps[start:end].mean(axis=0))
        compressed = np.stack(chunks, axis=0)

    keep = min(max_tokens, compressed.shape[0])
    tokens[:keep] = fit_token_dim(compressed[:keep], out_dim)
    mask[:keep] = True
    return tokens, mask


class GINLayer(nn.Module):
    def __init__(self, dim, bond_dim=BOND_FDIM, dropout=0.1, aggregation="mean", edge_dropout=0.0):
        super().__init__()
        if aggregation not in {"mean", "sum"}:
            raise ValueError(f"Unsupported GIN aggregation: {aggregation}")
        self.aggregation = aggregation
        self.edge_dropout = min(max(float(edge_dropout), 0.0), 0.9)
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_encoder = nn.Sequential(
            nn.Linear(bond_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def _drop_edges(self, edge_mask):
        if not self.training or self.edge_dropout <= 0:
            return edge_mask
        keep_prob = 1.0 - self.edge_dropout
        keep = torch.rand(edge_mask.shape, device=edge_mask.device) < keep_prob
        return edge_mask & keep

    def forward(self, h, edge_index, edge_attr, edge_mask, mask):
        batch_size, num_nodes, dim = h.shape
        edge_mask = self._drop_edges(edge_mask.bool())
        src = edge_index[..., 0].clamp(min=0, max=num_nodes - 1)
        dst = edge_index[..., 1].clamp(min=0, max=num_nodes - 1)
        offsets = torch.arange(batch_size, device=h.device, dtype=torch.long).view(batch_size, 1) * num_nodes
        src_flat = (src + offsets).reshape(-1)
        dst_flat = (dst + offsets).reshape(-1)
        valid = edge_mask.reshape(-1)

        h_flat = h.reshape(batch_size * num_nodes, dim)
        edge_flat = edge_attr.reshape(-1, edge_attr.size(-1))
        msg = F.relu(h_flat[src_flat] + self.edge_encoder(edge_flat))
        msg = msg[valid]
        dst_valid = dst_flat[valid]

        neigh = h_flat.new_zeros(batch_size * num_nodes, dim)
        if msg.numel() > 0:
            neigh.index_add_(0, dst_valid, msg)
        if self.aggregation == "mean":
            deg = h_flat.new_zeros(batch_size * num_nodes, 1)
            if msg.numel() > 0:
                deg.index_add_(0, dst_valid, torch.ones((msg.size(0), 1), device=h.device, dtype=h.dtype))
            neigh = neigh / deg.clamp(min=1.0)
        neigh = neigh.view(batch_size, num_nodes, dim)

        out = (1.0 + self.eps) * h + neigh
        flat = out.reshape(-1, out.size(-1))
        flat = self.mlp(flat)
        out = flat.view_as(h)
        out = self.norm(out + h)
        return out * mask.unsqueeze(-1).float()


class GraphStructureEncoder(nn.Module):
    def __init__(
        self,
        atom_dim=ATOM_FDIM,
        hidden_dim=256,
        out_dim=256,
        num_layers=3,
        bond_dim=BOND_FDIM,
        dropout=0.1,
        aggregation="mean",
        edge_dropout=0.0,
        graph_pool="mean_max",
        jk_pool="concat",
    ):
        super().__init__()
        if graph_pool not in {"mean", "mean_max", "mean_max_attn"}:
            raise ValueError(f"Unsupported graph pooling: {graph_pool}")
        if jk_pool not in {"last", "concat"}:
            raise ValueError(f"Unsupported JK pooling: {jk_pool}")
        self.graph_pool = graph_pool
        self.jk_pool = jk_pool
        self.input_proj = nn.Linear(atom_dim, hidden_dim)
        self.layers = nn.ModuleList([
            GINLayer(
                hidden_dim,
                bond_dim=bond_dim,
                dropout=dropout,
                aggregation=aggregation,
                edge_dropout=edge_dropout,
            )
            for _ in range(num_layers)
        ])
        if graph_pool == "mean_max_attn":
            self.attn_score = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 1),
            )
        pool_dim = hidden_dim
        if graph_pool == "mean_max":
            pool_dim = hidden_dim * 2
        elif graph_pool == "mean_max_attn":
            pool_dim = hidden_dim * 3
        if jk_pool == "concat":
            pool_dim *= max(1, num_layers)
        self.out_proj = nn.Sequential(
            nn.Linear(pool_dim, out_dim),
            nn.ReLU(),
            nn.LayerNorm(out_dim),
        )

    def _pool(self, h, node_mask):
        mask_f = node_mask.unsqueeze(-1).float()
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (h * mask_f).sum(dim=1) / denom
        if self.graph_pool == "mean":
            pooled = mean_pool
        else:
            masked_h = h.masked_fill(~node_mask.unsqueeze(-1), -1e9)
            max_pool = masked_h.max(dim=1).values
            valid = node_mask.any(dim=1, keepdim=True)
            max_pool = torch.where(valid, max_pool, torch.zeros_like(max_pool))
            if self.graph_pool == "mean_max":
                pooled = torch.cat([mean_pool, max_pool], dim=-1)
            else:
                scores = self.attn_score(h).squeeze(-1).masked_fill(~node_mask, -1e9)
                attn = torch.softmax(scores, dim=1) * node_mask.float()
                attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-8)
                attn_pool = torch.bmm(attn.unsqueeze(1), h).squeeze(1)
                pooled = torch.cat([mean_pool, max_pool, attn_pool], dim=-1)
        return pooled

    def forward(self, node_feats, edge_index, edge_attr, edge_mask, node_mask):
        h = self.input_proj(node_feats)
        h = h * node_mask.unsqueeze(-1).float()
        pooled_states = []
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr, edge_mask, node_mask)
            pooled_states.append(self._pool(h, node_mask))
        if not pooled_states:
            pooled_states.append(self._pool(h, node_mask))
        pooled = pooled_states[-1] if self.jk_pool == "last" else torch.cat(pooled_states, dim=-1)
        return self.out_proj(pooled)


class EquivariantSetBlock(nn.Module):
    def __init__(self, dim, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.local_update = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.context_update = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x, mask):
        mask_f = mask.unsqueeze(-1).float()
        local = self.local_update(x) * mask_f
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        context = local.sum(dim=1, keepdim=True) / denom
        delta = self.context_update(torch.cat([local, context.expand_as(local)], dim=-1))
        return (x + delta) * mask_f


class ChemicalSemanticSetEncoder(nn.Module):
    """
    DeepSets-style encoder.

    Every token is updated by shared functions plus symmetric set context, so the
    token states are permutation equivariant and the final pooled representation
    is permutation invariant.
    """

    def __init__(self, vocab_size, emb_dim=128, hidden_dim=256, out_dim=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.emb_dim = emb_dim
        self.out_dim = out_dim
        self.token_dropout = 0.0
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.blocks = nn.ModuleList([
            EquivariantSetBlock(emb_dim, hidden_dim=hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.attn_score = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Linear(emb_dim, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(emb_dim * 3, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(out_dim),
        )

    def forward(self, tokens, mask, return_tokens=False):
        token_dropout = min(max(float(getattr(self, "token_dropout", 0.0)), 0.0), 0.9)
        if self.training and token_dropout > 0:
            keep = torch.rand(mask.shape, device=mask.device) >= token_dropout
            dropped_mask = mask & keep
            has_token = dropped_mask.any(dim=1, keepdim=True)
            mask = torch.where(has_token, dropped_mask, mask)
        mask_f = mask.unsqueeze(-1).float()
        x = self.embedding(tokens) * mask_f
        for block in self.blocks:
            x = block(x, mask)

        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (x * mask_f).sum(dim=1) / denom

        masked_x = x.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pool = masked_x.max(dim=1).values
        valid = mask.any(dim=1, keepdim=True)
        max_pool = torch.where(valid, max_pool, torch.zeros_like(max_pool))

        scores = self.attn_score(x).squeeze(-1).masked_fill(~mask, -1e9)
        attn = torch.softmax(scores, dim=1) * mask.float()
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-8)
        attn_pool = torch.bmm(attn.unsqueeze(1), x).squeeze(1)

        pooled = self.out_proj(torch.cat([mean_pool, max_pool, attn_pool], dim=-1))
        if return_tokens:
            return pooled, x
        return pooled


class ProteinTokenAdapter(nn.Module):
    def __init__(
        self,
        input_dim=512,
        hidden_dim=256,
        max_tokens=128,
        num_layers=1,
        num_heads=4,
        dropout=0.2,
    ):
        super().__init__()
        self.max_tokens = max(1, int(max_tokens))
        self.num_layers = max(0, int(num_layers))
        self.pooled_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.position = nn.Parameter(torch.zeros(1, self.max_tokens, hidden_dim))
        nn.init.normal_(self.position, mean=0.0, std=0.02)

        if self.num_layers > 0:
            heads = max(1, min(int(num_heads), hidden_dim))
            while hidden_dim % heads != 0 and heads > 1:
                heads -= 1
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=self.num_layers)
        else:
            self.encoder = None

        self.attn_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, pooled_features, token_features=None, token_mask=None):
        pooled = self.pooled_proj(pooled_features.float())
        if token_features is None or token_mask is None:
            return pooled, None

        token_mask = token_mask.bool()
        if token_features.size(1) == 0 or not token_mask.any():
            return pooled, None

        token_features = token_features.float()
        length = min(token_features.size(1), self.max_tokens)
        token_features = token_features[:, :length]
        token_mask = token_mask[:, :length]
        x = self.token_proj(token_features)
        x = x + self.position[:, :length, :]
        x = x * token_mask.unsqueeze(-1).float()

        if self.encoder is not None:
            x = self.encoder(x, src_key_padding_mask=~token_mask)
            x = x * token_mask.unsqueeze(-1).float()

        scores = self.attn_score(x).squeeze(-1).masked_fill(~token_mask, -1e9)
        attn = torch.softmax(scores, dim=1) * token_mask.float()
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-8)
        token_repr = torch.bmm(attn.unsqueeze(1), x).squeeze(1)
        return self.out_proj(torch.cat([pooled, token_repr], dim=-1)), attn


def _interaction_features(mol_repr, target_repr):
    return torch.cat(
        [mol_repr, target_repr, mol_repr * target_repr, torch.abs(mol_repr - target_repr)],
        dim=-1,
    )


class GradientReverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def gradient_reverse(x, lambd=1.0):
    return GradientReverseFunction.apply(x, lambd)


STRUCTPROTECT_ABLATION_MODES = ("full", "no_semantic", "no_topology", "no_env")


class DecoupledDTINet(nn.Module):
    def __init__(
        self,
        target_dim=512,
        fragment_vocab=512,
        env_classes=16,
        env_grl_lambda=1.0,
        graph_dim=256,
        set_dim=256,
        target_hidden=256,
        hidden_dim=512,
        dropout=0.2,
        gin_layers=3,
        gin_aggregation="mean",
        edge_dropout=0.0,
        graph_pool="mean_max",
        jk_pool="concat",
        set_layers=2,
        max_protein_tokens=128,
        protein_layers=1,
        protein_heads=4,
        semantic_condition_init=0.2,
        semantic_condition_max=0.5,
        structure_residual_init=0.25,
        structure_residual_max=0.5,
        shared_residual_init=0.25,
        shared_residual_max=0.5,
        fusion_semantic_floor=0.20,
        fusion_structure_floor=0.35,
        fusion_shared_floor=0.10,
        fusion_semantic_init=0.25,
        fusion_structure_init=0.50,
        fusion_shared_init=0.25,
    ):
        super().__init__()
        pair_dim = max(64, hidden_dim // 2)
        self.branch_dropout = 0.0
        self.env_classes = max(1, int(env_classes))
        self.env_grl_lambda = float(env_grl_lambda)
        self.semantic_condition_max = min(max(float(semantic_condition_max), 1e-3), 1.0)
        semantic_condition_init = min(
            max(float(semantic_condition_init), 1e-4),
            self.semantic_condition_max - 1e-4,
        )
        semantic_condition_ratio = semantic_condition_init / self.semantic_condition_max
        self.semantic_condition_logit = nn.Parameter(
            torch.tensor(
                math.log(semantic_condition_ratio / (1.0 - semantic_condition_ratio)),
                dtype=torch.float32,
            )
        )
        fusion_floors = torch.tensor(
            [fusion_semantic_floor, fusion_structure_floor, fusion_shared_floor],
            dtype=torch.float32,
        )
        fusion_init = torch.tensor(
            [fusion_semantic_init, fusion_structure_init, fusion_shared_init],
            dtype=torch.float32,
        )
        self.register_buffer("fusion_weight_floors", fusion_floors)
        self.fusion_weight_logits = nn.Parameter(
            self._init_floor_weight_logits(fusion_init, fusion_floors)
        )

        self.structure_encoder = GraphStructureEncoder(
            atom_dim=ATOM_FDIM,
            hidden_dim=graph_dim,
            out_dim=graph_dim,
            num_layers=gin_layers,
            bond_dim=BOND_FDIM,
            dropout=dropout,
            aggregation=gin_aggregation,
            edge_dropout=edge_dropout,
            graph_pool=graph_pool,
            jk_pool=jk_pool,
        )
        self.semantic_encoder = ChemicalSemanticSetEncoder(
            fragment_vocab,
            out_dim=set_dim,
            num_layers=set_layers,
            dropout=dropout,
        )
        self.target_encoder = ProteinTokenAdapter(
            input_dim=target_dim,
            hidden_dim=target_hidden,
            max_tokens=max_protein_tokens,
            num_layers=protein_layers,
            num_heads=protein_heads,
            dropout=dropout,
        )
        self.target_to_structure = nn.Sequential(
            nn.Linear(target_hidden, graph_dim),
            nn.GELU(),
            nn.LayerNorm(graph_dim),
        )
        self.target_to_semantic = nn.Sequential(
            nn.Linear(target_hidden, set_dim),
            nn.GELU(),
            nn.LayerNorm(set_dim),
        )
        semantic_token_dim = self.semantic_encoder.emb_dim
        self.target_semantic_query = nn.Sequential(
            nn.Linear(target_hidden, semantic_token_dim),
            nn.GELU(),
            nn.LayerNorm(semantic_token_dim),
        )
        self.target_conditioned_semantic = nn.Sequential(
            nn.Linear(set_dim + semantic_token_dim, set_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(set_dim),
        )
        self.structure_pair = nn.Sequential(
            nn.Linear(graph_dim * 4, pair_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(pair_dim),
        )
        self.semantic_pair = nn.Sequential(
            nn.Linear(set_dim * 4, pair_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(pair_dim),
        )
        self.structure_head = nn.Linear(pair_dim, 2)
        self.semantic_head = nn.Linear(pair_dim, 2)
        env_hidden = max(64, pair_dim // 2)
        self.structure_env_head = nn.Sequential(
            nn.Linear(graph_dim, env_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(env_hidden, self.env_classes),
        )
        self.semantic_env_head = nn.Sequential(
            nn.Linear(set_dim, env_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(env_hidden, self.env_classes),
        )

        fusion_dim = pair_dim * 2 + target_hidden
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(32, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(32, hidden_dim // 2), 2),
        )

    @staticmethod
    def _init_capped_logit(init_value, max_value):
        max_value = float(max_value)
        if max_value <= 0:
            return 0.0, torch.tensor(0.0, dtype=torch.float32)
        init_value = float(init_value)
        if init_value <= 0:
            raise ValueError("residual init must be positive when residual max is positive")
        eps = min(1e-5, max_value * 0.5)
        init_value = min(max(init_value, eps), max_value - eps)
        ratio = init_value / max_value
        logit = math.log(ratio / (1.0 - ratio))
        return max_value, torch.tensor(logit, dtype=torch.float32)

    @staticmethod
    def _init_floor_weight_logits(init_values, floors):
        floors = floors.float()
        init_values = init_values.float()
        floor_sum = float(floors.sum().item())
        if floor_sum >= 1.0:
            raise ValueError("fusion floors must sum to less than 1")
        init_values = init_values / init_values.sum().clamp(min=1e-8)
        if torch.any(init_values + 1e-6 < floors):
            raise ValueError("fusion initial weights must be no smaller than floors")
        residual = (init_values - floors) / max(1e-8, 1.0 - floor_sum)
        residual = residual.clamp(min=1e-6)
        residual = residual / residual.sum().clamp(min=1e-8)
        return torch.log(residual)
