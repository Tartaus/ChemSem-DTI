"""Published paired readouts with explicit training-only reference selection.

The manuscript recipe uses centered projection, equal branch scales and no
additional cross-view fusion. Other modes load the corresponding control states.
"""
from contextlib import contextmanager
import math
import torch
from torch import nn
from . import anchored_interaction as anchored
from . import anchor_data as anchors
CONDITIONS = ('raw_control', 'additive_control', 'centered', 'retained')
FUSION_MODES = ('baseline', 'separable_control', 'joint_bilinear')
BRANCH_MODES = ('dual_equal', 'structure_dominant', 'structure_only')
BRANCH_SCALES = {'dual_equal': (1., 1.), 'structure_dominant': (1., .25), 'structure_only': (1., 0.)}
def build_references(dataset, *, reference_seed, count=4):
    """Explicit reference seed, independent of the optimizer/training seed."""
    if type(reference_seed) is not int or reference_seed < 0:
        raise ValueError('nonnegative explicit reference seed required')
    bank, spec, metadata = anchors.build_anchors(dataset, reference_seed, count)
    metadata = dict(metadata, reference_seed=reference_seed,
                    reference_seed_independent_of_training_seed=True)
    return bank, spec, metadata


class CrossViewReadout(nn.Module):
    """Low-rank cross-view pair-feature readout with matched separable control."""
    def __init__(self, hidden_dim, rank):
        super().__init__()
        if type(rank) is not int or not 1 <= rank <= hidden_dim:
            raise ValueError('fusion rank must be an integer in [1, hidden_dim]')
        self.structure_norm = nn.LayerNorm(2 * hidden_dim, elementwise_affine=False)
        self.semantic_norm = nn.LayerNorm(3 * hidden_dim, elementwise_affine=False)
        self.structure_project = nn.Linear(2 * hidden_dim, rank, bias=False)
        self.semantic_project = nn.Linear(3 * hidden_dim, rank, bias=False)
        self.output = nn.Linear(rank, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def hidden(self, structure_features, semantic_features, mode):
        u = self.structure_project(self.structure_norm(structure_features))
        v = self.semantic_project(self.semantic_norm(semantic_features))
        if mode == 'joint_bilinear':
            return u * v
        if mode == 'separable_control':
            return .5 * (u + v)
        raise ValueError('an active fusion mode is required')


class CalibratedRetainedInteractionResidual(anchored.AnchoredInteractionResidual):
    def __init__(self, *args, condition='retained', fusion_mode='baseline',
                 fusion_rank=16, branch_mode='structure_dominant',
                 retention_init=0.25, **kwargs):
        if condition not in CONDITIONS:
            raise ValueError('unknown condition')
        if fusion_mode not in FUSION_MODES:
            raise ValueError('unknown fusion mode')
        if branch_mode not in BRANCH_MODES:
            raise ValueError('unknown branch mode')
        if not math.isfinite(retention_init) or not 0 < retention_init < 1:
            raise ValueError('retention initialization must be strictly between zero and one')
        if condition in ('raw_control', 'additive_control') and fusion_mode != 'baseline':
            raise ValueError('non-baseline fusion requires centered or retained condition')
        base_condition = 'centered' if condition == 'retained' else condition
        super().__init__(*args, condition=base_condition, **kwargs)
        hidden_dim = self.structure_head[1].out_features
        self.condition = condition
        self.fusion_mode = fusion_mode
        self.fusion_rank = fusion_rank
        self.branch_mode = branch_mode
        self.retention_init = float(retention_init)
        self.structure_scale, self.semantic_scale = BRANCH_SCALES[branch_mode]
        # Preserve backbone initialization and RNG state.
        with torch.random.fork_rng(devices=[]):
            self.fusion = CrossViewReadout(hidden_dim, fusion_rank)
            self.background_retention_logit = nn.Parameter(
                torch.tensor(math.log(retention_init / (1.0 - retention_init)), dtype=torch.float32),
                requires_grad=(condition == 'retained'))
        if fusion_mode == 'baseline':
            self.fusion.requires_grad_(False)
        if branch_mode == 'structure_only':
            self.semantic.requires_grad_(False)
            self.protein_semantic.requires_grad_(False)
            self.semantic_retrieval.requires_grad_(False)
            self.semantic_head.requires_grad_(False)
        self._fixed_evaluation = False
        self._evaluation_fingerprint = None
        self._reference_cache = None

    def _fingerprint(self):
        return tuple((name, tensor._version, str(tensor.device), tensor.dtype, tuple(tensor.shape))
                     for name, tensor in list(self.named_parameters()) + list(self.named_buffers()))

    @contextmanager
    def fixed_evaluation_cache(self):
        """Cache reference encodings within one no-grad evaluation of unchanged weights."""
        if self.training or torch.is_grad_enabled() or self._fixed_evaluation:
            raise RuntimeError('a fresh eval/no-grad scope is required')
        self._fixed_evaluation = True
        self._evaluation_fingerprint = self._fingerprint()
        self._reference_cache = None
        try:
            yield self
        finally:
            self._fixed_evaluation = False
            self._evaluation_fingerprint = None
            self._reference_cache = None

    def _fusion_hidden(self, sf, mf):
        return self.fusion.hidden(sf, mf, self.fusion_mode)

    def _fusion_score(self, sf, mf):
        return self.output_scale * self.fusion.output(self._fusion_hidden(sf, mf)).squeeze(-1)

    def _references(self, device):
        if self._fixed_evaluation:
            if self.training or torch.is_grad_enabled() or self._fingerprint() != self._evaluation_fingerprint:
                raise RuntimeError('weights, buffers or execution mode changed inside fixed evaluation')
            if self._reference_cache is not None:
                return self._reference_cache
        devices = [device.index] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            ref = self.encode({key: getattr(self, 'anchor_' + key)
                               for key in anchors.DRUG_KEYS + anchors.PROTEIN_KEYS})
        ra, rs, rp, rt, ram, rsm, rpm = ref
        k = self.anchor_count
        di = torch.arange(k, device=device).repeat_interleave(k)
        pi = torch.arange(k, device=device).repeat(k)
        f, g = self.pair(ra[di], rs[di], rp[pi], rt[pi], ram[di], rsm[di], rpm[pi])
        fusion_mean = (self._fusion_hidden(f, g).mean(0)
                       if self.fusion_mode != 'baseline' else None)
        joint_hidden_mean = (
            self.hidden(self.structure_head, f).mean(0),
            self.hidden(self.semantic_head, g).mean(0),
            fusion_mean,
        )
        result = ref, joint_hidden_mean
        if self._fixed_evaluation:
            self._reference_cache = result
        return result

    def forward(self, batch, margins, base_logits=None, enabled=True):
        if self.condition in ('raw_control', 'additive_control'):
            if self._fixed_evaluation and self._fingerprint() != self._evaluation_fingerprint:
                raise RuntimeError('weights changed inside fixed evaluation')
            logits, evidence = super().forward(batch, margins, base_logits, enabled)
            am = batch['node_mask'].bool()
            pm = batch['target_token_mask'].bool()
            sm = batch['semantic_mask'].bool()
            present = (am.any(1) | sm.any(1)) & pm.any(1)
            sd = evidence['structure_delta'] * self.structure_scale
            md = evidence['semantic_delta'] * self.semantic_scale
            delta = (sd + md + self.intercept).masked_fill(~present, 0)
            if not enabled:
                delta, sd, md = delta * 0, sd * 0, md * 0
            logits = evidence['base_logits'] + torch.stack((-.5 * delta, .5 * delta), 1)
            zeros = torch.zeros_like(delta)
            return logits, dict(
                evidence,
                delta=delta,
                structure_delta=sd,
                semantic_delta=md,
                fusion_delta=zeros,
                structure_centered_delta=sd,
                semantic_centered_delta=md,
                fusion_centered_delta=zeros,
                structure_background_delta=zeros,
                semantic_background_delta=zeros,
                fusion_background_delta=zeros,
                background_retention=delta.new_ones(()) if self.condition == 'raw_control' else delta.new_zeros(()),
            )

        expected = self.base_logits(margins)
        base = expected if base_logits is None else base_logits.detach()
        if (base.shape != expected.shape or not torch.isfinite(base).all()
                or not torch.allclose(base, expected, atol=2e-6, rtol=2e-6)):
            raise ValueError('fixed equal-expert baseline required')
        a, s, p, t, am, sm, pm = self.encode(batch)
        n = len(base)
        if len(a) != n:
            raise ValueError('batch length differs')
        sf, mf = self.pair(a, s, p, t, am, sm, pm)
        direct_s, mask_s = self.direct_head(self.structure_head, sf)
        direct_m, mask_m = self.direct_head(self.semantic_head, mf)
        active_fusion = self.fusion_mode != 'baseline'
        direct_f = self._fusion_score(sf, mf) if active_fusion else direct_s.new_zeros(n)

        ref, joint_hidden = self._references(a.device)
        ra, rs, rp, rt, ram, rsm, rpm = ref
        rows_s, rows_m, rows_f = [], [], []
        cols_s, cols_m, cols_f = [], [], []
        for j in range(self.anchor_count):
            def expand(value):
                return value[j:j + 1].expand(n, *value.shape[1:])
            f_row, g_row = self.pair(a, s, expand(rp), expand(rt), am, sm, expand(rpm))
            rows_s.append(self.background_head(self.structure_head, f_row, mask_s))
            rows_m.append(self.background_head(self.semantic_head, g_row, mask_m))
            if active_fusion:
                rows_f.append(self._fusion_score(f_row, g_row))
            f_col, g_col = self.pair(expand(ra), expand(rs), p, t, expand(ram), expand(rsm), pm)
            cols_s.append(self.background_head(self.structure_head, f_col, mask_s))
            cols_m.append(self.background_head(self.semantic_head, g_col, mask_m))
            if active_fusion:
                cols_f.append(self._fusion_score(f_col, g_col))

        joint_s = self.output_scale * self.structure_head[4](joint_hidden[0] * mask_s).squeeze(-1)
        joint_m = self.output_scale * self.semantic_head[4](joint_hidden[1] * mask_m).squeeze(-1)
        background_s = torch.stack(rows_s, 1).mean(1) + torch.stack(cols_s, 1).mean(1) - joint_s
        background_m = torch.stack(rows_m, 1).mean(1) + torch.stack(cols_m, 1).mean(1) - joint_m
        if active_fusion:
            joint_f = self.output_scale * self.fusion.output(joint_hidden[2]).squeeze(-1)
            background_f = torch.stack(rows_f, 1).mean(1) + torch.stack(cols_f, 1).mean(1) - joint_f
        else:
            background_f = direct_s.new_zeros(n)

        centered_s = (direct_s - background_s) * self.structure_scale
        centered_m = (direct_m - background_m) * self.semantic_scale
        centered_f = direct_f - background_f if active_fusion else direct_s.new_zeros(n)
        background_s = background_s * self.structure_scale
        background_m = background_m * self.semantic_scale
        coefficient = (self.background_retention_logit.sigmoid()
                       if self.condition == 'retained' else direct_s.new_zeros(()))

        structure_valid = am.any(1) & pm.any(1)
        semantic_valid = sm.any(1) & pm.any(1)
        fusion_valid = structure_valid & semantic_valid
        present = (am.any(1) | sm.any(1)) & pm.any(1)

        sd = (centered_s + coefficient * background_s).masked_fill(~structure_valid, 0)
        md = (centered_m + coefficient * background_m).masked_fill(~semantic_valid, 0)
        fd = ((centered_f + coefficient * background_f).masked_fill(~fusion_valid, 0)
              if active_fusion else direct_s.new_zeros(n))
        delta = (sd + md + fd + self.intercept).masked_fill(~present, 0)

        centered_s = centered_s.masked_fill(~structure_valid, 0)
        centered_m = centered_m.masked_fill(~semantic_valid, 0)
        centered_f = centered_f.masked_fill(~fusion_valid, 0)
        background_s = background_s.masked_fill(~structure_valid, 0)
        background_m = background_m.masked_fill(~semantic_valid, 0)
        background_f = background_f.masked_fill(~fusion_valid, 0)

        if not enabled:
            delta, sd, md, fd = (v * 0 for v in (delta, sd, md, fd))
            centered_s, centered_m, centered_f = (v * 0 for v in (centered_s, centered_m, centered_f))
            background_s, background_m, background_f = (v * 0 for v in (background_s, background_m, background_f))

        return base + torch.stack((-.5 * delta, .5 * delta), 1), {
            'base_logits': base,
            'delta': delta,
            'structure_delta': sd,
            'semantic_delta': md,
            'fusion_delta': fd,
            'structure_centered_delta': centered_s,
            'semantic_centered_delta': centered_m,
            'fusion_centered_delta': centered_f,
            'structure_background_delta': background_s,
            'semantic_background_delta': background_m,
            'fusion_background_delta': background_f,
            'background_retention': coefficient,
        }


def residual_diagnostics(evidence):
    """Descriptive diagnostics of branch cancellation and background retention."""
    structure = evidence['structure_delta'].detach().float()
    semantic = evidence['semantic_delta'].detach().float()
    fusion = evidence.get('fusion_delta', torch.zeros_like(structure)).detach().float()
    scale = structure.abs().mean() + semantic.abs().mean() + fusion.abs().mean()
    combined_pair = structure + semantic + fusion
    cancellation = 1.0 - combined_pair.abs().mean() / scale.clamp(min=1e-12)
    centered_s, centered_m = structure - structure.mean(), semantic - semantic.mean()
    denominator = (centered_s.square().sum() * centered_m.square().sum()).sqrt()
    correlation = float((centered_s * centered_m).sum() / denominator) if denominator > 1e-12 else None
    result = dict(
        structure_semantic_correlation=correlation,
        cancellation_ratio=float(cancellation.clamp(0.0, 1.0)) if scale > 1e-12 else 0.0,
        opposite_sign_fraction=float((structure * semantic < 0).float().mean()),
        total_delta_abs_mean=float(evidence['delta'].detach().abs().mean()),
        structure_delta_abs_mean=float(structure.abs().mean()),
        semantic_delta_abs_mean=float(semantic.abs().mean()),
        fusion_delta_abs_mean=float(fusion.abs().mean()),
    )
    if 'background_retention' in evidence:
        result['background_retention'] = float(evidence['background_retention'].detach())
    return result


class JointFusionResidual(anchored.AnchoredInteractionResidual):
    def __init__(self, *args, fusion_mode='joint_bilinear', fusion_rank=16,
                 condition='centered', **kwargs):
        if condition != 'centered' or fusion_mode not in FUSION_MODES:
            raise ValueError('only centered, declared fusion modes are supported')
        super().__init__(*args, condition=condition, **kwargs)
        hidden_dim = self.structure_head[1].out_features
        self.fusion_mode = fusion_mode
        self.fusion_rank = fusion_rank
        # Added parameters must not change initialization or RNG of the shared
        # backbone in paired runs. Modules are constructed on CPU here.
        with torch.random.fork_rng(devices=[]):
            self.fusion = CrossViewReadout(hidden_dim, fusion_rank)
        if fusion_mode == 'baseline':
            self.fusion.requires_grad_(False)

    def _fusion_hidden(self, sf, mf):
        return self.fusion.hidden(sf, mf, self.fusion_mode)

    def _fusion_score(self, sf, mf):
        return self.output_scale * self.fusion.output(self._fusion_hidden(sf, mf)).squeeze(-1)

    def forward(self, batch, margins, base_logits=None, enabled=True):
        if self.fusion_mode == 'baseline':
            logits, evidence = super().forward(batch, margins, base_logits, enabled)
            return logits, dict(evidence, fusion_delta=torch.zeros_like(evidence['delta']))

        expected = self.base_logits(margins)
        base = expected if base_logits is None else base_logits.detach()
        if (base.shape != expected.shape or not torch.isfinite(base).all()
                or not torch.allclose(base, expected, atol=2e-6, rtol=2e-6)):
            raise ValueError('fixed equal-expert baseline required')
        a, s, p, t, am, sm, pm = self.encode(batch)
        n = len(base)
        if len(a) != n:
            raise ValueError('batch length differs')
        sf, mf = self.pair(a, s, p, t, am, sm, pm)
        sd, structure_mask = self.direct_head(self.structure_head, sf)
        md, semantic_mask = self.direct_head(self.semantic_head, mf)
        fd = self._fusion_score(sf, mf)

        devices = [a.device.index] if a.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            ref = self.encode({key: getattr(self, 'anchor_' + key)
                               for key in anchors.DRUG_KEYS + anchors.PROTEIN_KEYS})
        ra, rs, rp, rt, ram, rsm, rpm = ref
        rows, cols = [[], [], []], [[], [], []]
        for j in range(self.anchor_count):
            def expand(value):
                return value[j:j+1].expand(n, *value.shape[1:])
            for destination, features in (
                    (rows, (a, s, expand(rp), expand(rt), am, sm, expand(rpm))),
                    (cols, (expand(ra), expand(rs), p, t, expand(ram), expand(rsm), pm))):
                f, g = self.pair(*features)
                destination[0].append(self.background_head(self.structure_head, f, structure_mask))
                destination[1].append(self.background_head(self.semantic_head, g, semantic_mask))
                destination[2].append(self._fusion_score(f, g))

        k = self.anchor_count
        di = torch.arange(k, device=a.device).repeat_interleave(k)
        pi = torch.arange(k, device=a.device).repeat(k)
        f, g = self.pair(ra[di], rs[di], rp[pi], rt[pi], ram[di], rsm[di], rpm[pi])
        joint = []
        for head, feature, mask in ((self.structure_head, f, structure_mask),
                                    (self.semantic_head, g, semantic_mask)):
            # A linear readout commutes with the mean; no [N,K*K,H] expansion.
            hidden_mean = self.hidden(head, feature).mean(0)
            joint.append(self.output_scale * head[4](hidden_mean * mask).squeeze(-1))
        joint.append(self.output_scale * self.fusion.output(self._fusion_hidden(f, g).mean(0)).squeeze(-1))
        projected = [direct - torch.stack(row, 1).mean(1) - torch.stack(col, 1).mean(1) + mean
                     for direct, row, col, mean in zip((sd, md, fd), rows, cols, joint)]
        structure_valid = am.any(1) & pm.any(1)
        semantic_valid = sm.any(1) & pm.any(1)
        sd = projected[0].masked_fill(~structure_valid, 0)
        md = projected[1].masked_fill(~semantic_valid, 0)
        # A missing view must never create a spurious cross-view correction.
        fd = projected[2].masked_fill(~(structure_valid & semantic_valid), 0)
        present = (am.any(1) | sm.any(1)) & pm.any(1)
        delta = (sd + md + fd + self.intercept).masked_fill(~present, 0)
        if not enabled:
            delta, sd, md, fd = (value * 0 for value in (delta, sd, md, fd))
        return base + torch.stack((-.5 * delta, .5 * delta), 1), dict(
            base_logits=base, delta=delta, structure_delta=sd,
            semantic_delta=md, fusion_delta=fd)


class NoExpertInteraction(JointFusionResidual):
    def forward(self,batch,margins=None,base_logits=None,enabled=True):
        if any(key in batch for key in ('expert_logits','base_logits','expert_margins')):
            raise ValueError('Expert evidence is forbidden in standalone inputs')
        for value in (margins,base_logits):
            if value is not None and (value.requires_grad or torch.count_nonzero(value).item()!=0):
                raise ValueError('Standalone adapter accepts only internally neutral logits')
        neutral=torch.zeros((len(batch['node_mask']),2),device=batch['node_mask'].device)
        logits,evidence=super().forward(batch,neutral,base_logits=neutral,enabled=enabled)
        if torch.count_nonzero(evidence['base_logits']).item()!=0:raise AssertionError('Unexpected expert base')
        return logits,evidence
