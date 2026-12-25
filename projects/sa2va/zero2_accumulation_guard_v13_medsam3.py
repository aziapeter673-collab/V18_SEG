"""Detect and repair one known ZeRO-2 CPU-offload accumulation defect per run.

Old public DeepSpeed sources copy accumulated gradients to CPU only on the
first micro-step. Intermediate micro-step gradients can then be discarded.
The upstream corrected implementation copies them after every micro-step.

We accept the complete known method AST, demonstrate the failure with tiny CPU
tensors, change only that final copy placement, and verify it against sums.
No installed framework file, model parameter, optimizer state or LR is edited.
The corrected method is bound only to this run's optimizer instance.

References:
https://github.com/deepspeedai/DeepSpeed/blob/v0.16.9/deepspeed/runtime/zero/stage_1_and_2.py
https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/zero/stage_1_and_2.py
"""
import ast
import copy
import hashlib
from importlib import metadata
import inspect
import json
import textwrap
from types import MethodType, SimpleNamespace

import torch


REVISION = 'zero2_cpu_accum_v1'
METHOD = 'async_accumulate_grad_in_cpu_via_gpu'
# Complete method AST, identical in the checked public tags v0.15.4, v0.16.0,
# v0.16.4, v0.16.9, v0.17.0, v0.17.1, v0.17.2 and v0.18.0. Empty Python 3.12
# type_params fields are excluded so Linux Python 3.11 gets the same identity.
LEGACY_AST = '4c844311f09430f94f5f936e45319df986be103174f164f1ad2186e0d5b2135e'
PATTERNS = dict(hh_middle=[0., 0., 1., 0., 0., 1., 0., 0.],
                middle_only=[0., 1., 0., 0., 0., 0., 1., 0.],
                every_micro=[1., 2., 3., 4., 4., 3., 2., 1.],
                cancellation=[1., -1., 2., -2., 2., -2., 1., -1.])


def _canonical(node):
    if isinstance(node, ast.AST):
        return {'node': type(node).__name__, **{key: _canonical(value) for key, value in ast.iter_fields(node)
                                               if key not in ('type_params', 'type_comment')}}
    if isinstance(node, list):
        return [_canonical(value) for value in node]
    return node


def _digest(node):
    return hashlib.sha256(json.dumps(_canonical(node), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _call_is(node, name):
    return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and
            isinstance(node.value.func, ast.Name) and node.value.func.id == name and
            not node.value.args and not node.value.keywords)


def _micro_if(node):
    return (isinstance(node, ast.If) and ast.unparse(node.test) == 'self.micro_step_id > 0' and
            len(node.body) == 1 and _call_is(node.body[0], 'accumulate_gradients'))


def probe_method(function):
    """Execute only the small installed method on isolated CPU tensors.

    Actual model/optimizer memory is never supplied. Both FP32 and BF16 CPU
    arithmetic are tested, including a sparse-HH middle-only stress pattern. Recorded values are gradients at optimizer boundaries.
    """
    results = {}
    for dtype in (torch.float32, torch.bfloat16):
        for name, values in PATTERNS.items():
            parameter = torch.nn.Parameter(torch.zeros(2, dtype=dtype, device='cpu'))
            state = SimpleNamespace(grad_position={0: [0, 0, 0, 2]},
                temp_grad_buffer_for_gpu_offload=torch.zeros(2, dtype=dtype, device='cpu'),
                fp16_master_weights_and_gradients=False, low_precision_master_weights_and_grads=False,
                device='cpu', cpu_offload_pin_memory=False, accumulated_grads_in_cpu={}, micro_step_id=0,
                get_param_id=lambda p: 0, get_param_gradient_attribute=lambda p: p.grad,
                _offload_gradient_safety_enabled=False, _record_offload_copy=lambda: None)
            boundary = []
            for index, value in enumerate(values):
                state.micro_step_id = index % 4
                parameter.grad = torch.full_like(parameter, value)
                function(state, parameter)
                if index % 4 == 3:
                    boundary.append(float(parameter.grad[0]))
            results[str(dtype).removeprefix('torch.') + '/' + name] = boundary
    return results


def expected_probe():
    return {dtype + '/' + name: [sum(values[:4]), sum(values[4:])]
            for dtype in ('float32', 'bfloat16') for name, values in PATTERNS.items()}


def analyze_method(method):
    function = getattr(method, '__func__', method)
    if not inspect.isfunction(function) or function.__closure__ is not None:
        raise RuntimeError('Unrecognized ZeRO offload method wrapper; no repair applied')
    source = textwrap.dedent(inspect.getsource(function))
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise RuntimeError('Expected one inspectable ZeRO CPU-offload method')
    node = tree.body[0]
    digest = _digest(node)
    good_tail = any(_micro_if(statement) and not statement.orelse and index + 1 < len(node.body) and
                    _call_is(node.body[index + 1], 'copy_gradients_to_cpu')
                    for index, statement in enumerate(node.body))
    if digest != LEGACY_AST and not good_tail:
        raise RuntimeError('Unknown ZeRO CPU-offload implementation; no repair applied. source_ast_sha256=' + digest)
    before = probe_method(function)
    report = dict(revision=REVISION, source_ast_sha256=digest,
        source_file=inspect.getsourcefile(function), before_cpu_probe=before, expected_cpu_probe=expected_probe())
    if digest == LEGACY_AST:
        # This assertion additionally documents the single intended source edit.
        last = node.body[-1]
        if not (_micro_if(last) and len(last.orelse) == 1 and _call_is(last.orelse[0], 'copy_gradients_to_cpu')):
            raise RuntimeError('Known ZeRO AST has unexpected accumulation tail')
        if before == expected_probe():
            raise RuntimeError('Legacy method did not reproduce its known defect; no repair applied')
        patched = copy.deepcopy(node)
        last = patched.body[-1]
        cpu_copy = last.orelse.pop()
        patched.body.append(cpu_copy)
        code = ast.fix_missing_locations(ast.Module(body=[patched], type_ignores=[]))
        namespace = dict(function.__globals__)
        exec(compile(code, '<RJ_FLL_v13_medsam3_verified_zero2_accumulation>', 'exec'), namespace)
        corrected = namespace[node.name]
        after = probe_method(corrected)
        if after != expected_probe():
            raise RuntimeError('Corrected ZeRO accumulation failed its CPU proof; no repair applied')
        report.update(status='LEGACY_DEFECT_REPRODUCED', proposed_fix_cpu_probe=after,
                      corrected_ast_sha256=_digest(patched))
        return report, corrected
    # Do not rewrite already-correct upstream versions. The real eight-step
    # branch-update audit still has to pass before formal training is allowed.
    if good_tail and before == expected_probe():
        report.update(status='UPSTREAM_ACCUMULATION_CORRECT', proposed_fix_cpu_probe=before)
        return report, None
    raise RuntimeError('Unknown ZeRO CPU-offload implementation; no repair applied. '
                       'source_ast_sha256=' + digest + '; cpu_probe=' + json.dumps(before))


def ensure_optimizer_accumulation(optimizer):
    existing = getattr(optimizer, '_rjfll_v13_medsam3_accumulation_guard', None)
    if existing is not None:
        return existing
    if not getattr(optimizer, 'cpu_offload', False) or int(getattr(optimizer, 'gradient_accumulation_steps', 1)) <= 1:
        return dict(revision=REVISION, status='NOT_APPLICABLE', applied=False)
    if not getattr(optimizer, 'partition_gradients', False):
        raise RuntimeError('This v13_medsam3 repair is checked for ZeRO stage 2 only')
    if getattr(optimizer, 'fp16_master_weights_and_gradients', False):
        raise RuntimeError('The v13_medsam3 BF16 recipe expects FP32 master weights')
    report, corrected = analyze_method(getattr(optimizer, METHOD))
    try:
        report['deepspeed_version'] = metadata.version('deepspeed')
    except metadata.PackageNotFoundError:
        report['deepspeed_version'] = 'not_installed_in_cpu_test'
    if corrected is not None:
        setattr(optimizer, METHOD, MethodType(corrected, optimizer))
        report.update(status='LEGACY_ACCUMULATION_REPAIRED', applied=True)
    else:
        report['applied'] = False
    report.update(scope='this optimizer instance only',
        gradient_accumulation_steps=int(optimizer.gradient_accumulation_steps),
        framework_files_changed=False, model_or_optimizer_state_mutated_by_guard=False)
    optimizer._rjfll_v13_medsam3_accumulation_guard = report
    print('V13_MEDSAM3_ZERO2_ACCUMULATION_GUARD=' + json.dumps(report), flush=True)
    return report


def diagnose_installed():
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
    report, corrected = analyze_method(getattr(DeepSpeedZeroOptimizer, METHOD))
    report['deepspeed_version'] = metadata.version('deepspeed')
    report['runtime_repair_available'] = corrected is not None
    print('V13_MEDSAM3_INSTALLED_ZERO2_DIAG=' + json.dumps(report), flush=True)
    return report
