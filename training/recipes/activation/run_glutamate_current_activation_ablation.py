"""256-product activation confirmation using the article's frozen 8000-step recipe.

Eleven full-method fits are read-only references. Fixed Cauchy and fixed-scale
tanh add 22 fits. No held targets enter training or static readout estimation.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import csv
import hashlib
import json
import msvcrt
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
PARENT = Path('D:/planD/results/glutamate_simulation_real_schedule_20261101')
REAL = Path('D:/planD/results/glutamate_physical_recovery_20261101')
ROOT = Path('D:/planD/results/glutamate_submission_validation_20261102/activation_ablation')
CODE = ROOT/'code'
VARIANTS = ['fixed_cauchy', 'fixed_scale_tanh']


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(p)


def freeze(p, value):
    if Path(p).exists():
        assert read(p) == value, f'Frozen object changed: {p}'
    else:
        write(p, value)


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT/'preparation_passed.json').exists():
        for p, h in read(ROOT/'source_hashes.json').items():
            assert sha(p) == h, p
        for p, h in read(ROOT/'input_hashes.json').items():
            assert sha(p) == h, p
        return read(ROOT/'tasks.json')
    CODE.mkdir(exist_ok=True)
    for source in (PARENT/'code').iterdir():
        if source.is_file():
            shutil.copy2(source, CODE/source.name)
    p = CODE/'physical_recovery_data.py'; text = p.read_text(encoding='utf-8')
    old = f"ROOT=Path('{PARENT.as_posix()}')"; assert text.count(old) == 1
    p.write_text(text.replace(old, f"ROOT=Path('{ROOT.as_posix()}')"), encoding='utf-8')
    shutil.copytree(PARENT/'kernel_cache', ROOT/'kernel_cache', dirs_exist_ok=True)
    original_tasks = [t for t in read(PARENT/'tasks.json') if t['method'] == 'product' and t['condition'] == 'clean']
    original_tasks += [t for t in read(REAL/'tasks.json') if t['method'] == 'product' and t['kind'] == 'real' and t['condition'] == 'gap30_mid']
    assert len(original_tasks) == 11
    tasks, references, inputs = [], [], {}
    for original in original_tasks:
        source_root = PARENT if original['kind'] == 'simulation' else REAL
        run = source_root/'runs'/original['id']; r = read(run/'run.json'); score = read(run/'evaluation.json')
        assert r['status'] == 'completed' and r['step'] == 8000 and r['neural_parameters'] == 4097
        assert sha(run/'final.pt') == r['checkpoint_sha256']
        logs = [json.loads(x) for x in (run/'history.jsonl').read_text().splitlines()]
        assert len(logs) == 32 and logs[-1]['step'] == 8000 and all(x['pde_weight'] == 1e-4 for x in logs)
        folder = Path(original['dataset']); meta = read(folder/'dataset.json')
        assert len(meta['observation_frames']) == 12
        assert not set(meta['observation_frames']) & set(meta['held_frames'])
        for p in [run/'run.json', run/'evaluation.json', run/'final.pt', run/'step00000.pt', run/'sampling_audit.json',
                  run/'predictions.npz', run/'history.jsonl', folder/'train.npz', folder/'held.npz', folder/'dataset.json']:
            inputs[str(p)] = sha(p)
        references.append(dict(task=original, variant='trainable_cauchy', source=str(run), evaluation=score,
            checkpoint_sha256=sha(run/'final.pt'), initialization_sha256=sha(run/'step00000.pt')))
        for variant in VARIANTS:
            task = dict(original, variant=variant, reference_directory=str(run))
            task['id'] = f"{original['kind']}/{original['movie']}/{original['condition']}/{variant}/seed{original['seed']}"
            tasks.append(task)
    protocol = read(PARENT/'protocol.json')
    protocol.update(version='current256-activation-confirmation', full_method_reused=11, new_tasks=22,
        variants={'trainable_cauchy': 4097, 'fixed_cauchy': 1793, 'fixed_scale_tanh': 1793},
        units=256, shared_centres='current observation-intensity-guided centres from permitted observations',
        shared_initial_parameters=['w', 'b', 'beta', 'beta0'],
        shape={'lambda1': 0., 'lambda2': .09, 'd': .3, 'tanh': 'tanh(z/0.3)'},
        pde_positive=True, held_checkpoint_selection=False, efficiency_comparison=False,
        implementation='fixed variants use closed per-axis coordinate derivatives and PyTorch parameter gradients with CUDA Graph',
        attribution='fixed Cauchy versus tanh isolates activation shape; trainable versus fixed also changes parameter count')
    freeze(ROOT/'protocol.json', protocol); freeze(ROOT/'tasks.json', tasks)
    freeze(ROOT/'references.json', references); freeze(ROOT/'input_hashes.json', inputs)
    hashes = {str(p): sha(p) for p in CODE.iterdir() if p.is_file()}
    hashes.update({p: h for p, h in read(PARENT/'source_hashes.json').items() if not Path(p).is_relative_to(PARENT/'code')})
    hashes[str(Path(__file__).resolve())] = sha(__file__)
    freeze(ROOT/'source_hashes.json', hashes)
    write(ROOT/'preparation_passed.json', dict(passed=True, new_fits=22, reused=11, old_results_read_only=True))
    return tasks


def configure(variant):
    import torch
    import physical_recovery_train as trainer
    import glutamate_product_axis_evaluation as axes
    from glutamate_lightweight_product import LightweightProduct
    from glutamate_synthetic_graphs import ProductGraph
    original_axis = axes.axis_factors

    def factory(method, seed, data, initialise=True):
        m = LightweightProduct(256, seed)
        if initialise:
            m.initialize_observed_centres(*[torch.from_numpy(data[k]) for k in ['coords', 'times', 'values']], seed)
        for name in ['l1', 'l2', 'd']:
            value = getattr(m, name).detach().clone()
            delattr(m, name); m.register_buffer(name, value)
        m.variant = 'E' if variant == 'fixed_scale_tanh' else 'A'
        assert sum(p.numel() for p in m.parameters()) == 1793
        return m

    def axis(model, raw, number, derivative=0):
        if model.variant != 'E':
            return original_axis(model, raw, number, derivative)
        scale = model.space_scale if number < 2 else 1.
        shift = .5 if number < 2 and model.center_space else 0.
        w = model.w[:, number]
        z = ((raw-shift)*scale)[:, None]*w+model.b[:, number]
        value = torch.tanh(z/.3)
        if derivative == 0:
            return value
        first = (1-value.square())/.3
        if derivative == 1:
            return value, first*w*scale
        second = -2*value*(1-value.square())/.3**2
        return value, second*w.square()*scale**2

    trainer.model_for = factory
    trainer.FusedProductGraph = ProductGraph
    trainer.COUNTS['product'] = 1793
    axes.axis_factors = axis
    return trainer, axes


def check(variant):
    import numpy as np
    import torch
    trainer, axes = configure(variant)
    from glutamate_init_activation_model import ablation_operator, tensor_sha
    task = read(ROOT/'tasks.json')[0]; d = np.load(Path(task['dataset'])/'train.npz')
    model = trainer.model_for('product', task['seed'], d).double()
    ref = torch.load(Path(task['reference_directory'])/'step00000.pt', map_location='cpu', weights_only=False)['model']
    # Compare the original float state before conversion to double.
    actual = trainer.model_for('product', task['seed'], d)
    for name in ['w', 'b', 'beta', 'beta0']:
        assert torch.equal(actual.state_dict()[name], ref[name]), name
    q = torch.tensor(np.random.default_rng(21).uniform(.05, .95, (13, 3)), dtype=torch.double, requires_grad=True)
    value = model(q)
    g = torch.autograd.grad(value.sum(), q, create_graph=True)[0]
    xx = torch.autograd.grad(g[:, 0].sum(), q, create_graph=True, retain_graph=True)[0][:, 0:1]
    yy = torch.autograd.grad(g[:, 1].sum(), q, create_graph=True, retain_graph=True)[0][:, 1:2]
    auto = g[:, 2:3]-.016*(xx+yy)
    closed, _ = ablation_operator(model, q, {'diffusion': .016})
    torch.testing.assert_close(closed, auto, rtol=1e-9, atol=1e-10)
    params = tuple(model.parameters())
    ga = torch.autograd.grad((auto.square()+value.square()).mean(), params, retain_graph=True, allow_unused=True)
    gc = torch.autograd.grad((closed.square()+model(q).square()).mean(), params, allow_unused=True)
    errors = []
    for p, a, c in zip(params, ga, gc):
        a = torch.zeros_like(p) if a is None else a; c = torch.zeros_like(p) if c is None else c
        torch.testing.assert_close(a, c, rtol=1e-8, atol=1e-9); errors.append(float((a-c).abs().max()))
    axis_errors = []
    for number in range(3):
        raw = q[:, number].detach().clone().requires_grad_(True)
        v, dv = axes.axis_factors(model, raw, number, 1)
        _, ddv = axes.axis_factors(model, raw, number, 2)
        for j in [0, 51, 255]:
            one = torch.autograd.grad(v[:, j].sum(), raw, create_graph=True, retain_graph=True)[0]
            two = torch.autograd.grad(one.sum(), raw, retain_graph=True)[0]
            torch.testing.assert_close(one, dv[:, j], rtol=1e-9, atol=1e-10)
            torch.testing.assert_close(two, ddv[:, j], rtol=1e-9, atol=1e-10)
            axis_errors.append(float((two-ddv[:, j]).abs().max()))
    result = dict(passed=True, variant=variant, parameters=1793, shared_initial_parameters_exact=True,
        residual_max_error=float((closed-auto).detach().abs().max()), parameter_gradient_max_error=max(errors),
        axis_second_derivative_max_error=max(axis_errors),
        initial_common_hashes={k: tensor_sha(getattr(actual, k)) for k in ['w', 'b', 'beta', 'beta0']})
    write(ROOT/'checks'/f'{variant}.json', result)


def evaluate(task, trainer):
    import numpy as np
    import torch
    from run_glutamate_AE2_pure_with_postprocessing import postfit
    from probe_glutamate_residual_modes import metrics
    out = ROOT/'runs'/task['id']; record = read(out/'run.json')
    if record['status'] == 'completed':
        assert sha(out/'evaluation.json') == record['evaluation_sha256']; return
    assert record['status'] == 'trained' and not record['held_labels_opened_in_fit']
    folder = Path(task['dataset']); d = np.load(folder/'train.npz'); meta = read(folder/'dataset.json')
    # Verify shared initialization and the actual sampling stream, rather than seed labels only.
    initial = read(out/'initialization.json')['state_hashes']
    from glutamate_init_activation_model import tensor_sha
    reference = Path(task['reference_directory'])
    state = torch.load(reference/'step00000.pt', map_location='cpu', weights_only=False)['model']
    assert all(initial[k] == tensor_sha(state[k]) for k in ['w', 'b', 'beta', 'beta0'])
    assert read(out/'sampling_audit.json') == read(reference/'sampling_audit.json')
    write(out/'pairing_audit.json', dict(passed=True, common_initial_parameters_exact=True, training_samples_exact=True,
        reference=str(reference), held_labels_used_in_fit=False))
    model = trainer.model_for('product', task['seed'], d, initialise=False).cuda().eval()
    model.load_state_dict(torch.load(out/'final.pt', map_location='cpu', weights_only=False)['model'])
    coords = torch.as_tensor(d['coords'], device='cuda'); observed_times = torch.as_tensor(d['times'], device='cuda')
    op = trainer.prediction(model, 'product', coords, observed_times).astype(float)
    # Fit readout before opening the held-target file.
    gain, offset = postfit(op, d['values'].astype(float), 'pixel_affine') if task['kind'] == 'real' else (np.ones(len(coords)), np.zeros(len(coords)))
    assert sha(folder/'held.npz') == meta['held_sha256']
    held = np.load(folder/'held.npz'); hp = trainer.prediction(model, 'product', coords, torch.as_tensor(held['times'], device='cuda')).astype(float)
    scale = float(d['normalization_scale']); truth = held['values'].astype(float)*scale
    prediction = (hp*gain+offset)*scale
    score = dict(task, status='completed', neural_parameters=1793, variant=task['variant'],
        final=metrics(prediction, truth), raw_final=metrics(hp*scale, truth),
        observed_only_readout=True, checkpoint_selection='final_8000',
        calibration_coefficients=2*len(coords) if task['kind'] == 'real' else 0,
        training_s=record['training_s'], gap=None)
    gap = np.asarray(meta['gap_held_mask'], dtype=bool)
    if gap.any():
        score['gap'] = metrics(prediction[gap], truth[gap])
    np.savez_compressed(out/'predictions.npz', held_prediction=prediction.astype('float32'),
        latent_held_prediction=(hp*scale).astype('float32'), observed_latent_prediction=(op*scale).astype('float32'),
        gain=gain, offset=offset, observed_frames=d['frames'], held_frames=held['frames'])
    write(out/'evaluation.json', score)
    record.update(status='completed', evaluation_sha256=sha(out/'evaluation.json'), prediction_sha256=sha(out/'predictions.npz'))
    write(out/'run.json', record)


def report(tasks):
    import numpy as np
    rows = []
    for ref in read(ROOT/'references.json'):
        score = ref['evaluation']; rows.append(dict(variant='trainable_cauchy', kind=score['kind'], movie=score['movie'],
            seed=score['seed'], parameters=4097, rmse=score['final']['rmse'],
            relative_L2_percent=score['final']['relative_L2_percent'], correlation=score['final']['correlation'],
            gap_L2_percent=(score.get('gap') or {}).get('relative_L2_percent'), reused=True))
    for task in tasks:
        path = ROOT/'runs'/task['id']/'evaluation.json'
        if not path.exists():
            continue
        score = read(path); rows.append(dict(variant=task['variant'], kind=task['kind'], movie=task['movie'],
            seed=task['seed'], parameters=1793, rmse=score['final']['rmse'],
            relative_L2_percent=score['final']['relative_L2_percent'], correlation=score['final']['correlation'],
            gap_L2_percent=(score.get('gap') or {}).get('relative_L2_percent'), reused=False))
    write(ROOT/'records.json', rows)
    with (ROOT/'per_seed_metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summaries = []
    for movie in ['diffusion_gaussian', 'local_AE_2', 'local_H_3']:
        for variant in ['trainable_cauchy']+VARIANTS:
            group = [r for r in rows if r['movie'] == movie and r['variant'] == variant]
            if group:
                item = dict(movie=movie, variant=variant, n=len(group), parameters=group[0]['parameters'])
                for metric in ['rmse', 'relative_L2_percent', 'correlation', 'gap_L2_percent']:
                    values = [r[metric] for r in group if r[metric] is not None]
                    item[metric] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)) if len(values)>1 else 0.) if values else None
                summaries.append(item)
    write(ROOT/'summary.json', summaries)
    if len(rows) == 33:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
        for ax, movie in zip(axs, ['diffusion_gaussian', 'local_AE_2', 'local_H_3']):
            arrays = [[r['relative_L2_percent'] for r in rows if r['movie'] == movie and r['variant'] == variant] for variant in ['trainable_cauchy']+VARIANTS]
            ax.boxplot(arrays, labels=['Trainable\nCauchy', 'Fixed\nCauchy', 'Fixed-scale\ntanh'], showfliers=True)
            for i, values in enumerate(arrays):
                ax.scatter(np.full(len(values), i+1), values, s=16, color='#008b9c', alpha=.7)
            ax.set_title(movie.replace('local_', '')); ax.set_ylabel('Held Relative L2 (%)'); ax.set_yscale('log')
        fig.savefig(ROOT/'activation_confirmation.png', dpi=220); fig.savefig(ROOT/'activation_confirmation.pdf'); plt.close(fig)
    return len(rows)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--worker'); p.add_argument('--check', choices=VARIANTS)
    p.add_argument('--resume', action='store_true'); p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    if args.worker or args.check:
        sys.path[:0] = [str(CODE), str(HERE), str(HERE.parent)]
        for path, expected in read(ROOT/'source_hashes.json').items():
            assert sha(path) == expected, path
        if args.check:
            check(args.check); return
        task = next(t for t in read(ROOT/'tasks.json') if t['id'] == args.worker)
        trainer, _ = configure(task['variant']); trainer.fit(task); evaluate(task, trainer); return
    tasks = prepare()
    if args.prepare_only:
        print(json.dumps({'new_tasks': len(tasks), 'reused': 11}), flush=True); return
    with (ROOT/'training.lock').open('a+b') as lock:
        lock.write(b'0'); lock.flush(); lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        logs = ROOT/'logs'; logs.mkdir(exist_ok=True)
        for variant in VARIANTS:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--check', variant], check=True)
        failures = read(ROOT/'failure_history.json') if (ROOT/'failure_history.json').exists() else []
        for i, task in enumerate(tasks):
            path = ROOT/'runs'/task['id']/'run.json'
            if path.exists() and read(path)['status'] == 'completed':
                continue
            write(ROOT/'orchestrator_status.json', dict(phase='training', index=i, new_expected=22, task=task['id'],
                pid=os.getpid(), updated_unix=time.time()))
            logpath = logs/(task['id'].replace('/', '__')+'.log')
            with logpath.open('a', encoding='utf-8') as log:
                code = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', task['id']],
                    stdout=log, stderr=subprocess.STDOUT, cwd=HERE.parents[1]).returncode
            if code:
                failures.append(dict(task=task['id'], exitcode=code, unix=time.time(), log=str(logpath)))
                write(ROOT/'failure_history.json', failures)
                write(ROOT/'orchestrator_status.json', dict(phase='failed', task=task['id'], log=str(logpath)))
                raise RuntimeError(f'Worker failed; retained log: {logpath}')
        count = report(tasks)
        write(ROOT/'orchestrator_status.json', dict(phase='review_ready' if count == 33 else 'partial',
            records=count, reused=11, new_completed=count-11, failures=len(failures), updated_unix=time.time()))
        print(json.dumps(read(ROOT/'orchestrator_status.json')), flush=True)


if __name__ == '__main__':
    main()
