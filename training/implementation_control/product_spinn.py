"""Timing boundaries from the matched Product and SPINN full-step benchmark."""
import gc
import hashlib
import json
import time
from readout import phase

def case(method, dataset, root, steps):
    backend, repeat = "new", "warm"
    import numpy as np
    import torch
    import full_step as m

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    case_root = root / method / backend
    m.cuda_runtime.CACHE = case_root / 'kernel_cache'
    case_root.mkdir(parents=True, exist_ok=True)
    m.microbenchmark(np.load(dataset / 'train.npz'), 0)
    gc.collect()
    torch.cuda.empty_cache()
    out = case_root / repeat
    out.mkdir(exist_ok=True)
    phases = {}
    start = time.perf_counter()
    with phase(phases, 'data_setup_including_sampling', torch.cuda.synchronize):
        data = np.load(dataset / 'train.npz')
        meta = json.loads((dataset / 'dataset.json').read_text(encoding='utf-8'))
        meta['kind'] = 'real'
        batches = m.Batches(data, steps, 0)
        model = m.make_model(method, 0, data)
        runner = m.FullStep(model, batches, method,
                            'fused' if method == 'product' else 'cartesian')
    train_start = time.perf_counter()
    snapshots = []
    with phase(phases, 'capture_including_warmup', torch.cuda.synchronize):
        runner.capture()
    with phase(phases, 'remaining_updates', torch.cuda.synchronize):
        for step in range(4, steps):
            runner.graph.replay()
            norm = runner.norm
            if (step + 1) % 250 == 0:
                torch.cuda.synchronize()
                if not torch.isfinite(runner.loss).item() or not torch.isfinite(norm).item():
                    raise RuntimeError('nonfinite state')
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                snapshots.append((step + 1, time.perf_counter() - train_start, state))
    assert runner.step.item() == steps
    with phase(phases, 'save_final_checkpoint', torch.cuda.synchronize):
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / 'final.pt')
    with phase(phases, 'predict_calibrate_score', torch.cuda.synchronize):
        metrics, pred, gain, offset = m.score(model, method, dataset, data, meta)
    with phase(phases, 'save_compressed_predictions', torch.cuda.synchronize):
        np.savez_compressed(out / 'predictions.npz', held_prediction=pred.astype('f4'),
                            gain=gain, offset=offset)
    elapsed = time.perf_counter() - start
    # Retrospective checkpoint evaluation after timing the complete fit and output.
    # Readout uses only observed values. Held labels first enter the metric.
    from readout import postfit
    held = np.load(dataset / 'held.npz')
    times = torch.as_tensor(np.r_[data['times'], held['times']], device='cuda')
    observed = data['values'].astype('f8')
    truth = held['values'].astype('f8')
    scale = float(data['normalization_scale'])
    norm_y = np.linalg.norm(truth)
    curve = []
    for step, train_s, state in snapshots:
        model.load_state_dict(state)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        values = m.predict(model, method, batches.coords, times)
        o, h = values[:len(observed)].astype(float), values[len(observed):].astype(float)
        g, b = postfit(o, observed, 'pixel_affine')
        predicted = (h * g + b) * scale
        readout_s = time.perf_counter() - tic
        l2 = float(100 * np.linalg.norm(predicted / scale - truth) / norm_y)
        curve.append(dict(step=step, train_s=train_s, prediction_calibration_seconds=readout_s,
                          train_and_readout_seconds=train_s + readout_s,
                          setup_train_and_readout_seconds=phases['data_setup_including_sampling'] +
                          train_s + readout_s, whole_held_relative_L2_percent=l2))
    np.testing.assert_allclose(curve[-1]['whole_held_relative_L2_percent'],
                               metrics['whole_held']['relative_L2_percent'], atol=1e-5)
    m.write(out / 'accuracy_time.json', curve)
    targets = {str(k): next((x for x in curve if x['whole_held_relative_L2_percent'] <= k),
                            None) for k in (6, 7, 8, 10)}
    # Verify every index/value in all 8,000 batches outside the timing window.
    digest = hashlib.sha256()
    for array in batches.stream:
        digest.update(memoryview(array.cpu().numpy()).cast('B'))
    result = dict(method=method, backend=backend, repeat=repeat, steps=steps,
                  stream_sha256=digest.hexdigest(), stages_seconds=phases,
                  training_capture_and_updates_seconds=phases['capture_including_warmup'] +
                  phases['remaining_updates'], pipeline_seconds=elapsed,
                  metrics=metrics, targets=targets, torch_version=torch.__version__, device=torch.cuda.get_device_name(),
                  product_kernel_compile_s=None)
    m.write(out / 'timing.json', result)
    print(json.dumps(result), flush=True)
    del runner.graph, runner, model, batches, data
    gc.collect()
    torch.cuda.empty_cache()
