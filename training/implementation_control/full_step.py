"""S11 full-step training kernels and matched-batch generation for AE2."""
import json
import math
import time
import numpy as np
import torch
from torch.func import jvp
from glutamate_lightweight_product import LightweightProduct
from glutamate_spinn import SPINNField
from glutamate_product_axis_evaluation import FixedAxes, axis_factors, full_observed_predictions
from glutamate_synthetic_axis_graphs import SPGraph
from product_cauchy_fused import FusedProductGraph, fused_losses
import product_cauchy_cuda_runtime as cuda_runtime

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def make_model(method, seed, data):
    if method == 'product':
        model = LightweightProduct(256, seed)
        model.initialize_observed_centres(*[torch.from_numpy(data[k]) for k in ['coords', 'times', 'values']], seed)
        expected = 4097
    else:
        model = SPINNField(seed, width=64, rank=64, layers=4)
        expected = 51072
    assert sum(p.numel() for p in model.parameters()) == expected
    return model.cuda()


class Batches:
    """Shared point selections, with PDE points drawn from masked axis blocks."""
    def __init__(self, data, steps, seed, axis_count=16, ndata=4096, npde=2048):
        self.coords = torch.as_tensor(data['coords'], device='cuda')
        self.times = torch.as_tensor(data['times'], device='cuda')
        self.values = torch.as_tensor(data['values'], device='cuda')
        self.axes = FixedAxes(self.coords, self.times)
        self.diffusion = 116 * float(data['time_span_s']) / float(data['length_um'])**2
        self.steps, self.axis_count = steps, axis_count
        self.ndata, self.npde = ndata, npde
        x, xi = np.unique(data['coords'][:, 0], return_inverse=True)
        y, yi = np.unique(data['coords'][:, 1], return_inverse=True)
        grid = np.full((len(x), len(y)), -1, dtype=np.int32)
        valid = data['collocation_ids'].astype(int)
        grid[xi[valid], yi[valid]] = valid
        self.grid = torch.as_tensor(grid, device='cuda')
        valid_x, valid_y = np.unique(xi[valid]), np.unique(yi[valid])
        rng = np.random.default_rng(71000 + seed)
        observed_pixels = rng.integers(len(xi), size=(steps, ndata), dtype=np.int32)
        observed_frames = rng.integers(len(self.times), size=(steps, ndata), dtype=np.int32)
        xids = np.empty((steps, axis_count), dtype=np.int32)
        yids = np.empty_like(xids)
        times = rng.uniform(0, 1, (steps, axis_count)).astype('f4')
        selected = np.empty((steps, npde), dtype=np.int32)
        counts = []
        for step in range(steps):
            for attempt in range(100):
                xx = rng.choice(valid_x, axis_count, replace=False)
                yy = rng.choice(valid_y, axis_count, replace=False)
                spatial = grid[xx[:, None], yy].reshape(-1)
                allowed = np.flatnonzero(np.repeat(spatial >= 0, axis_count))
                if len(allowed):
                    break
            else:
                raise RuntimeError('Unable to draw a valid Cartesian block')
            xids[step], yids[step] = xx, yy
            selected[step] = rng.choice(allowed, npde, replace=len(allowed) < npde)
            counts.append(len(allowed))
        self.stream = [torch.as_tensor(a, device='cuda') for a in [observed_pixels, observed_frames, xids, yids, times, selected]]
        self.valid_candidates_mean = float(np.mean(counts))
        width = max(len(x), len(y), len(self.times))
        self.data_axes = torch.stack([torch.cat([a, a[:1].expand(width-len(a))])[:, None]
                                     for a in [self.axes.x, self.axes.y, self.times]])

    def sample(self, step):
        pixels, frames, ix, iy, times, selected = [a.index_select(0, step)[0] for a in self.stream]
        spatial_ids = self.grid[ix[:, None], iy].reshape(-1)
        return pixels, frames, ix, iy, times, selected, spatial_ids

    def paired(self, step):
        pixels, frames, ix, iy, times, selected, spatial = self.sample(step)
        ids = spatial[selected // self.axis_count]
        tq = times[selected % self.axis_count]
        return pixels, frames, ids, tq, torch.cat([self.coords[ids], tq[:, None]], 1)


def cartesian_losses(model, batches, sample, method):
    pixels, frames, ix, iy, times, selected, _ = sample
    if method == 'product':
        full_x = axis_factors(model, batches.axes.x, 0)
        full_y = axis_factors(model, batches.axes.y, 1)
        observed_t = axis_factors(model, batches.times, 2)
        spatial = full_x[batches.axes.x_index[pixels]] * full_y[batches.axes.y_index[pixels]]
        all_frames = (spatial * model.beta) @ observed_t.T + model.beta0
        x, xx = axis_factors(model, batches.axes.x[ix], 0, 2)
        y, yy = axis_factors(model, batches.axes.y[iy], 1, 2)
        t, dt = axis_factors(model, times, 2, 1)
        beta = model.beta
    else:
        packed = model.packed_layers()
        values = model.apply_axes(batches.data_axes, packed)
        spatial = values[0][batches.axes.x_index[pixels]] * values[1][batches.axes.y_index[pixels]]
        all_frames = spatial @ values[2][:len(batches.times)].T
        raw = torch.stack([batches.axes.x[ix], batches.axes.y[iy], times])[:, :, None]
        function = lambda q: model.apply_axes(q, packed)
        first = lambda q: jvp(function, (q,), (torch.ones_like(q),))
        (value, derivative), (_, second) = jvp(first, (raw,), (torch.ones_like(raw),))
        x, y, t = value
        xx, yy, dt = second[0], second[1], derivative[2]
        beta = 1.
    rows = torch.arange(len(pixels), device=pixels.device)
    predicted = all_frames[rows, frames]
    data_loss = (predicted - batches.values[frames, pixels]).square().mean()
    spatial = (x[:, None] * y).flatten(0, 1)
    laplacian = (xx[:, None] * y + x[:, None] * yy).flatten(0, 1)
    block = (spatial * beta) @ dt.T - batches.diffusion * (laplacian * beta) @ t.T
    pde_loss = block.reshape(-1)[selected].square().mean()
    return data_loss, pde_loss


class FullStep:
    """Capture sampled loss, backward, clipping, cosine LR and Adam together."""
    def __init__(self, model, batches, method, backend='cartesian', schedule_steps=8000):
        self.model, self.batches, self.method, self.backend = model, batches, method, backend
        self.step = torch.zeros(1, device='cuda', dtype=torch.long)
        self.lr = torch.tensor(.02, device='cuda')
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, fused=True, capturable=True)
        self.schedule_steps = schedule_steps

    def update(self):
        self.lr.copy_((.01 * (1 + torch.cos(self.step.float() * math.pi / self.schedule_steps))).squeeze())
        self.optimizer.zero_grad(set_to_none=True)
        if self.backend == 'fused':
            pixels, frames, ids, times, _ = self.batches.paired(self.step)
            self.data_loss, self.pde_loss = fused_losses(self.model, self.batches.axes, self.batches.values,
                pixels.long(), frames.long(), ids.long(), times, self.batches.diffusion)
        else:
            self.data_loss, self.pde_loss = cartesian_losses(self.model, self.batches, self.batches.sample(self.step), self.method)
        self.loss = self.data_loss + 1e-4 * self.pde_loss
        self.loss.backward()
        self.norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., foreach=True)
        self.optimizer.step()
        self.step.add_(1)
        return self.loss

    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.update()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.update()
        torch.cuda.synchronize()


def microbenchmark(data, seed):
    batches = Batches(data, 80, seed)
    rows = {}
    for method in ['product', 'spinn']:
        for backend in ['legacy_split', 'cartesian'] + (['fused'] if method == 'product' else []):
            model = make_model(method, seed, data)
            if backend == 'legacy_split':
                cls = FusedProductGraph if method == 'product' else SPGraph
                kwargs = {'axes': batches.axes} if method == 'product' else {}
                runner = cls(model, batches.coords, batches.times, batches.values, batches.diffusion, **kwargs)
                optimizer = torch.optim.Adam(model.parameters(), lr=.02)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8000)
                step_ids=[torch.tensor([i],device='cuda') for i in range(80)]
                def update(index):
                    step = step_ids[index]
                    pixels, frames, ids, times, q = batches.paired(step)
                    runner.set_data(pixels, (frames.float()+.25)/len(batches.times), 1e-4)
                    if method == 'product':
                        runner.set_indices(ids, times)
                    else:
                        runner.set_pde(q)
                    runner.replay()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                    scheduler.step()
                for i in range(8):
                    update(i)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for i in range(8, 72):
                    update(i)
                torch.cuda.synchronize()
                milliseconds = 1000*(time.perf_counter()-start)/64
                del runner.graph
            else:
                runner = FullStep(model, batches, method, backend)
                runner.capture()
                for _ in range(4):
                    runner.graph.replay()
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(64):
                    runner.graph.replay()
                torch.cuda.synchronize()
                milliseconds = 1000*(time.perf_counter()-start)/64
                del runner.graph
            rows[f'{method}/{backend}'] = milliseconds
            print(f'Profile {method}/{backend}: {milliseconds:.4f} ms/update', flush=True)
    return rows


@torch.no_grad()
def predict(model, method, coords, times):
    axes = FixedAxes(coords, times)
    if method == 'product':
        return full_observed_predictions(model, axes).cpu().numpy()
    factors = [net(model.feature(axis[:, None], i)) for i,(net,axis) in enumerate(zip(model.axes,[axes.x,axes.y,times]))]
    return (factors[2] @ (factors[0][axes.x_index]*factors[1][axes.y_index]).T).cpu().numpy()


def score(model, method, folder, data, meta):
    # Holdout intensities are opened only after the final checkpoint is saved.
    held = np.load(folder/'held.npz')
    coords = torch.as_tensor(data['coords'], device='cuda')
    times = torch.as_tensor(np.r_[data['times'], held['times']], device='cuda')
    array = predict(model, method, coords, times).astype(float)
    observed, predicted = array[:len(data['times'])], array[len(data['times']):]
    if meta['kind'] == 'real':
        target = data['values'].astype(float)
        mean_p, mean_y = observed.mean(0), target.mean(0)
        a11, a12, a22 = (observed**2).mean(0)+.001, mean_p, 1.01
        rhs1 = (observed*target).mean(0)+.001
        gain = ((rhs1*a22-a12*mean_y)/(a11*a22-a12*a12)).clip(.25,4)
        offset = (mean_y-gain*mean_p)/1.01
    else:
        gain, offset = np.ones(len(coords)), np.zeros(len(coords))
    calibrated = (predicted*gain+offset)*float(data['normalization_scale'])
    truth = held['values'].astype(float)*float(data['normalization_scale'])
    def metrics(selection):
        p, y = calibrated[selection], truth[selection]
        return dict(relative_L2_percent=float(100*np.linalg.norm(p-y)/np.linalg.norm(y)),
            RMSE=float(np.sqrt(np.mean((p-y)**2))), correlation=float(np.corrcoef(p.reshape(-1),y.reshape(-1))[0,1]))
    gap = np.asarray(meta['gap_held_mask'], dtype=bool)
    result=dict(whole_held=metrics(slice(None)), gap=metrics(gap) if gap.any() else None)
    return result, calibrated, gain, offset
