"""Single-device TD-DIP for cycle-resolved ECG-gated projections.

Each study frame is one cardiac interval and subset 0 contains its simultaneous
head pair. ``frame_data(frame, 0, device)`` returns prompt, scatter and physical
bin mask; ``forward(frame, 0, image)`` and ``backward(frame, 0, projection)``
are the matched, gain- and exposure-calibrated projection and adjoint.
"""

from collections import deque

import numpy as np
import torch


from helpers import open_study


from helpers import MultiResolutionDIPNet3D, MultiResolutionGeometry, NetworkSettings
from ssim_selection import MedianGateSSIMSelector, write_selection


def _poisson_terms(prompt, expected, mask, *, dense=False):
    valid = mask > 0
    if dense:
        # Fixed-size tensors avoid synchronizing CUDA to size boolean-indexed outputs.
        y = torch.where(valid, prompt, 0)
        mean = torch.where(valid, expected, 1)
        positive = y > 0
        log_y = torch.where(positive, y, 1).log()
        loss = torch.where(valid, mean - y + y * (log_y - mean.log()), 0).sum()
        return torch.where(valid, 1 - y / mean, 0), loss
    y, mean = prompt[valid], expected[valid]
    gradient = torch.zeros_like(expected)
    gradient[valid] = 1 - y / mean
    positive = y > 0
    loss = (mean - y).sum() + (y[positive] * (y[positive].log() - mean[positive].log())).sum()
    return gradient, loss


def reconstruct(study, model, gate_indices, midpoint_times, number_of_gates, *,
                device, steps=100000, batch_size=8, latent_dim=8,
                learning_rate=0.002, epsilon=1e-5, seed=67,
                mixed_precision=False, checkpoint=None, reuse_gates=False,
                group_projections=False, dense_likelihood=False):
    """Train a phase-and-time decoder; midpoint times can use any time unit.

    ``checkpoint``, if given, receives (step, model, latents, losses) after each
    update. Save the network and latents rather than all interval images.
    """
    device = torch.device(device)
    count = study.num_frames
    latent_generator = torch.Generator(device='cpu').manual_seed(seed)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    phase = torch.as_tensor(gate_indices, dtype=torch.float32)
    angle = 2 * torch.pi * phase / number_of_gates
    time = torch.as_tensor(midpoint_times, dtype=torch.float64)
    span = time.max() - time.min()
    if reuse_gates and span != 0:
        raise ValueError('Gate reuse requires a fixed time coordinate')
    if group_projections and not reuse_gates:
        raise ValueError('Projection grouping requires gate reuse')
    time = (2 * (time - time.min()) / span - 1 if span > 0 else torch.zeros_like(time)).float()
    slack = torch.rand(latent_dim - 3, generator=latent_generator)
    latents = torch.cat((torch.cos(angle)[:, None], torch.sin(angle)[:, None],
                         time[:, None], slack.expand(count, -1)), dim=1).to(device)
    model = model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 betas=(0.9, 0.999), eps=1e-8)
    pending, losses = deque(), []
    for step in range(1, steps + 1):
        # Carry an incomplete sweep into the next batch, as in the original.
        while len(pending) < batch_size:
            pending.extend(torch.randperm(count, generator=generator).tolist())
        batch = [pending.popleft() for _ in range(batch_size)]
        optimizer.zero_grad(set_to_none=True)
        batch_loss = torch.zeros((), device=device)
        groups = {}
        for index, frame in enumerate(batch):
            key = int(gate_indices[frame]) if reuse_gates else index
            groups.setdefault(key, []).append(frame)
        for frames in groups.values():
            frame = frames[0]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=mixed_precision):
                image = model(latents[frame:frame + 1]).float()
            with torch.no_grad():
                packed = image.detach().reshape(-1)
                image_gradient = torch.zeros_like(packed)
                projection_groups = study.interval_groups(frames) if group_projections else ([[f]] for f in frames)
                for position_groups in projection_groups:
                    representatives = [items[0] for items in position_groups]
                    projections = (study.forward_intervals(representatives, packed) if group_projections
                                   else [study.forward(representatives[0], 0, packed)])
                    gradients = []
                    for prediction, intervals in zip(projections, position_groups):
                        combined = torch.zeros_like(prediction)
                        for interval in intervals:
                            prompt, scatter, mask = study.frame_data(interval, 0, device)
                            gradient, loss = _poisson_terms(
                                prompt, prediction + scatter + epsilon, mask, dense=dense_likelihood)
                            combined += gradient
                            batch_loss += loss
                        gradients.append(combined)
                    back = (study.backward_intervals(representatives, torch.stack(gradients)) if group_projections
                            else study.backward(representatives[0], 0, gradients[0]))
                    image_gradient += back.reshape(-1)
            image.backward(image_gradient.reshape_as(image) / len(batch))
        optimizer.step()
        losses.append(float(batch_loss / len(batch)))
        if checkpoint is not None:
            checkpoint(step, model, latents, losses)
    return {'latents': latents.detach(), 'losses': losses}


def main():
    import argparse
    from dataclasses import asdict
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path, help='Prepared cycle-resolved XCAT study')
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--gates', type=int, choices=(8, 16, 32), required=True)
    parser.add_argument('--device', default='cuda:0', help='PyTorch CUDA/ROCm device')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--projector-cache-size', type=int, default=8)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--steps', type=int)
    budget.add_argument('--passes', type=int, help='Full interval sweeps, scored once per sweep')
    parser.add_argument('--dense-likelihood', action='store_true',
                        help='Compute the masked Poisson objective without CUDA boolean indexing')
    parser.add_argument('--learning-rate', type=float, default=0.002, help='Constant Adam learning rate')
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--checkpoint-interval', type=int, default=5000,
                        help='Optimizer updates between median gate-wise SSIM candidates')
    parser.add_argument('--fp32', action='store_true', help='Disable BF16 network autocasting')
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.steps, args.passes, args.checkpoint_interval, args.batch_size)):
        parser.error('Training budget, batch size and checkpoint interval must be positive')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('--learning-rate must be finite and positive')
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # The projector uses a 32^3 heart ROI, 4x coarser exterior, 13 rays per
    # dimension and one simultaneous detector-head pair per cardiac interval.
    study = open_study('dynamic', args.input_dir, args.output_dir, args.gates,
                       device, subsets=1, rays=13, roi_shape=(32, 32, 32),
                       coarse_scale=0.25, cache_size=args.projector_cache_size)
    steps = args.steps if args.steps is not None else 100000
    checkpoint_interval = args.checkpoint_interval
    if args.passes is not None:
        if study.num_frames % args.batch_size:
            parser.error('--passes requires the batch size to divide the number of intervals')
        checkpoint_interval = study.num_frames // args.batch_size
        steps = args.passes * checkpoint_interval
    torch.manual_seed(args.seed)
    geometry = MultiResolutionGeometry.from_options(study.options)
    settings = NetworkSettings(manifold_dim=8, output_activation='softplus')
    model = MultiResolutionDIPNet3D(settings, geometry).to(device)
    selector = MedianGateSSIMSelector(study)
    best_score = -float('inf')
    best_step = None
    best_gate_medians = None
    history = []
    best_path = args.output_dir / 'dynamic_td_dip_best_visualization.pt'
    final_path = args.output_dir / 'dynamic_td_dip_final.pt'
    selection_path = args.output_dir / 'selection.json'

    def save(step, network, latents, losses):
        if step % checkpoint_interval and step != steps:
            return
        was_training = network.training
        network.eval()
        def candidate_frames():
            with torch.inference_mode():
                for start in range(0, len(latents), args.batch_size):
                    images = network(latents[start:start + args.batch_size]).float().cpu().numpy()
                    for offset, packed in enumerate(images):
                        yield start + offset, packed
        median_ssim, gate_medians = selector.score(candidate_frames())
        if was_training:
            network.train()
        history.append({'step': int(step), 'median_gate_ssim': median_ssim,
                        'passes': step * args.batch_size / study.num_frames,
                        'per_gate_median_ssim': gate_medians})
        nonlocal best_score, best_step, best_gate_medians
        if median_ssim > best_score:
            best_score, best_step, best_gate_medians = median_ssim, int(step), gate_medians
        payload = {'step': step, 'network_settings': asdict(settings),
                   'geometry': geometry.to_dict(),
                   'volume_shape_xyz': torch.as_tensor(study.volume_shape_xyz),
                   'volume_origin_xyz': torch.as_tensor(study.volume_origin_xyz),
                   'volume_spacing_xyz': torch.as_tensor(study.volume_spacing_xyz),
                   'gain': study.gain,
                   'model_state_dict': {k: v.detach().cpu() for k, v in network.state_dict().items()},
                   'latents': latents.detach().cpu(), 'losses': losses,
                   'gates': args.gates, 'gate_indices': torch.as_tensor(study.gate_indices),
                   'midpoint_times': torch.as_tensor(study.midpoint_times),
                   'best_visualization_step': int(best_step), 'metric': 'median_gate_ssim',
                   'inference_batch_size': int(args.batch_size),
                   'learning_rate': args.learning_rate,
                   'median_gate_ssim': best_score,
                   'per_gate_median_ssim': best_gate_medians}
        if median_ssim == best_score and best_step == step:
            torch.save(payload, best_path)
        write_selection(selection_path, mode='dynamic', gates=args.gates,
                        step=best_step, median_gate_ssim=best_score,
                        gate_medians=best_gate_medians, history=history)
        if step == steps:
            final_payload = dict(payload, step=int(step))
            final_payload['model_state_dict'] = {
                key: value.detach().cpu() for key, value in network.state_dict().items()
            }
            final_payload['latents'] = latents.detach().cpu()
            torch.save(final_payload, final_path)

    reconstruct(study, model, study.gate_indices, study.midpoint_times,
                args.gates, device=device, steps=steps, batch_size=args.batch_size, seed=args.seed,
                learning_rate=args.learning_rate, dense_likelihood=args.dense_likelihood,
                mixed_precision=not args.fp32, checkpoint=save,
                epsilon=float(study.options.epps))


if __name__ == '__main__':
    main()
