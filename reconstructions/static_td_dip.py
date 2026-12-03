"""Fit separate cycle–gate counts with one TD-DIP image per cardiac gate.

Every interval uses its detector geometry, exposure, and scatter estimate.
The number of gates sets the minibatch size.
"""

import numpy as np
import torch


from dynamic_td_dip import reconstruct as train_intervals
from helpers import MultiResolutionDIPNet3D, MultiResolutionGeometry, NetworkSettings, open_study
from ssim_selection import MedianGateSSIMSelector, write_selection


def main():
    import argparse
    import json
    from dataclasses import asdict
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path, help='Prepared XCAT study with separate cycle–gate counts')
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--gates', type=int, choices=(8, 16, 32), required=True)
    parser.add_argument('--device', default='cuda:0', help='PyTorch CUDA/ROCm device')
    parser.add_argument('--projector-cache-size', type=int, default=8)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--steps', type=int)
    budget.add_argument('--passes', type=int, help='Full sweeps over the input, scored once per sweep')
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--learning-rate', type=float, default=0.002, help='Constant Adam learning rate')
    parser.add_argument('--save-phase-zero', action='store_true', help='Save the first gate image at each scored step')
    parser.add_argument('--checkpoint-interval', type=int, default=200,
                        help='Optimizer updates between median gate-wise SSIM candidates')
    parser.add_argument('--fp32', action='store_true', help='Disable BF16 network autocasting')
    args = parser.parse_args()
    if any(v is not None and v < 1 for v in (args.steps, args.passes, args.checkpoint_interval)):
        parser.error('Training budget and checkpoint interval must be positive')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('--learning-rate must be finite and positive')
    device = torch.device(args.device)
    manifest = json.loads((args.input_dir / 'study.json').read_text())
    if 'timeline_geometry_file' not in manifest:
        parser.error('Input must be a prepared study with separate cycle–gate counts')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    study = open_study('dynamic', args.input_dir, args.output_dir, args.gates,
                       device, subsets=1, rays=13, roi_shape=(32, 32, 32),
                       coarse_scale=0.25, cache_size=args.projector_cache_size)
    batch_size = args.gates
    steps = args.steps if args.steps is not None else 10000
    checkpoint_interval = args.checkpoint_interval
    if args.passes is not None:
        if study.num_frames % batch_size:
            parser.error('--passes requires the batch size to divide the number of input frames')
        checkpoint_interval = study.num_frames // batch_size
        steps = args.passes * checkpoint_interval
    gate_frames = [int(np.flatnonzero(study.gate_indices == g)[0]) for g in range(args.gates)]
    print(f'{study.num_frames} input frames, minibatch size {batch_size}, '
          f'{steps} optimizer updates, constant learning rate {args.learning_rate:g}',
          flush=True)
    torch.manual_seed(args.seed)
    geometry = MultiResolutionGeometry.from_options(study.options)
    settings = NetworkSettings(manifold_dim=8, output_activation='softplus')
    model = MultiResolutionDIPNet3D(settings, geometry).to(device)
    selector = MedianGateSSIMSelector(study)
    best_score = -float('inf')
    best_step = None
    best_gate_medians = None
    history = []
    best_path = args.output_dir / 'static_td_dip_best_visualization.pt'
    final_path = args.output_dir / 'static_td_dip_final.pt'
    selection_path = args.output_dir / 'selection.json'

    def save(step, network, latents, losses):
        if step % checkpoint_interval and step != steps:
            return
        was_training = network.training
        network.eval()
        with torch.inference_mode():
            images = [network(latents[frame:frame + 1]).float().cpu().numpy()[0]
                      for frame in gate_frames]
        gate_medians = [selector.score_frame(frame, image) for frame, image in zip(gate_frames, images)]
        median_ssim = float(np.median(gate_medians))
        if args.save_phase_zero:
            np.save(args.output_dir / f'phase_zero_step{step:07d}.npy', images[0])
        if was_training:
            network.train()
        history.append({'step': int(step), 'median_gate_ssim': median_ssim,
                        'passes': step * batch_size / study.num_frames,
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
                   'latents': latents[gate_frames].detach().cpu(), 'losses': losses,
                   'gates': args.gates, 'best_visualization_step': int(best_step),
                   'inference_batch_size': 1,
                   'learning_rate': args.learning_rate,
                   'measurement_input': 'intervals',
                   'metric': 'median_gate_ssim',
                   'median_gate_ssim': best_score,
                   'per_gate_median_ssim': best_gate_medians}
        if median_ssim == best_score and best_step == step:
            torch.save(payload, best_path)
        write_selection(selection_path, mode='static', gates=args.gates,
                        step=best_step, median_gate_ssim=best_score,
                        gate_medians=best_gate_medians, history=history)
        if step == steps:
            torch.save(payload, final_path)
        print(f'Update {step}: median gate SSIM {median_ssim:.6f}', flush=True)

    options = dict(device=device, steps=steps, seed=args.seed,
                   learning_rate=args.learning_rate, mixed_precision=not args.fp32,
                   checkpoint=save, epsilon=float(study.options.epps))
    result = train_intervals(study, model, study.gate_indices, np.zeros_like(study.midpoint_times),
                             args.gates, batch_size=batch_size, reuse_gates=True, **options)
    model.eval()
    with torch.no_grad():
        images = [model(result['latents'][frame:frame + 1]).float().cpu() for frame in gate_frames]
    torch.save(torch.cat(images), args.output_dir / 'static_td_dip_images.pt')


if __name__ == '__main__':
    main()
