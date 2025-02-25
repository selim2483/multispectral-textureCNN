import itertools
import os

import pyrallis
from rich.progress import Progress, MofNCompleteColumn
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from torchvision.utils import save_image

from criteria import weighted_mse_loss, sliced_wasserstein_distance, gramm
from models import CNN, InfiniteSampler, RandomTripletDataset
from options import Options
from utils import log_data, prep_img, to_logger, update_checkpoint
from transforms import get_transform


# -------------------------- 3-channels Synthesis -------------------------- #
    
def synthesis(options: Options, cnn: CNN, device: torch.device = "cpu"):
    """Perform CNN texture synthesis for a 3 channel image.

    Args:
        options (Options): synthesis options
        cnn (CNN): cnn used from Gram matrices extraction
        device (torch.device, optional): device. 
            Defaults to "cpu".

    Returns:
        torch.Tensor: synthetic image
    """
    global iter_

    # Prepare texture data
    img = next(options)
    target = prep_img(
        img, options.resolution, options.source, options.bands, device)
    transforms = get_transform(target, options.transforms)
    gramm_targets = gramm(cnn(transforms(target)))

    # Random init for image synth
    with torch.no_grad():
        noise = torch.randn_like(target, device=device) * options.noisemag
        synth = get_transform(noise, target)(noise).clone().contiguous()
    synth.requires_grad=True

    optimizer = torch.optim.LBFGS([synth], lr=options.lr)

    # Initialize Tensorboard logger
    logger = SummaryWriter(log_dir=options.log.logdir)
    log_data(target, synth, 0, logger, options.log.logdir, log_images=True)
    save_image(
        to_logger(target), 
        options.log.logdir / f'target_{options.log.logname}.png', 
        'png'
    )

    with Progress(*Progress.get_default_columns(), MofNCompleteColumn()) as progress :
        step = 0
        task = progress.add_task("Steps", total=options.nsteps)
        progress.update(task, completed=step)

        while step < options.nsteps:
            iter_ = 0
            def closure():
                global iter_
                global total_loss
                iter_ += 1

                optimizer.zero_grad()

                gramm_synth = gramm(cnn(transforms(synth)))
                total_loss = weighted_mse_loss(
                    gramm_synth, gramm_targets, options.model.layers_weights)

                total_loss.backward()

                return total_loss

            optimizer.step(closure)
            progress.update(task, advance=1)
            step += 1

            # Logging metrics and images
            log_data(
                target, synth, step, logger, options.log.logdir, 
                log_images=(not step % options.log.loginterval)
            )
            logger.add_scalar(
                'loss', float(total_loss), step)
            logger.add_scalar(
                'histogram/swd2', 
                float(sliced_wasserstein_distance(target, synth, 100)), 
                step
            )
            logger.add_scalar(
                'style_loss', float(total_loss / options.lossmag), step)
            logger.add_scalar('sanity/iterations', iter_, step)
    
    update_checkpoint(options.log.logdir / f'checkpoint.pt', 'synth', synth)
    save_image(
        to_logger(synth), 
        options.log.logdir / f'synth_{options.log.logname}.png', 
        'png'
    )
    
    return synth

# -------------------------- Stochastic Synthesis -------------------------- #

def synthesis_stochastic(
        options: Options, cnn: CNN, device: torch.device = "cpu"):
    """Perform CNN texture synthesis for a multispectral image using
    random triplets in the course of optimization to extract Gram
    matrices.

    Args:
        options (Options): synthesis options
        cnn (CNN): cnn used from Gram matrices extraction
        device (torch.device, optional): device. 
            Defaults to "cpu".

    Returns:
        torch.Tensor: synthetic image
    """
    # Prepare texture data
    img = next(options)
    target = prep_img(
        img, options.resolution, options.source, options.bands, device)

    # Init random triplet sampler
    random_triplets = RandomTripletDataset(target.shape[-3])
    infinite_sampler = InfiniteSampler(random_triplets)
    loader = DataLoader(
        random_triplets, batch_size=options.nstyle, sampler=infinite_sampler)
    iter_loader = itertools.cycle(loader)

    # Random init for image synth
    with torch.no_grad():
        noise = torch.randn_like(target, device=device) * options.noisemag
        synth = get_transform(noise, target)(noise).clone().contiguous()
    synth.requires_grad=True

    optimizer = torch.optim.LBFGS([synth], lr=options.lr)
    # optimizer = torch.optim.Adam([synth], lr=options.lr)

    # Initialize Tensorboard logger
    logger = SummaryWriter(log_dir=options.log.logdir)
    log_data(target, synth, 0, logger, options.log.logdir, log_images=True)
    save_image(
        to_logger(target), 
        options.log.logdir / f'target_{options.log.logname}.png', 
        'png'
    )

    with Progress(*Progress.get_default_columns(), MofNCompleteColumn()) as progress :
        step = 0
        task = progress.add_task("Steps", total=options.nsteps)
        progress.update(task, completed=step)

        while step < options.nsteps:
            iter_ = 0
            def closure():
                global iter_
                global total_loss

                optimizer.zero_grad()
                channels = next(iter_loader)
                target_outputs = cnn(target[..., channels, :, :].squeeze(0))
                synth_outputs = cnn(synth[..., channels, :, :].squeeze(0))
                gramm_targets = gramm(target_outputs)
                gramm_synth = gramm(synth_outputs)

                total_loss = weighted_mse_loss(
                    gramm_synth, gramm_targets, options.model.layers_weights)

                total_loss.backward()
                return total_loss
            
            optimizer.step(closure)

            progress.update(task, advance=1)
            step += 1

            # Logging metrics and images
            log_data(
                target, synth, step, logger, options.log.logdir, 
                log_images=(not step % options.log.loginterval)
            )
            logger.add_scalar(
                'style_loss', float(total_loss / options.lossmag), step)
            logger.add_scalar('sanity/iterations', iter_, step)
    
    update_checkpoint(options.log.logdir / f'checkpoint.pt', 'synth', synth)
    save_image(
        to_logger(synth), 
        options.log.logdir / f'synth_{options.log.logname}.png', 
        'png'
    )

    return synth

@pyrallis.wrap()
def main(options: Options):
    os.makedirs(options.log.logroot, exist_ok=True)
    print(f"\nOptions logged in {options.log.logdir / 'options.yaml'} :")
    print(pyrallis.dump(options))
    with open(options.log.logdir / 'options.yaml', 'w') as yml:
        pyrallis.dump(options, yml)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = CNN(options.model).to(device)

    while True:
        try:
            if 'stochastic' in options.transforms:
                synthesis_stochastic(options, cnn, device)
            else:
                synthesis(options, cnn, device)
        except StopIteration as e:
            print(e)
            break


if __name__=='__main__':
    main()