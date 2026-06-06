import os
from pathlib import Path

import numpy as np
import torch
from RL.AgentUtils import load_checkpoint, load_model_if_path_exists, model_checkpoint
from RL.PlotUtils import plot


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_filepath = "../runs/weights/DRQN_InnerAgent_cuda_SEED_1tgl07uhl.pth"
    cp = load_checkpoint(checkpoint_filepath, device)
    if cp is not None:
        show_stats(cp)
    else:
        model = load_model_if_path_exists(checkpoint_filepath, device)
        if model is not None:
            print("Checkpoint is model weights")
        else:
            print("checkpoint is not of type model_checkpoint nor weights")
    return
    # checkpoint_basepath = "../runs/weights/"
    # directory = Path(checkpoint_basepath)
    #
    # for filepath in directory.iterdir():
    #     if not filepath.is_file() or 'pth' not in filepath.name.casefold():
    #         continue
    #     cp = load_checkpoint(filepath.as_posix(), device)
    #     if cp is not None:
    #         if not cp.finished:
    #             print(filepath.as_posix())
            # show_stats(checkpoint_filepath, device)

def show_stats(cp: model_checkpoint):
    print(f'Stats: {cp.epoch=}, {len(cp.rewards)=}, {cp.finished=}, {cp.epsilon_decay=}')
    plot(cp.episode_number, cp.rewards, 'Episode', 'Reward',
         file_prefix='', title='rewards', folder_to_save=None)

    losses = cp.losses
    plot(list(range(len(losses))), losses, 'Step', 'Loss',
         file_prefix='', title='loss', folder_to_save=None, legends=None,
         xlim=None, ylim=(0, 3 * np.mean(losses)), linear_scale=False)


if __name__ == '__main__':
    main()