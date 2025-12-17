import torch
from src.datasets.sg_dataset import ImitationEpisode
from torch.utils.data import SequentialSampler, BatchSampler
from src.models.encoders import (
    make_image_encoder,
    make_torque_Proprioceptionencoder,
    make_angle_Proprioceptionencoder,
)
from src.models.sg_models import Actor
from src.engines.engine import ImiEngine
from torch.utils.data import DataLoader,RandomSampler
from src.train_utils import save_config, start_training
import pandas as pd
import numpy as np
from torch.utils.data import Sampler
from torch.utils.tensorboard import SummaryWriter
torch.multiprocessing.set_sharing_strategy("file_system")

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def strip_sd(state_dict, prefix):
    """
    strip prefix from state dictionary
    """
    return {k.lstrip(prefix): v for k, v in state_dict.items() if k.startswith(prefix)}
#去掉一个以prefix开头的模型的prefix，然后写进一个dic

def main(args):
    train_csv = pd.read_csv(args.train_csv)
    val_csv = pd.read_csv(args.val_csv)
    test_csv = pd.read_csv(args.test_csv)
    
    if args.num_episode is None:
        train_num_episode = len(train_csv)
        val_num_episode = len(val_csv)
        test_num_episode = len(test_csv)
    else:
        train_num_episode = args.num_episode
        val_num_episode = args.num_episode
        test_num_episode = args.num_episode
    train_set = torch.utils.data.ConcatDataset(
        [
            ImitationEpisode(args.train_csv, args, i, args.data_folder)
            for i in range(train_num_episode)
        ]
    )
    val_set = torch.utils.data.ConcatDataset(
        [
            ImitationEpisode(args.val_csv, args, i, args.data_folder, False)
            for i in range(val_num_episode)
        ]
    )
    test_set = torch.utils.data.ConcatDataset(
        [
            ImitationEpisode(args.test_csv, args, i, args.data_folder, False)
            for i in range(test_num_episode)
        ]
    )

    train_loader = DataLoader(train_set, args.batch_size, num_workers=8)
    val_loader = DataLoader(val_set, args.batch_size, num_workers=8, shuffle=False)
    test_loader = DataLoader(test_set, 1, num_workers=8, shuffle=False)
    I_encoder = make_image_encoder(args.encoder_dim)

    if args.use_one_hot:
        T_encoder = make_torque_Proprioceptionencoder(args.one_hot_torque_dim, args.encoder_dim )
        A_encoder = make_angle_Proprioceptionencoder(args.one_hot_angle_dim, args.encoder_dim )
    else:
        T_encoder = make_torque_Proprioceptionencoder(args.torque_dim, args.encoder_dim )
        A_encoder = make_angle_Proprioceptionencoder(args.angle_dim, args.encoder_dim )
    
    imi_model = Actor(I_encoder,T_encoder,A_encoder, args).to(device)
    optimizer = torch.optim.Adam(imi_model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.period, gamma=args.gamma
    )

    exp_dir = save_config(args)
    pl_module = ImiEngine(
        imi_model, optimizer, train_loader, test_loader, val_loader,scheduler, args
    )

    start_training(args, exp_dir, pl_module)


if __name__ == "__main__":
    import configargparse
    import torch

    p = configargparse.ArgParser()

    # ==== Config file ====
    p.add_argument("-c", "--config", is_config_file=True, default="conf/imi/SoftGrasp_imi_learn.yaml")

    # ==== Training hyperparameters ====
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--lr", default=1e-4, type=float)
    p.add_argument("--gamma", default=0.9, type=float)
    p.add_argument("--gradient_clip_val", default=0.5, type=float)
    p.add_argument("--period", default=3)
    p.add_argument("--epochs", default=2000, type=int)
    p.add_argument("--num_trials", default=2000, type=int)
    p.add_argument("--resume", default=None)
    p.add_argument("--num_workers", default=8, type=int)

    # ==== IMITATION LEARNING (imi) ====
    p.add_argument("--conv_bottleneck", required=True, type=int)
    p.add_argument("--encoder_dim", default=8, type=int)
    p.add_argument("--observation_dim", default=8, type=int)
    p.add_argument("--torque_dim", required=True, type=int)
    p.add_argument("--angle_dim", default=3, type=int)
    p.add_argument("--action_dim", default=3, type=int)
    p.add_argument("--one_hot_torque_dim", default=3, type=int)
    p.add_argument("--one_hot_angle_dim", default=3, type=int)
    p.add_argument("--picture_dim", default=3, type=int)
    p.add_argument("--share_dim", default=3, type=int)
    p.add_argument("--num_stack", default=3, type=int)
    p.add_argument("--frameskip", default=3, type=int)
    p.add_argument("--use_pos", required=True, type=int)
    p.add_argument("--use_one_hot", required=True, type=int)
    p.add_argument("--use_way", required=True)

    # ==== Data ====
    p.add_argument("--train_csv", default="data/data_csv/train.csv")
    p.add_argument("--val_csv", default="data/data_csv/val.csv")
    p.add_argument("--test_csv", default="data/data_csv/test.csv")
    p.add_argument("--data_folder", default="data/test_recordings")
    p.add_argument("--resized_height_v", default=3, type=int)
    p.add_argument("--resized_width_v", default=3, type=int)
    p.add_argument("--resized_height_t", default=3, type=int)
    p.add_argument("--resized_width_t", default=3, type=int)
    p.add_argument("--num_episode", default=None, type=int)
    p.add_argument("--crop_percent", required=True, type=float)
    p.add_argument("--ablation", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--num_heads", default=3, type=int)
    p.add_argument("--use_flow", default=True, action="store_true")
    p.add_argument("--use_holebase", default=True, action="store_true")
    p.add_argument("--task", type=str)
    p.add_argument("--norm_audio", default=True, action="store_true")
    p.add_argument("--aux_multiplier", type=float)
    p.add_argument("--nocrop", required=True, type=int)
    p.add_argument("--ROI", required=True, type=int)
    p.add_argument("--ckpt", default="04-29-11:12:31-jobid=0-epoch=0-step=325.ckpt")
    p.add_argument("--train", default=True, action="store_true")
    p.add_argument("--mask_height_t", required=True, type=int)
    p.add_argument("--mask_height_v", required=True, type=int)
    p.add_argument("--mask_width_t", required=True, type=int)
    p.add_argument("--mask_width_v", required=True, type=int)

    # ==== Loss ====
    p.add_argument("--a_loss", required=True, type=int)
    p.add_argument("--f_loss", required=True, type=int)
    p.add_argument("--loss", default="l1")
    p.add_argument("--delta", default=0.5, type=float)
    p.add_argument("--fix_loss_delta", default=0.5, type=float)

    # ==== Action type ====
    p.add_argument("--dis_actions", required=True, type=int)

    # ==== Additional data paths ====
    p.add_argument("--train_data", type=str)
    p.add_argument("--val_data", type=str)

    # ==== Parse Args ====
    args = p.parse_args()

    # Multi-GPU batch size scaling
    #args.batch_size *= torch.cuda.device_count()
    print("DEBUG data_folder =", args.data_folder)
    print("DEBUG train_csv =", args.train_csv)
    print("DEBUG val_csv =", args.val_csv)
    print("DEBUG test_csv =", args.test_csv)
    print('done ')

    main(args)

    