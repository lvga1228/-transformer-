# offline_rollout.py

import os
import torch
import numpy as np
import configargparse

from src.datasets.sg_dataset import ImitationEpisode
from src.models.encoders import (
    make_image_encoder,
    make_torque_Proprioceptionencoder,
    make_angle_Proprioceptionencoder,
)
from src.models.sg_models import Actor


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


d = get_device()


def build_model(args):
    I_encoder = make_image_encoder(args.encoder_dim)

    if args.use_one_hot:
        T_encoder = make_torque_Proprioceptionencoder(
            args.one_hot_torque_dim, args.encoder_dim
        )
        A_encoder = make_angle_Proprioceptionencoder(
            args.one_hot_angle_dim, args.encoder_dim
        )
    else:
        T_encoder = make_torque_Proprioceptionencoder(
            args.torque_dim, args.encoder_dim
        )
        A_encoder = make_angle_Proprioceptionencoder(
            args.angle_dim, args.encoder_dim
        )

    model = Actor(I_encoder, T_encoder, A_encoder, args).to(d)
    return model



def load_ckpt(model, ckpt_path, device):
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    state_dict = ckpt["state_dict"]

    # Lightning saves: actor.xxx → strip prefix
    new_state_dict = {
        k.replace("actor.", "", 1): v
        for k, v in state_dict.items()
        if k.startswith("actor.")
    }

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)

    if missing:
        print("[WARN] Missing keys:", missing)
    if unexpected:
        print("[WARN] Unexpected keys:", unexpected)

    print("Checkpoint loaded successfully")


def build_episode(args):
    episode = ImitationEpisode(
        log_file=args.test_csv,
        args=args,
        dataset_idx=0,          # 👈 离线仿真：用第 0 个 episode
        data_folder=args.data_folder,
        train=False,
    )
    return episode



def offline_rollout(model, episode, device, max_steps=200):
    """
    Teacher-forced rollout:
    input = dataset history
    target = dataset next step
    """
    import pickle

    with open("data/test_recordings/exp_apple_21/exp_apple_21.pickle", "rb") as f:
        i= pickle.load(f)

    idx = episode.max_len  # ensure history exists
    print(f"Episode length = {len(episode)}")
    print(f"Start idx = {idx}")

    for step in range(max_steps):
        if idx >= len(episode) - 1:
            break

        # Dataset output
        (cam, joint_hist, torque_hist), _, _, gt_action, gt_torque, _ = episode[idx]

        # Keep numpy for printing
        joint_hist_np = i['joint'][idx]
        torque_hist_np = i['force'][idx]
        gt_action_np = i['joint'][idx+1]
        gt_torque_np = i['force'][idx+1]

        # Add batch dim
        cam_b = cam.unsqueeze(0).to(device)            # (1, T, C, H, W)
        joint_b = joint_hist.unsqueeze(0).to(device)   # (1, T, 6)
        torque_b = torque_hist.unsqueeze(0).to(device) # (1, T, 6)

        with torch.no_grad():
            _, act_pred, torque_pred, _ = model((cam_b, joint_b, torque_b))

        act_pred_np = act_pred.squeeze(0).cpu().numpy()
        torque_pred_np = torque_pred.squeeze(0).cpu().numpy()

        # Errors
        joint_err = np.linalg.norm(act_pred_np - gt_action_np)
        torque_err = np.linalg.norm(torque_pred_np - gt_torque_np)

        print("\n" + "=" * 70)
        print(f"STEP {step} | dataset idx = {idx}")
        print("- Input (last frame)")
        print("  joint :", joint_hist_np)
        print("  force :", torque_hist_np)

        print("- Ground Truth (next step)")
        print("  joint :", gt_action_np)
        print("  force :", gt_torque_np)

        print("- Prediction")
        print("  joint :", np.round(act_pred_np, 3))
        print("  force :", np.round(torque_pred_np, 3))

        print(f"- Errors | joint L2 = {joint_err:.6f} | force L2 = {torque_err:.6f}")

        idx += 1

    print("\nOffline rollout finished")


# def main(args):
#     model = build_model(args)
#     load_ckpt(model, "policy/exp12112025I_T_A/checkpoints/I_T_A/12-11-11:49:02I_T_A-epoch=9-step=160.ckpt")

#     episode = build_episode(args)

#     offline_rollout(model, episode, max_steps=200)

def main(args):
    device = get_device()
    print("Using device:", device)

    model = build_model(args)
    load_ckpt(model, "policy/exp12172025I_T_A/checkpoints/I_T_A/12-17-10:37:12I_T_A-epoch=4-step=80.ckpt", device)

    episode = ImitationEpisode(
        log_file=args.test_csv,
        args=args,
        dataset_idx=0,
        data_folder=args.data_folder,
        train=False,
    )

    offline_rollout(
        model=model,
        episode=episode,
        device=device,
        max_steps=400,
    )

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

    