import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader

from src.datasets.sg_dataset import ImitationEpisode
from src.models.encoders import (
    make_image_encoder,
    make_torque_Proprioceptionencoder,
    make_angle_Proprioceptionencoder,
)
from src.models.sg_models import Actor

torch.multiprocessing.set_sharing_strategy("file_system")

# ======================
# device
# ======================
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Using device:", device)


# ======================
# Evaluation
# ======================
def evaluate(model, dataloader):
    model.eval()
    action_errors = []
    force_errors = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            joint = batch["joint"].to(device)
            torque = batch["torque"].to(device)

            gt_action = batch["action"].to(device)
            gt_force = batch["force"].to(device)

            pred = model(joint, torque, images)
            pred_action = pred[1]
            pred_force = pred[2]

            action_err = torch.norm(pred_action - gt_action, dim=-1)
            force_err = torch.norm(pred_force - gt_force, dim=-1)

            action_errors.append(action_err.cpu())
            force_errors.append(force_err.cpu())

    return {
        "action_mae": torch.cat(action_errors).mean().item(),
        "force_mae": torch.cat(force_errors).mean().item(),
    }


# ======================
# Main
# ======================
def main(args):
    # ---- Load CSV ----
    test_csv = pd.read_csv(args.test_csv)

    if args.num_episode is None:
        test_num = len(test_csv)
    else:
        test_num = args.num_episode

    # ---- Dataset ----
    test_set = torch.utils.data.ConcatDataset([
        ImitationEpisode(args.test_csv, args, i, args.data_folder, False)
        for i in range(test_num)
    ])

    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers
    )

    # ---- Build model ----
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

    model = Actor(I_encoder, T_encoder, A_encoder, args).to(device)

    # ---- Load checkpoint (关键) ----
    ckpt = torch.load(args.ckpt, map_location=device)
    state_dict = ckpt["state_dict"]
    state_dict = {
        k.replace("actor.", "", 1): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(state_dict)

    print(f"Loaded checkpoint: {args.ckpt}")

    # ---- Evaluate ----
    metrics = evaluate(model, test_loader)
    print("\n===== Test Metrics =====")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")


# ======================
# Entry
# ======================
if __name__ == "__main__":
    import configargparse

    p = configargparse.ArgParser()
    p.add_argument(
        "-c", "--config",
        is_config_file=True,
        default="conf/imi/SoftGrasp_imi_learn.yaml"
    )

    # ---- minimal required args ----
    p.add_argument("--encoder_dim", type=int, required=True)
    p.add_argument("--torque_dim", type=int, required=True)
    p.add_argument("--angle_dim", type=int, default=3)

    p.add_argument("--one_hot_torque_dim", type=int, default=3)
    p.add_argument("--one_hot_angle_dim", type=int, default=3)
    p.add_argument("--use_one_hot", type=int, required=True)

    p.add_argument("--test_csv", required=True)
    p.add_argument("--data_folder", required=True)
    p.add_argument("--ckpt", required=True)

    p.add_argument("--num_episode", default=None, type=int)
    p.add_argument("--num_workers", default=8, type=int)

    args = p.parse_args()
    main(args)