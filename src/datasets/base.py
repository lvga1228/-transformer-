import json
import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data.dataset import Dataset
import pandas as pd
import torchaudio
import soundfile as sf
import pickle
import cv2
import matplotlib.pyplot as plt

#log_file:是我们导入数据的文件地址，data_folder:我们实验数据的地址

#     (
#     format_time,   # 字符串，例如 "2024_12_01_18_30_00"
#     trial,         # 字符串，当前 episode 的文件夹路径，"data/test_recordings/2024_11_30_18_20_05"
#     demos,         # 字典，从 pickle 读取出来的完整 demo 数据
                                #{
                                #     "joint": [...],       # 每一帧的关节角
                                #     "force": [...],       # 每一帧的力
                                #     "cam_v": [...],       # 图像路径/数据
                                #     "init_state_dict": ...
                                #     ...
                                # }
#     num_frame      # int，这个 episode 里有多少帧
# )
class EpisodeDataset(Dataset):
    def __init__(self, log_file, data_folder="data/test_recordings"):
        super().__init__()
        self.logs = pd.read_csv(log_file)
        self.data_folder = data_folder
        self.sr = 44100
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sr,
            n_fft=int(self.sr * 0.025),
            hop_length=int(self.sr * 0.01),
            n_mels=64,
            center=False,
        )

    # def get_episode(self, idx, ablation=""):
    #     format_time = self.logs.iloc[idx].Time.replace(":", "_")
    #     trial = os.path.join(self.data_folder, format_time)
    #     demos = pickle.load(open(os.path.join(trial, format_time + ".pickle"), "rb"))
    #     num_frame = len(demos["joint"])
    #     return (trial, format_time, demos, num_frame)
    def get_episode(self, idx, ablation=""):
        row = self.logs.iloc[idx]
        
        # CSV 中必须有一个列名叫 folder 或者 Time，用于定位目录
        format_time = row.Time.replace(":", "_")      #原因不明

        # 🟩 使用目录名
        trial = os.path.join(self.data_folder, format_time)

        # 🟩 找到该 trial 下唯一一个 .pickle 文件（更安全）
        pickle_files = [f for f in os.listdir(trial) if f.endswith(".pickle")]
        assert len(pickle_files) == 1, f"期望1个pickle，但找到 {pickle_files}"

        pickle_path = os.path.join(trial, pickle_files[0])
        demos = pickle.load(open(pickle_path, "rb"))

        # 🟩 计算 joint 数量，但必须与图片数量对齐
        joint_frames = len(demos["joint"])

        # 🟩 获取实际图片数量
        image_files = [f for f in os.listdir(trial) if f.endswith(".jpg")]
        image_frames = len(image_files)

        # 图片一般是 0.jpg ~ N-1.jpg
        max_image_idx = image_frames - 1  # e.g. 492 pics → valid idx = 491

        # 🟩 num_frame 应该是两者最小值，避免越界
        num_frame = min(joint_frames, image_frames)

        return trial, format_time, demos, num_frame

    def __getitem__(self, idx):
        raise NotImplementedError

    @staticmethod
    def load_image(trial, stream, timestep, mask_height_t, mask_height_v, mask_width_t, mask_width_v, ROI=False):
        if timestep == -1:
            timestep = 0
            # --- 获取合法 jpg index ---
        all_jpgs = [f for f in os.listdir(trial) if f.endswith(".jpg")]

        digit_jpgs = []
        for f in all_jpgs:
            name = f.split(".")[0]
            if name.isdigit():                 # 只保留纯数字的文件名
                digit_jpgs.append(int(name))

        if len(digit_jpgs) == 0:
            raise ValueError(f"No valid numeric jpg files found in {trial}")

        max_img_idx = max(digit_jpgs)

        # --- clamp timestep ---
        timestep = max(0, min(timestep, max_img_idx))

        image_path = os.path.join(trial, f"{timestep}.jpg")

        if ROI:
            image = torch.as_tensor(np.array(Image.open(image_path))).float().permute(2, 0, 1) / 255.0
            image_np = image.numpy().transpose(1, 2, 0) * 255

            mask = np.zeros(image_np.shape[:2], dtype=np.uint8)
            r1 = (mask_height_t, mask_height_v, mask_width_t, mask_width_v)
            mask[r1[0]:r1[1], r1[2]:r1[3]] = 255

            masked_image = cv2.bitwise_and(image_np, image_np, mask=mask)

            save_path = os.path.join(trial, f"masked_{timestep}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(masked_image, cv2.COLOR_RGB2BGR))

            ROI_image = torch.as_tensor(masked_image).float().permute(2, 0, 1) / 255.0

        else:
            ROI_image = torch.as_tensor(np.array(Image.open(image_path))).float().permute(2, 0, 1) / 255.0

        return ROI_image

    @staticmethod
    def load_flow(trial, stream, timestep):
        flow_path = os.path.join(trial, stream, f"{timestep}.pt")
        flow = torch.as_tensor(torch.load(flow_path))
        return flow

    @staticmethod
    def clip_resample(audio, audio_start, audio_end):
        left_pad, right_pad = torch.tensor([]), torch.tensor([])
        if audio_start < 0:
            left_pad = torch.zeros((audio.shape[0], -audio_start))
            audio_start = 0
        if audio_end >= audio.size(-1):
            right_pad = torch.zeros((audio.shape[0], audio_end - audio.size(-1)))
            audio_end = audio.size(-1)

        audio_clip = torch.cat([left_pad, audio[:, audio_start:audio_end], right_pad], dim=1)
        audio_clip = torchaudio.functional.resample(audio_clip, 44100, 16000)
        return audio_clip

    def __len__(self):
        return len(self.logs)

    @staticmethod
    def resize_image(image, size):
        return torch.nn.functional.interpolate(image.unsqueeze(0), size=size, mode="bilinear").squeeze(0)