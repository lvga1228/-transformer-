from torch.nn.modules.activation import MultiheadAttention
from torchvision.models import resnet18
from torchvision.models.feature_extraction import create_feature_extractor
import torch
from torch import nn
import os

# from engines.imi_engine import Future_Prediction
import cv2
import numpy as np
import time
import matplotlib.pyplot as plt

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


class PositionalEncoding(torch.nn.Module):
    def __init__(self, num_features, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, num_features)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) #变成纵的
        div_term = torch.exp(torch.arange(0, num_features, 2).float() * (-torch.log(torch.tensor(10000.0)) / num_features))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1) #这里变成(max_len,num_dim)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0),:,:]
        return x
    

# class Actor (torch.nn.Module):
#     def __init__ (
#             self,
#             I_encoder,
#             T_encoder,
#             A_encoder,
#             args
#     ):
#         super().__init__()
#         self.I_encoder = I_encoder
#         self.A_encoder = A_encoder
#         self.T_encoder = T_encoder
#         self.mlp = None
#         self.layernorm_embed_shape = args.encoder_dim * args.num_stack
#         self.encoder_dim = args.encoder_dim
#         self.ablation = args.ablation
#         self.action_dim = args.action_dim #类似于llm的vocab_size
#         self.num_heads = args.num_heads
#         self.use_way = args.use_way
#         self.use_pos = args.use_pos
#         self.use_one_hot = args.use_one_hot
#         self.query = nn.Parameter(torch.randn(1, 1, self.layernorm_embed_shape)) #(1,1,layernorm_embed_dim)

#         ## load models
#         self.modalities = self.ablation.split("_")
#         print(f"Using modalities: {self.modalities}")
#         self.embed_dim = self.layernorm_embed_shape * len(self.modalities)
#         self.layernorm = nn.LayerNorm(self.layernorm_embed_shape) #TODO:可以试着使用不同的norm方法
        
#         self.bottleneck = nn.Linear(
#             self.embed_dim, self.layernorm_embed_shape
#         ) 

#         self.mlp = torch.nn.Sequential(
#             torch.nn.Linear(self.layernorm_embed_shape, 1024),
#             torch.nn.ReLU(),
#             torch.nn.Linear(1024, 1024),
#             torch.nn.ReLU(),
#             torch.nn.Linear(1024, args.action_dim),
#         )
#         self.a_mlp = torch.nn.Sequential(
#             torch.nn.Linear(self.layernorm_embed_shape, 1024),
#             torch.nn.ReLU(),
#             torch.nn.Linear(1024, 1024),
#             torch.nn.ReLU(),
#             torch.nn.Linear(1024, args.action_dim),
#         )
#         self.aux_mlp = torch.nn.Linear(self.layernorm_embed_shape, self.action_dim)

#         if self.use_pos:
#             # PE 的维度必须和 encoder 的输出维度一致（encoder_dim），不是输入维度！
#             self.I_pos_encoder = PositionalEncoding(num_features=args.encoder_dim).to(device)
#             self.T_pos_encoder = PositionalEncoding(num_features=args.encoder_dim).to(device)
#             self.A_pos_encoder = PositionalEncoding(num_features=args.encoder_dim).to(device)
        
#         if "m_mha" in self.use_way:
#             self.mha = MultiheadAttention(self.layernorm_embed_shape,  self.num_heads)




#     def forward(self, inputs):
#             image_inp, angle, torque = inputs
#             image_inp = image_inp.float()
#             angle = angle.float()
#             torque = torque.float()
#             embeds=[]
#             if self.use_pos:
#                 if "I" in self.modalities:
#                     ##修改
#                     batch, num_stack, C, H, W = image_inp.shape
#                     # 把图片编码成 encoding
#                     image_flat = image_inp.view(batch * num_stack, C, H, W)
#                     I_embeds = self.I_encoder(image_flat)              # → [batch*num_stack, encoder_dim]
#                     I_embeds = I_embeds.view(batch, num_stack, -1)     # → [batch, num_stack, encoder_dim]
#                     # 在 num_stack 维度上加 PE（时序方向）
#                     I_embeds = self.I_pos_encoder(I_embeds.transpose(0,1))  # → (num_stack, batch, encoder_dim)
#                     I_embeds = I_embeds.transpose(0,1)                      # → (batch, num_stack, encoder_dim)
#                     # 最后展开
#                     I_embeds = I_embeds.view(-1, self.layernorm_embed_shape)   #self.layernorm_embed_shape = args.encoder_dim * args.num_stack
#                     embeds.append(I_embeds) #(batch,layer_embed_shape)
                    
#                 if "A" in self.modalities:
#                     batch, num_stack, state = angle.shape            # state = 6

#                     # ---- Step 1: reshape to (num_stack, batch, state)
#                     angle_seq = angle.transpose(0, 1)                # [num_stack, batch, state]

#                     # ---- Step 2: add positional encoding (PE expects seq-first)
#                     angle_seq_pe = self.A_pos_encoder(angle_seq)     # [num_stack, batch, state]

#                     # ---- Step 3: back to batch-first
#                     angle_with_pos = angle_seq_pe.transpose(0, 1)    # [batch, num_stack, state]

#                     # ---- Step 4: One-hot 扩展（可选）
#                     if self.use_one_hot:
#                         # one-hot: [state, state]
#                         one_hot = torch.eye(state).to(angle.device)

#                         # 扩展到每个时间步
#                         one_hot = one_hot.unsqueeze(0).unsqueeze(0)       # [1,1,state,state]
#                         one_hot = one_hot.expand(batch, num_stack, -1, -1) # [batch,num_stack,state,state]

#                         # angle: [batch,num_stack,state] → [batch,num_stack,1,state]
#                         angle_expanded = angle_with_pos.unsqueeze(2)

#                         # concat 后 shape = [batch, num_stack, state+1, state]
#                         angle_final = torch.cat([one_hot, angle_expanded], dim=2)

#                         # flatten → [batch, num_stack, (state+1)*state]
#                         angle_final = angle_final.reshape(batch, num_stack, -1)

#                         # final flatten → [batch*num_stack, feature_dim]
#                         angle_final = angle_final.reshape(batch * num_stack, -1)

#                     else:
#                         # no one-hot: just flatten time
#                         angle_final = angle_with_pos.reshape(batch * num_stack, state)

#                     # ---- Step 5: Encoder 映射到统一维度
#                     A_embeds = self.A_encoder(angle_final)            # [batch*num_stack, encoder_dim]
#                     A_embeds = A_embeds.reshape(-1, self.layernorm_embed_shape) #[BATCH,layernorm_embed_shape]

#                     embeds.append(A_embeds)

#                 if "T" in self.modalities:
#                     batch, num_stack, state = torque.shape   # state = 6

#                     # ---- Step 1: reshape to (num_stack, batch, state)
#                     torque_seq = torque.transpose(0, 1)      # [num_stack, batch, state]

#                     # ---- Step 2: add positional encoding (seq-first)
#                     torque_seq_pe = self.T_pos_encoder(torque_seq)   # [num_stack, batch, state]

#                     # ---- Step 3: back to batch-first
#                     torque_with_pos = torque_seq_pe.transpose(0, 1)  # [batch, num_stack, state]

#                     # ---- Step 4: One-hot（可选）
#                     if self.use_one_hot:
#                         # one-hot: [state, state]
#                         one_hot = torch.eye(state).to(torque.device)

#                         # 扩展到每个时间步
#                         one_hot = one_hot.unsqueeze(0).unsqueeze(0)          # [1,1,state,state]
#                         one_hot = one_hot.expand(batch, num_stack, -1, -1)   # [batch,num_stack,state,state]

#                         # [batch, num_stack, state] → [batch,num_stack,1,state]
#                         torque_expanded = torque_with_pos.unsqueeze(2)

#                         # concat → [batch, num_stack, state+1, state]
#                         torque_final = torch.cat([one_hot, torque_expanded], dim=2)

#                         # flatten → [batch, num_stack, (state+1)*state]
#                         torque_final = torque_final.reshape(batch, num_stack, -1)

#                         # → [batch*num_stack, feature_dim]
#                         torque_final = torque_final.reshape(batch * num_stack, -1)

#                     else:
#                         # no one-hot
#                         torque_final = torque_with_pos.reshape(batch * num_stack, state)

#                     # ---- Step 5: Encoder
#                     T_embeds = self.T_encoder(torque_final)     # [batch*num_stack, embed_dim]
#                     T_embeds = T_embeds.reshape(-1, self.layernorm_embed_shape)

#                     embeds.append(T_embeds)
#             else:
#                 if "I" in self.modalities:
#                     batch, num_stack, _, Hv, Wv = image_inp.shape
#                     image_inp = image_inp.view(batch * num_stack, 3, Hv, Wv)
#                     I_embeds = self.I_encoder(image_inp)  
#                     I_embeds = I_embeds.view(
#                         -1, self.layernorm_embed_shape
#                     )  
#                     embeds.append(I_embeds)
#                 if "A" in self.modalities:
#                     batch,num_stack,state = angle.shape
#                     A_angle = angle.view(batch * num_stack,state)
#                     A_angle = A_angle
#                     A_embeds = self.A_encoder(A_angle) 
#                     A_embeds = A_embeds.view(
#                         -1, self.layernorm_embed_shape
#                     ) 
#                     embeds.append(A_embeds)
#                 if "T" in self.modalities:
#                     batch,num_stack,state = torque.shape
#                     T_torque = torque.view(batch * num_stack,state)
#                     T_torque = T_torque
#                     T_embeds = self.T_encoder(T_torque) 
#                     T_embeds = T_embeds.view(
#                         -1, self.layernorm_embed_shape
#                     ) 
#                     embeds.append(T_embeds)

#             if "m_mha" in self.use_way:
#                 mlp_inp_start = torch.stack(embeds, dim=0) 
#                 mlp_inp_start = mlp_inp_start.float()
#                 mha_out, weights = self.mha(mlp_inp_start, mlp_inp_start, mlp_inp_start) 
#                 mha_out_o = mha_out
#                 mha_out += mlp_inp_start
#                 mlp_inp = torch.cat([mha_out[i] for i in range(mha_out.shape[0])], 1)
#                 mlp_inp = self.bottleneck(mlp_inp)
#             if "no_mha" in self.use_way:
#                 mlp_inp = torch.cat(embeds, dim=-1)
#                 mlp_inp = self.bottleneck(mlp_inp)
#                 mha_out_o = mlp_inp
#                 weights = None
#             torque = self.mlp(mlp_inp)
#             action = self.a_mlp(mlp_inp)


#             return mha_out_o,action, torque, weights    
    

class Actor(torch.nn.Module):
    def __init__(
        self,
        I_encoder,
        T_encoder,
        A_encoder,
        args
    ):
        super().__init__()
        self.I_encoder = I_encoder
        self.A_encoder = A_encoder
        self.T_encoder = T_encoder

        self.mlp = None
        self.encoder_dim = args.encoder_dim          # 单帧单模态的编码维度 D
        self.num_stack = args.num_stack              # 时间步数 S
        self.layernorm_embed_shape = self.encoder_dim * self.num_stack  # D * S

        self.ablation = args.ablation
        self.action_dim = args.action_dim
        self.num_heads = args.num_heads
        self.use_way = args.use_way
        self.use_pos = args.use_pos
        self.use_one_hot = args.use_one_hot

        self.query = nn.Parameter(
            torch.randn(1, 1, self.layernorm_embed_shape)
        )

        # modalities 例如: "I_T_A" → ["I","T","A"]
        self.modalities = self.ablation.split("_")
        print(f"Using modalities: {self.modalities}")

        # 多模态 concat 之后的维度
        self.embed_dim = self.layernorm_embed_shape * len(self.modalities)
        self.layernorm = nn.LayerNorm(self.layernorm_embed_shape)

        # bottleneck 把 (M * D*S) 压回 D*S
        self.bottleneck = nn.Linear(self.embed_dim, self.layernorm_embed_shape)

        # 主 MLP（用于预测 torque）
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(self.layernorm_embed_shape, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, args.action_dim),
        )
        # action MLP（用于预测 action）
        self.a_mlp = torch.nn.Sequential(
            torch.nn.Linear(self.layernorm_embed_shape, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, args.action_dim),
        )

        self.aux_mlp = torch.nn.Linear(self.layernorm_embed_shape, self.action_dim)

        if self.use_pos:
            # ⚠️ PE 维度 = encoder 输出维度（D），而不是输入维度
            self.I_pos_encoder = PositionalEncoding(num_features=self.encoder_dim).to(device)
            self.T_pos_encoder = PositionalEncoding(num_features=self.encoder_dim).to(device)
            self.A_pos_encoder = PositionalEncoding(num_features=self.encoder_dim).to(device)

        if "m_mha" in self.use_way:
            # MultiheadAttention: embed_dim = layernorm_embed_shape
            self.mha = MultiheadAttention(self.layernorm_embed_shape, self.num_heads)

    def forward(self, inputs):
        image_inp, angle, torque = inputs  # image_inp: [B, S, C, H, W], angle/torque: [B, S, state]
        image_inp = image_inp.float()
        angle = angle.float()
        torque = torque.float()

        embeds = []
        # ---------------------------------------------------------
        # 1) 图像模态 I
        # ---------------------------------------------------------
        if "I" in self.modalities:
            B, S, C, H, W = image_inp.shape
            img_flat = image_inp.view(B * S, C, H, W)              # [B*S, C, H, W]
            I_feat_flat = self.I_encoder(img_flat)                 # [B*S, D]
            I_feat = I_feat_flat.view(B, S, self.encoder_dim)      # [B, S, D]

            if self.use_pos:
                # PositionalEncoding 期望: [seq_len, batch, d_model]
                I_feat = I_feat.transpose(0, 1)                    # [S, B, D]
                I_feat = self.I_pos_encoder(I_feat)                # [S, B, D]
                I_feat = I_feat.transpose(0, 1)                    # [B, S, D]

            # 展平成 [B, S*D] = [B, layernorm_embed_shape]
            I_embeds = I_feat.reshape(B, self.layernorm_embed_shape)
            embeds.append(I_embeds)

        # ---------------------------------------------------------
        # 2) 关节角模态 A
        # ---------------------------------------------------------
        if "A" in self.modalities:
            B, S, state = angle.shape  # state = angle_dim

            if self.use_one_hot:
                # one-hot: [state, state]
                one_hot = torch.eye(state, device=angle.device)          # [state, state]
                one_hot = one_hot.unsqueeze(0).unsqueeze(0)              # [1, 1, state, state]
                one_hot = one_hot.expand(B, S, state, state)             # [B, S, state, state]
                angle_expanded = angle.unsqueeze(2)                      # [B, S, 1, state]
                angle_in = torch.cat([one_hot, angle_expanded], dim=2)   # [B, S, state+1, state]
                angle_in = angle_in.reshape(B * S, -1)                   # [B*S, (state+1)*state]
            else:
                angle_in = angle.reshape(B * S, state)                   # [B*S, state]

            A_feat_flat = self.A_encoder(angle_in)                       # [B*S, D]
            A_feat = A_feat_flat.view(B, S, self.encoder_dim)            # [B, S, D]

            if self.use_pos:
                A_feat = A_feat.transpose(0, 1)                          # [S, B, D]
                A_feat = self.A_pos_encoder(A_feat)                      # [S, B, D]
                A_feat = A_feat.transpose(0, 1)                          # [B, S, D]

            A_embeds = A_feat.reshape(B, self.layernorm_embed_shape)     # [B, S*D]
            embeds.append(A_embeds)

        # ---------------------------------------------------------
        # 3) 力/扭矩模态 T
        # ---------------------------------------------------------
        if "T" in self.modalities:
            B, S, state = torque.shape  # state = torque_dim

            if self.use_one_hot:
                one_hot = torch.eye(state, device=torque.device)         # [state, state]
                one_hot = one_hot.unsqueeze(0).unsqueeze(0)              # [1,1,state,state]
                one_hot = one_hot.expand(B, S, state, state)             # [B,S,state,state]
                torque_expanded = torque.unsqueeze(2)                    # [B,S,1,state]
                torque_in = torch.cat([one_hot, torque_expanded], dim=2) # [B,S,state+1,state]
                torque_in = torque_in.reshape(B * S, -1)                 # [B*S, (state+1)*state]
            else:
                torque_in = torque.reshape(B * S, state)                 # [B*S, state]

            T_feat_flat = self.T_encoder(torque_in)                      # [B*S, D]
            T_feat = T_feat_flat.view(B, S, self.encoder_dim)            # [B, S, D]

            if self.use_pos:
                T_feat = T_feat.transpose(0, 1)                          # [S, B, D]
                T_feat = self.T_pos_encoder(T_feat)                      # [S, B, D]
                T_feat = T_feat.transpose(0, 1)                          # [B, S, D]

            T_embeds = T_feat.reshape(B, self.layernorm_embed_shape)     # [B, S*D]
            embeds.append(T_embeds)

        # ---------------------------------------------------------
        # 4) 多模态融合（带或不带 MHA）
        # ---------------------------------------------------------
        if "m_mha" in self.use_way:
            # embeds: list 中每个 [B, D*S]
            # stack → [M, B, D*S]，M = 模态数
            mlp_inp_start = torch.stack(embeds, dim=0).float()           # [M, B, D*S]

            # MultiheadAttention 要求: [L, N, E]
            mha_out, weights = self.mha(mlp_inp_start, mlp_inp_start, mlp_inp_start)
            mha_out_o = mha_out.clone()

            mha_out = mha_out + mlp_inp_start                            # 残差

            # 把不同模态 concat 在最后一个维度：拼回 [B, M*(D*S)]
            mlp_inp = torch.cat([mha_out[i] for i in range(mha_out.shape[0])], dim=-1)  # [B, M*(D*S)]
            mlp_inp = self.bottleneck(mlp_inp)                           # [B, D*S]
        else:  # "no_mha"
            mlp_inp = torch.cat(embeds, dim=-1)                          # [B, M*(D*S)]
            mlp_inp = self.bottleneck(mlp_inp)                           # [B, D*S]
            mha_out_o = mlp_inp
            weights = None

        # ---------------------------------------------------------
        # 5) 输出 action / torque
        # ---------------------------------------------------------
        torque_pred = self.mlp(mlp_inp)                                  # [B, action_dim]
        action_pred = self.a_mlp(mlp_inp)                                # [B, action_dim]

        return mha_out_o, action_pred, torque_pred, weights
if __name__ == "__main__":
    pass

        

                    


        

        

