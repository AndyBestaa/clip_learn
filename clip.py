from torch import nn
import torch
from imgcoder import ImgEncoder
from textcoder import TextEncoder

class CLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_enc=ImgEncoder()
        self.text_enc=TextEncoder()

    def forward(self,img_x,text_x):
        img_emb=self.img_enc(img_x)
        text_emb=self.text_enc(text_x)
        return img_emb@text_emb.T