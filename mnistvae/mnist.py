import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path

class MNIST(Dataset):
    def __init__(self,split="train",transform=None):
        self.datapath = Path(__file__).resolve().parent / "data"
        self.split=split
        self.transform=transform
        with open(self.datapath / (self.split + "_label.txt"), "r") as f:
            self.labels=f.readlines()
    def __len__(self):
        return 10000
    
    def __getitem__(self, idx):
        image=Image.open(self.datapath / self.split / (str(idx) + ".png"))
        image= self.transform(image)
        image=torch.from_numpy(np.asarray(image)).unsqueeze(0).float()
        image=torch.flatten(image)
        label=int(self.labels[idx][0])
        return image,label
