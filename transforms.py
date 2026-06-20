
import torch
from torchvision.transforms import v2
from torchvision.io import read_image

train_transform = v2.Compose([
    v2.RandomHorizontalFlip(p = 0.3), 
    v2.RandomVerticalFlip(p = 0.3), 
    v2.RandomResizedCrop(size = (224, 224), antialias = True), 
    v2.RandomRotation(degrees = 30), 
    v2.ToImage(),
    v2.ToDtype(dtype = torch.float32, scale = True)
])

test_transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(dtype = torch.float32, scale = True)
])

