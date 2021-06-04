## Tutorial of predict yoga behavior with AutoTuner

Used Dataset: Yoga-82

### Ⅰ. Purpose of Model Creation & Settings

We write a model to predict which yoga classes this corresponds to after looking at the images.

![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(1).png)


The dataset used to train the model is subset of Yoga-82 dataset.

• We will use six Yoga classes: balancing, inverted, reclining, sitting, standing, and wheel

Reference: Verma et. al., “Yoga-82: A New Dataset for Fine-grained Classification of Human Poses,” In CVPRW, 2020

You can download the dataset from the site below.
https://sites.google.com/view/yoga-82/home

To run this tutorial, you should import libraries. 

To use the GPU as an accelerator, specify the device as cuda. If no GPUs are assigned, use the CPU.

The epoch was proceeded with 30, and the batch size was designated as 32.

```{.python}
import torch
import os
import cv2
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import numpy as np
import pylab
import torchvision.transforms as transforms
import torch.nn.functional as F
 
# select device
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print(DEVICE)

# set epoch, batch size
EPOCH = 30
BATCH_SIZE = 32
```

We show several images to the model and need to be trained. However, a given trainset may not be sufficient for learning. Therefore, we have to work on increasing the amount of data. And this is Data Augmentation.

### Data Augmentation
: using torchvision.transforms()  
Function get_transform(isTest)  
* isTest: boolean type parameter, True - test dataset, False - train dataset
* If the dataset is train dataset, apply transforms.RandomHorizontalFlip() and transforms.ColorJitter().
* transforms.RandomHorizontalFlip(0.5): reversed left and right with 50% probability.
* transforms.ColorJitter(brightness=(0.2, 2), contrast=(0.3, 2), saturation=(0.2, 2), hue=(-0.3, 0.3)): Randomly change the brightness, contrast, saturation and hue of an image.
![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(2).PNG)  
```{.python}
# return transforms based on whether the dataset is test dataset.
def get_transform(isTest):
    trans = []
    if not isTest:    # if the dataset is not Test Dataset
        trans.append(transforms.ToPILImage())
        trans.append(transforms.RandomHorizontalFlip(0.5))    # reversed left and right with 50% probability.
        trans.append(transforms.ColorJitter(brightness=(0.2, 2),   # Randomly change the brightness, contrast, saturation and hue of an image
                               contrast=(0.3, 2), 
                               saturation=(0.2, 2), 
                               hue=(-0.3, 0.3)))
        
    trans.append(transforms.ToTensor())    # convert to tensor
    trans.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]))    # Normalize a tensor image with mean and standard deviation
    
    return transforms.Compose(trans)
```