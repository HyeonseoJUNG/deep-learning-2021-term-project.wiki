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

### Ⅱ. Data Augmentation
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

### Ⅲ. Custom Dataset  
The following code is a class used to load data. Use cv2.COLOR_BGR2RGB to color and resize to (224,224). And use transforms to do the above data augmentation.  
```{.python}
class MyDataset(Dataset):
    def __init__(self, image_dir, label, transforms=None, test=False):
        self.image_dir =  image_dir
        self.label = label
        self.image_list = os.listdir(self.image_dir)
        self.transforms = transforms
        self.test_mode = test
    
    def __len__(self):
        return len(self.image_list)
    
    def __getitem__(self, idx):
        # if torch.is_tensor(idx):
        #    idx = idx.tolist()
        
        image_name = os.path.join(self.image_dir, self.image_list[idx])
        image = cv2.imread(image_name)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (224, 224), cv2.INTER_AREA)
        
        # Apply transforms
        image = self.transforms(image)
        
        if self.test_mode:
            return(image, self.image_list[idx])
        else:
            return (image, self.label)
```

### Ⅳ. Concat Dataset & DataLoader  
This is the process of concatenate each data in a different directory into a single dataset.  
```{.python}
balancing_train = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/balancing_train", 0, get_transform(False))
inverted_train = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/inverted_train", 1, get_transform(False))
reclining_train = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/reclining_train", 2, get_transform(False))
sitting_train = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/sitting_train", 3, get_transform(False))
standing_train = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/standing_train", 4, get_transform(False))
wheel_train = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/wheel_train", 5, get_transform(False))
train_set = ConcatDataset([balancing_train, inverted_train, reclining_train, sitting_train, standing_train, wheel_train])
print("Number of Traning set images: ", len(train_set))

balancing_valid = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/balancing_valid", 0, get_transform(True))
inverted_valid = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/inverted_valid", 1, get_transform(True))
reclining_valid = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/reclining_valid", 2, get_transform(True))
sitting_valid = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/sitting_valid", 3, get_transform(True))
standing_valid = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/standing_valid", 4, get_transform(True))
wheel_valid = MyDataset("../input/yoga-classification-dataset/yoga_6_classes_trainval_images/wheel_valid", 5, get_transform(True))
val_set = ConcatDataset([balancing_valid, inverted_valid, reclining_valid, sitting_valid, standing_valid, wheel_valid])
print("Number of Validation set images: ", len(val_set))

train_loader = DataLoader(train_set,
                          batch_size=BATCH_SIZE,
                          shuffle = True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
print("load dataloader")

```  
After executing the above code, the following output is made:  

![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(3).png)  


### Ⅴ. Create Model, Optimizer, and Schedular  
* learning rate: 1e-4
* weight decay: 1e-4
* model: pretrained resnet18
* optimizer: Adam().
* scheduler: optim.lr_scheduler.StepLR(), step_size = 10, gamma = 0.01  

Specify model, optimizer, and schedule as follows. If you want, you can replace it with another value or use another model.  
```{.python}
import torchvision.models as models
import torch.optim as optim
import torch.nn as nn

lr = 1e-4    # learing rate
weight_decay = 1e-4    # weight decay

model = models.resnet18(pretrained=True)

num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 6)
model = model. to(DEVICE)
print(model)

optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay = weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                   step_size=10,
                                                   gamma=0.01)

print("create model, optimizer, and schedular")
```   
Output:  
![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(4).png)  

### Ⅵ. Train Code  
The following is the code to train the model.   
First, we specify loss and accuracy as variables to store them.  
```{.python}
# to save train loss and accuracy
train_loss = np.zeros(EPOCH)
train_accuracy = np.zeros(EPOCH)
```  
It is a function that trains the model. Load train data via train_loader, assigning images and targets to GPUs. Forward, backpropagation, weight adjustment, and so on, allowing the model to learn data. Then calculate the train accuracy. Additionally, code was written to help the user know how far the epoch had progressed.  

```{.python}
def train(model, train_loader, optimizer, epoch):
    model.train()
    correct = 0
    for i, (image, target) in enumerate(train_loader):
        image, target = image.to(DEVICE), target.to(DEVICE)
        output = model(image)
        optimizer.zero_grad()
        loss = F.cross_entropy(output, target).to(DEVICE)
        loss.backward()
        optimizer.step()
        
        # calculate train accuarcy
        pred = output.max(1, keepdim=True)[1]
        correct += pred.eq(target.view_as(pred)).sum().item()
        
        if i % 10 == 0:
            print("Train Epoch: {} [{}/{} ({:.0f})%]\Loss {:.6f}".
                 format(epoch, i*len(image), len(train_loader.dataset), 100.*i / len(train_loader), loss.item()))
    
    train_loss[epoch] = loss.item()
    train_accuracy[epoch] = correct / len(train_loader.dataset)
        
```  

### Ⅶ. Evaluation Code  
The following is a measure of how well the model learns and can correctly guess a given data using validation data.  
```{.python}
# to save validation loss and accuracy
val_loss = np.zeros(EPOCH)
val_accuracy = np.zeros(EPOCH)
```
```{.python}
def evaluate(model, val_loader, epoch):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for (image, target) in val_loader:
            image, target = image.to(DEVICE), target.to(DEVICE)
            output = model(image)
            
            test_loss = F.cross_entropy(output, target, reduction='sum').item()
            pred = output.max(1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()
            
    test_loss /= len(val_loader.dataset)
    test_accuracy = 100. * correct / len(val_loader.dataset)

    val_loss[epoch] = test_loss
    val_accuracy[epoch] = test_accuracy * 0.01
    
    return test_loss, test_accuracy
```
### Ⅷ. AutoTuner
#### 1. Class Config

It is a config Class that defines the list of parameters to use for AutoTuner class.  

```{.python}
class Config:
    
    optim_list = [1, 2, 3, 4]
    
    def __init__(self, lr_list = [0.1, 0.01, 0.001, 0.0001], batch_size_list = [32, 64, 128], epoch_list = [20, 30, 40]):
        self.lr_list = lr_list
        self.batch_size_list = batch_size_list
        self.epoch_list = epoch_list
    
    def print_info(self):
        print('optim_list = [{}, {}, {}, {}], length = {}'.format('SGD', 'Adam', 'RMSprop', 'Adagrad', len(Config.optim_list)))
        print('lr_list = {}, length = {}'.format(self.lr_list, len(self.lr_list)))
        print('batch_size_list = {}, length = {}'.format(self.batch_size_list, len(self.batch_size_list)))
        print('epoch_list = {}, length = {}'.format(self.epoch_list, len(self.epoch_list)))
```  
* Variables
    * Class Variable
        * optim_list: 1- SGD, 2 - Adam, 3 - RMSprop, 4 - Adagrad
    * Instance Variable
        * lr_list: list of learing rate
        * batch_size_list: list of batch size
        * epoch_list: list of epoch
* Function
    * print_info(): print the information of variables.   

The following is an autotuner that automatically helps the model find the best hyperparameters to learn from. Experiment with various combinations of Learning rate, optimizer, batch_size, and epoch, and save the best accuracy combination.  

### Ⅷ. AutoTuner  
#### 2. Class AutoTuner  

* Variables
    * train_set: train dataset
    * val_set: validation dataset
    * config: object of Config class (list of parameters)
    * model: model to use
    * best_comb: list type, best combination of the parameter list
* Functions
    * len(): return the number of list combinations
    * tuner(): return the best list combination  

```{.python}
from torchvision import models as models
import torch.nn as nn
import torch.optim as optim

#AutoTuner class
class AutoTuner (nn.Module) :
    def __init__(self, train_set, val_set, config) : #initialize the parameter
        super().__init__()
        self.model = models.resnet18(pretrained = True) 
        self.train_set = train_set
        self.val_set = val_set
        self.config = config
        self.best_comb = None
  

    def __len__ (self) : #sum of hyperparameter combination
        return len(self.config.lr_list) * len(self.config.optim_list) * len(self.config.batch_size_list) * len(self.config.epoch_list)


    def tuner (self)  : #tuner function
        best = 0
        self.best_comb = []

  

        for lr in self.config.lr_list : #learning rate list
            for optims in self.config.optim_list : #optimizer list
                for batch_size in self.config.batch_size_list : #batch size list
                    for epochs in self.config.epoch_list : #epoch list
                        #train and validation data set loader
                        train_loader = DataLoader(self.train_set, batch_size= batch_size, shuffle = True)
                        val_loader = DataLoader(self.val_set, batch_size = batch_size, shuffle = False)
                        

                        #model initialize
                        model = self.model
                        num_ftrs = model.fc.in_features
                        model.fc = nn.Linear(num_ftrs, 6)
                        model = model.to(DEVICE)

                        #optimizer choose
                        if optims == 1 :
                            optimizer = optim.SGD(model.parameters(), lr = lr)
                            print("Hyperparameter, learning rate: {}, optimizer: {}, batch_size: {}, epoch: {}".format(lr, "SGD", batch_size, epochs))
                        elif optims == 2:
                            optimizer = optim.Adam(model.parameters(), lr = lr)
                            print("Hyperparameter, learning rate: {}, optimizer: {}, batch_size: {}, epoch: {}".format(lr, "Adam", batch_size, epochs))

                        elif optims == 3:
                            optimizer = optim.RMSprop(model.parameters(), lr=lr)
                            print("Hyperparameter, learning rate: {}, optimizer: {}, batch_size: {}, epoch: {}".format(lr, "RMSprop", batch_size, epochs))

                        elif optims == 4:
                            optimizer = optim.Adagrad(model.parameters(), lr=lr)
                            print("Hyperparameter, learning rate: {}, optimizer: {}, batch_size: {}, epoch: {}".format(lr, "Adagrad", batch_size, epochs))



                        for epoch in range(epochs) :
                            #train and test
                            train(model, train_loader, optimizer, epoch)
                            test_loss, test_accuracy = evaluate(model, val_loader)

                            #input the hyperparameter combination in the list
                            if test_accuracy > best :
                                self.best_comb = []

                                if optims == 1 :
                                    self.best_comb.append("SGD")
                                elif optims == 2 :
                                    self.best_comb.append("Adam")
                                elif optims == 3 :
                                    self.best_comb.append("RMSprop")
                                elif optims == 4 :
                                    self.best_comb.append("Adagrad")  

                                self.best_comb.append(lr)
                                self.best_comb.append(batch_size)
                                best = test_accuracy

                            print('[{}] Test Loss : {:.4f}, Accuracy : {:.4f}%'.format(epoch, test_loss, test_accuracy))

        print("finish train\n")
        print("best acc: ", best)
        
        return self.best_comb
    
    
```   
### Ⅸ. Run AutoTuner  
```{.python}
Config().print_info()    # print information
a = AutoTuner(train_set, val_set, Config()).tuner()

import time
start = time.time()
best = 0
for epoch in range(EPOCH):
    train(model, train_loader, optimizer, epoch)
    test_loss, test_accuracy = evaluate(model, val_loader, epoch)
    scheduler.step()
    if test_accuracy > best:
        best = test_accuracy
        torch.save(model.state_dict(), './best_model.pth')
    print('[{}] Test Loss: {:.4f}, Accuracy: {:.4f}%'.format(epoch, test_loss, test_accuracy))

    # Save and plot statistics
    np.save(os.path.join('./', 'train_loss.npy'), train_loss)
    np.save(os.path.join('./', 'train_accuracy.npy'), train_accuracy)
    np.save(os.path.join('./', 'val_loss.npy'), val_loss)
    np.save(os.path.join('./', 'val_accuracy.npy'), val_accuracy)

    %matplotlib inline
    plt.figure()
    plt.title('{} Epoch'.format(epoch+1))
    pylab.xlim(0, EPOCH + 1)
    pylab.ylim(0, 1)
    plt.plot(range(1, EPOCH + 1), train_loss, label='train_loss')
    plt.plot(range(1, EPOCH + 1), train_accuracy, label='train_accuracy')
    plt.plot(range(1, EPOCH + 1), val_loss, label='val_loss')
    plt.plot(range(1, EPOCH + 1), val_accuracy, label='val_accuracy')
    plt.legend()
    plt.savefig(os.path.join('./', 'lossAndAccuracy.pdf'))
    plt.show()
    plt.close()
    
    %matplotlib inline
    plt.figure()
    plt.title('{} Epoch'.format(epoch+1))
    pylab.xlim(0, EPOCH + 1)
    pylab.ylim(0, 1)
    plt.plot(range(1, EPOCH + 1), train_loss, label='train_loss')
    plt.plot(range(1, EPOCH + 1), val_loss, label='val_loss')
    plt.legend()
    plt.savefig(os.path.join('./', 'loss.pdf'))
    plt.show()
    plt.close()
    
    %matplotlib inline
    plt.figure()
    plt.title('{} Epoch'.format(epoch+1))
    pylab.xlim(0, EPOCH + 1)
    pylab.ylim(0, 1)
    plt.plot(range(1, EPOCH + 1), train_accuracy, label='train_accuracy')
    plt.plot(range(1, EPOCH + 1), val_accuracy, label='val_accuracy')
    plt.legend()
    plt.savefig(os.path.join('./', 'accuracy.pdf'))
    plt.show()
    plt.close()
    
    %matplotlib inline
    plt.figure()
    plt.title('{} Epoch'.format(epoch+1))
    pylab.xlim(0, EPOCH + 1)
    pylab.ylim(0, 1)
    plt.plot(range(1, EPOCH + 1), train_loss, label='train_loss')
    plt.plot(range(1, EPOCH + 1), train_accuracy, label='train_accuracy')
    plt.legend()
    plt.savefig(os.path.join('./', 'train_lossAndAccuracy.pdf'))
    plt.show()
    plt.close()
    
    %matplotlib inline
    plt.figure()
    plt.title('{} Epoch'.format(epoch+1))
    pylab.xlim(0, EPOCH + 1)
    pylab.ylim(0, 1)
    plt.plot(range(1, EPOCH + 1), val_loss, label='val_loss')
    plt.plot(range(1, EPOCH + 1), val_accuracy, label='val_accuracy')
    plt.legend()
    plt.savefig(os.path.join('./', 'val_lossAndAccuracy.pdf'))
    plt.show()
    plt.close()

    
end = time.time()
time = end - start
    
print('Finish Train')
print('Best Accuracy: ', best)
print('Time: {}h, {}m, {}s'.format(int(time/3600), int(time/60), time%60))
```   

![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(5).png)  


![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(6).png)  


![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(7).png)  


### Ⅹ. Test & Save the predicted value as a CSV file
```{.python}
import csv

load = torch.load('./best_model.pth')
model.load_state_dict(load)
model.eval()
print('load model for test set')

f = open('./prediction.csv', 'w', newline="")
w = csv.writer(f)
w.writerow(['id', 'target'])

test_set = MyDataset('../input/yoga-classification-dataset/test', 0, get_transform(True), test=True)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

preds = []
img_ids = []
correct = 0
with torch.no_grad():
    for (image, image_name) in test_loader:
        image = image.to(DEVICE)
        output = model(image)
        
        pred = output.max(1, keepdim=True)[1]
        preds.extend(pred)
        img_ids.extend(image_name)
        
for i in range(600):
    w.writerow([img_ids[i][:-4], str(preds[i].item())])
    
f.close()
print('save prediction csv')
```
output:    

![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(8).png)  

saved predict csv file:    

![](https://github.com/HyeonseoJUNG/deep-learning-2021-term-project/blob/main/Image/picture%20(9).PNG)  

### Thank You