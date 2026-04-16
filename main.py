import torch
from sympy import false
from torch import nn
from torch.ao.nn.quantized import Dropout
from torch.optim import lr_scheduler
from torchvision import transforms, datasets, models
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
import time
import copy
import matplotlib

#设置路径
data_direction = './data'
train_dir = data_direction + '/train'
test_dir = data_direction + '/test'
valid_dir = data_direction + '/valid'

#定义数据增强和预处理
data_transforms = {
    "train": transforms.Compose([
        transforms.Resize((224, 224)),

        #多样化数据
        transforms.RandomRotation(30),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(p = 0.5),
        transforms.RandomVerticalFlip(p = 0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),

        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    "test": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    "valid": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

#加载数据集
batch_size = 32
image_datasets = {x: datasets.ImageFolder(os.path.join(data_direction, x), data_transforms[x]) \
                                                             for x in ['train', 'test', 'valid']}
dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size = batch_size, shuffle=(x == "train")) \
                                                             for x in ['train', 'test', 'valid']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test', 'valid']}
class_names = image_datasets['train'].classes

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#冻结卷积层参数函数，直接使用预训练参数
def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

#初始化模型函数
def init_model(num_classes, feature_extract, use_pretrained=True):
    if use_pretrained:
        weights = models.ResNet152_Weights.DEFAULT
    else:
        weights = None

    model_ft = models.resnet152(weights = weights)

    set_parameter_requires_grad(model_ft, feature_extract)
    num_ftrs = model_ft.fc.in_features

    model_ft.fc = nn.Linear(num_ftrs,num_classes)

    input_size = 224
    return model_ft, input_size

#训练模型函数
def train_model(model, dataloaders, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()
    best_accuracy = 0
    best_model_wts = copy.deepcopy(model.state_dict())

    # 1. 定义容器记录历史数据
    train_loss_history = []
    train_acc_history = []
    val_loss_history = []
    val_acc_history = []

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print("-" * 10)
        cur_time = time.time()
        for phase in ["train", "valid"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, dim=1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels).item()

            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects / dataset_sizes[phase]

            # 2. 将本轮结果存入列表
            if phase == 'train':
                train_loss_history.append(epoch_loss)
                train_acc_history.append(epoch_acc)
            else:
                val_loss_history.append(epoch_loss)
                val_acc_history.append(epoch_acc)

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc * 100:.4f}%")

            if phase == "valid" and epoch_acc > best_accuracy:
                best_accuracy = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
            curr1_time = time.time()
            print(f"epoch time: {curr1_time - cur_time:.2f}s")

    print("Best valid Accuracy: {:4f}".format(best_accuracy))
    model.load_state_dict(best_model_wts)

    # 3. 返回模型以及历史数据
    return model, train_loss_history, train_acc_history, val_loss_history, val_acc_history



def test_model(model, dataloaders):
    model.eval()
    running_corrects = 0
    for inputs, labels in dataloaders["test"]:
        inputs = inputs.to(device)
        labels = labels.to(device)
        with torch.no_grad():
            outputs = model(inputs)
            _, preds = torch.max(outputs, dim = 1)
        running_corrects += torch.sum(preds == labels).item()
    test_acc = running_corrects / dataset_sizes["test"]
    print(f"Test Accuracy: {test_acc * 100:.4f}%")

#主函数
if __name__ == "__main__":

    feature_extract = True
    model, input_size = init_model(len(class_names), feature_extract = True, use_pretrained = True)
    MOTH_model = model.to(device)

    params_to_update = MOTH_model.parameters()
    #显示需要更新的参数
    print("params to learn:")
    if feature_extract:
        params_to_update = []
        for name, param in MOTH_model.named_parameters():
            if param.requires_grad:
                params_to_update.append(param)
                print("\t", name)
    else:
        for name, param in MOTH_model.named_parameters():
            if param.requires_grad:
                print("\t", name)

    #定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer_ft = optim.Adam(params_to_update, lr=0.01, weight_decay=1e-4, betas=(0.9, 0.999))
    scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)
    #显示Loss随epoch的变化
    # 1. 接收返回的历史记录
    _, t_loss, t_acc, v_loss, v_acc = train_model(MOTH_model, dataloaders, criterion, optimizer_ft, scheduler,
                                                      num_epochs=25)

    # 2. 绘制曲线
    epochs = range(1, len(t_loss) + 1)

    plt.figure(figsize=(12, 5))

    # 绘制 Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, t_loss, 'bo-', label='Training Loss')
    plt.plot(epochs, v_loss, 'ro-', label='Validation Loss')
    plt.title('Training and Validation Loss with Rotation of 45 degrees')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # 绘制 Accuracy 曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, t_acc, 'bo-', label='Training Acc')
    plt.plot(epochs, v_acc, 'ro-', label='Validation Acc')
    plt.title('Training and Validation Accuracy with Rotation of 30 degrees')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.show()

    #保存模型
    #torch.save(model.state_dict(), "MOTH_model_ResNet152.pth")

# #测试模型
# if __name__ == "__main__":
#     model, _ = init_model(len(class_names),feature_extract = True,use_pretrained = False)
#     path = "MOTH_model_ResNet152.pth"
#     model.load_state_dict(torch.load(path))
#     model = model.to(device)
#     test_model(model, dataloaders)

