"""

    在dual_model_fusion_v2的基础上。减小学习率为0.007

"""

import torch
from sympy import false
from torch import nn
from torch.ao.nn.qat import Linear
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
        transforms.RandomRotation(45),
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


class DualModelFusion(nn.Module):
    def __init__(self, num_classes=50):
        super(DualModelFusion, self).__init__()

        # ========== 分支1：CNN模型（ResNet152） ==========
        self.resnet_branch = models.resnet152(pretrained=True)
        # 取出原始分类层的输入维度（通常是2048）
        #冻结卷积层参数函数，直接使用预训练参数
        for param in self.resnet_branch.parameters():
            param.requires_grad = False

        cnn_feat_dim = self.resnet_branch.fc.in_features  # 通常是2048
        # 去掉原来的分类层，只保留特征提取部分
        self.resnet_branch.fc = nn.Sequential(
            nn.Linear(cnn_feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True)
        )

        # ========== 分支2：Transformer模型（ViT） ==========
        self.vit_branch = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        vit_feat_dim = 768  # ViT-B/16 的特征维度

        for param in self.vit_branch.parameters():
            param.requires_grad = False

        # 去掉原来的分类头，只保留特征提取
        self.vit_branch.heads = nn.Sequential(
            nn.Linear(vit_feat_dim, 256),
            nn.ReLU(inplace=True)
        )

        # ========== 融合后的分类层 ==========
        # 两个特征拼接后的总维度
        fused_dim = 512

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # 分支1：CNN特征 [batch_size, 2048]
        cnn_feat = self.resnet_branch(x)

        # 分支2：ViT特征 [batch_size, 768]
        vit_feat = self.vit_branch(x)

        # 在特征维度上拼接 [batch_size, 2048+768=2816]
        fused_feat = torch.cat((cnn_feat, vit_feat), dim=1)

        # 通过分类层
        output = self.classifier(fused_feat)

        return output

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
                curr1_time = time.time()
            else:
                val_loss_history.append(epoch_loss)
                val_acc_history.append(epoch_acc)

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc * 100:.4f}%")
            if phase == "train":
                print(f"epoch time: {curr1_time - cur_time:.2f}s")

            if phase == "valid" and epoch_acc > best_accuracy:
                best_accuracy = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
    print(f"Best valid Accuracy: {best_accuracy:4f}")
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

def draw_history( t_loss, t_acc, v_loss, v_acc):
    # 1. 接收返回的历史记录
    _, t_loss, t_acc, v_loss, v_acc = train_model(MOTH_model, dataloaders, criterion, optimizer_ft, scheduler,
                                                  num_epochs=25)
    # 2. 绘制曲线
    epochs = range(1, len(t_loss) + 1)

    plt.figure(figsize=(12, 5))

    # 绘制 Loss 曲线
    # 创建一个 1 行 2 列的子图，并选择第 1 个子图进行绘制
    plt.subplot(1, 2, 1)

    # 绘制训练集的 Loss 曲线，使用蓝色圆点线条表示
    plt.plot(epochs, t_loss, 'bo-', label='Training Loss')

    # 绘制验证集的 Loss 曲线，使用红色圆点线条表示
    plt.plot(epochs, v_loss, 'ro-', label='Validation Loss')

    # 设置子图的标题，描述曲线的含义
    plt.title('Training and Validation Loss with dual model fusion')

    # 设置 x 轴标签，表示横轴为训练的轮数（Epochs）
    plt.xlabel('Epochs')

    # 绘制 Accuracy 曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, t_acc, 'bo-', label='Training Acc')
    plt.plot(epochs, v_acc, 'ro-', label='Validation Acc')
    plt.title('Training and Validation Accuracy with dual model fusion')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.suptitle("Training and Validation Curves for Dual_Model_Fusion_v2_03 \n \
                            with lr=0.007")
    plt.show()

#主函数
if __name__ == "__main__":

    feature_extract = True
    MOTH_model = DualModelFusion(num_classes=len(class_names))
    MOTH_model = MOTH_model.to(device)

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
    optimizer_ft = optim.Adam(params_to_update, lr=0.007, weight_decay=1e-4, betas=(0.9, 0.999))
    scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)

    _, t_loss, t_acc, v_loss, v_acc = train_model(MOTH_model, dataloaders, criterion, optimizer_ft, scheduler,
                                                  num_epochs=25)
    draw_history(t_loss, t_acc, v_loss, v_acc)
    torch.save(MOTH_model.state_dict(), "dual_model_fusion_v2_03.pth")