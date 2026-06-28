import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import os

# --- 设置中文字体 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置黑体
plt.rcParams['axes.unicode_minus'] = False     # 解决负号显示问题

# 确保存档目录存在
os.makedirs('./outputs', exist_ok=True)

# 0. 配置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {device}")

# 1. 数据预处理与加载
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)) 
])

train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

# 中文类名映射
class_names = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车']

# 2. 定义 SimpleCNN (保持结构不变)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(-1, 32 * 8 * 8)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x

# 3. 训练函数
def train_model(model, criterion, optimizer, loader, epochs=20):
    loss_history = []
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(loader)
        loss_history.append(avg_loss)
        print(f"轮次 [{epoch+1}/{epochs}], 损失: {avg_loss:.4f}")
    return loss_history

# ---- 实验 A & B ----
print("\n--- [开始训练结构 A: SimpleCNN] ---")
cnn_model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer_cnn = optim.Adam(cnn_model.parameters(), lr=0.001)
cnn_loss = train_model(cnn_model, criterion, optimizer_cnn, train_loader, epochs=20)

print("\n--- [开始训练结构 B: 预训练 ResNet18 微调] ---")
resnet_model = torchvision.models.resnet18(pretrained=True)
for param in resnet_model.parameters():
    param.requires_grad = False
num_ftrs = resnet_model.fc.in_features
resnet_model.fc = nn.Linear(num_ftrs, 10)
resnet_model = resnet_model.to(device)

optimizer_resnet = optim.Adam(resnet_model.fc.parameters(), lr=0.001)
resnet_loss = train_model(resnet_model, criterion, optimizer_resnet, train_loader, epochs=20)

# 4. 绘制对比 Loss 曲线
plt.figure(figsize=(8, 5))

# 动态获取实际跑了多少轮
epochs_run = len(cnn_loss) 

# 将 range(1, 6) 替换为 range(1, epochs_run + 1)
plt.plot(range(1, epochs_run + 1), cnn_loss, marker='o', label='SimpleCNN (从头训练)')
plt.plot(range(1, epochs_run + 1), resnet_loss, marker='s', label='ResNet18 (预训练微调)')

plt.title("训练损失曲线对比")
plt.xlabel("轮次 (Epoch)")
plt.ylabel("损失值 (Loss)")
plt.legend()
plt.grid(True)
plt.savefig('./outputs/advanced_loss_comparison.png')

# 5. 模型测试评估
def evaluate_model(model, name, cmap):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='macro')
    print(f"\n====== {name} 测试结果 ======")
    print(f"准确率 (Accuracy): {acc:.4f}")
    print(f"宏平均 F1 (Macro-F1): {f1:.4f}")
    
    cm = confusion_matrix(all_targets, all_preds)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(ax=ax, cmap=cmap, xticks_rotation=45)
    plt.title(f"混淆矩阵: {name}")
    plt.tight_layout()
    plt.savefig(f'./outputs/{name.lower().replace(" ", "_")}_cm.png')

evaluate_model(cnn_model, "SimpleCNN", "Blues")
evaluate_model(resnet_model, "ResNet18 预训练模型", "Reds")

# ---- 6. 特征可视化 ----
print("\n正在生成 ResNet18 特征激活热力图...")
resnet_model.eval()
inputs, labels = next(iter(test_loader))
inputs, labels = inputs.to(device), labels.to(device)

feature_maps = []
def hook_fn(module, input, output):
    feature_maps.append(output)

handle = resnet_model.layer4[-1].register_forward_hook(hook_fn)
outputs = resnet_model(inputs)
handle.remove()

fig, axes = plt.subplots(2, 3, figsize=(10, 7))
fig.suptitle("ResNet18 特征激活热力图 (类 Grad-CAM 可视化)", fontsize=14)

for idx in range(6):
    ax = axes[idx//3, idx%3]
    f_map = feature_maps[0][idx].detach().cpu().numpy()
    heatmap = np.mean(f_map, axis=0)
    heatmap = np.maximum(heatmap, 0) 
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)
    heatmap_resized = cv2.resize(heatmap, (32, 32))
    img = inputs[idx].cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img - img.min()) / (img.max() - img.min()) 
    ax.imshow(img)
    ax.imshow(heatmap_resized, cmap='jet', alpha=0.45)
    ax.set_title(f"真实: {class_names[labels[idx].item()]}\n预测: {class_names[torch.argmax(outputs[idx]).item()]}", fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig('./outputs/resnet18_feature_visualization.png')
print("高级特征图可视化已保存至 ./outputs 文件夹。")