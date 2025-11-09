import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import time
from collections import OrderedDict

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"正在使用的设备: {device}")

class BasicBlock(nn.Module):
    "ResNet-18"
    expansion=1
    def __init__(self,in_channels,out_channels,stride=1,downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1=nn.Conv2d(in_channels,out_channels,kernel_size=3,stride=stride, padding=1, bias=False)
        self.bn1=nn.BatchNorm2d(out_channels)
        self.conv2=nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=1, padding=1, bias=False)
        self.bn2=nn.BatchNorm2d(out_channels)
        self.downsample=downsample
        self.relu=nn.ReLU()

    def forward(self, x):
        identity=x 
        out=self.relu(self.bn1(self.conv1(x)))
        out=self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity=self.downsample(x)
        out+=identity # 残差相加：F(x) + x
        out=self.relu(out)
        return out

class PlainBlock(nn.Module):
    " 与 BasicBlock 结构相同，但没有残差连接 (Plain Net 结构) "
    expansion = 1
    def __init__(self, in_channels,out_channels,stride=1,downsample=None):
        super(PlainBlock, self).__init__()
        self.conv1=nn.Conv2d(in_channels, out_channels,kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1=nn.BatchNorm2d(out_channels)
        self.conv2=nn.Conv2d(out_channels, out_channels,kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2=nn.BatchNorm2d(out_channels)
        self.relu=nn.ReLU()

    def forward(self, x):
        out=self.relu(self.bn1(self.conv1(x)))
        out=self.bn2(self.conv2(out))
        # 没有out+=identity
        out=self.relu(out)
        return out

class Bottleneck(nn.Module):
    " ResNet-50"
    expansion = 4 # 通道数扩展比例为 4
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        # 1x1 卷积：降维 (out_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        # 3x3 卷积：特征提取 (步长可变)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 1x1 卷积：升维 (out_channels * 4)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU()
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResNetBase(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNetBase, self).__init__()
        self.in_channels = 64
        self.block = block
    
        # 1. 初始层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        
        # 2. 构建 Stage
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        # 3. 分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * self.block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, 
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        
        for i in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels, 1, None)) 
            
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out

def ResNet18():
    return ResNetBase(BasicBlock, [2, 2, 2, 2],num_classes=100)

def ResNet50():
    return ResNetBase(Bottleneck, [3, 4, 6, 3],num_classes=100)

def PlainNet18():
    net = ResNetBase(PlainBlock, [2, 2, 2, 2],num_classes=100)
    return net


# --- 4. 数据加载 (Data Loading) ---

#print("\n正在下载/加载 CIFAR-10 数据集...")
# 定义数据预处理（加入数据增强）
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4), 
    transforms.RandomHorizontalFlip(),    
    transforms.ToTensor(),                
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), 
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])


print("\n正在下载/加载 CIFAR-100 数据集...")
# CIFAR-100 类别更复杂，使用它来区分模型性能
# 下载并加载训练集和测试集
# 注意：使用 CIFAR100 而不是 CIFAR10
trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_train)
# 保持 batch_size 不变
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=16)

testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)
# 保持 batch_size 不变
testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=16)

classes = [f'class_{i}' for i in range(100)] 
print("CIFAR-100 数据集加载完成。")


#trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
#trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
#estset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
#testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
#print("数据集加载完成。")


# --- 5. 训练/测试核心逻辑 (Training/Testing Functions) ---

def run_experiment(model_name, net, num_epochs=200):
    """ 运行一个模型的训练和测试，返回最终准确率和耗时 """
    print(f"\n======== {model_name} 实验开始 ========")
    net.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

    best_acc = 0
    start_time = time.time()
    scheduler= optim.lr_scheduler.StepLR(optimizer,step_size=50,gamma=0.1)
    def train():
        net.train()
        train_loss = 0
        correct = 0
        total = 0
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        return 100. * correct / total

    def test():
        net.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = net(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        return 100. * correct / total

    for epoch in range(num_epochs):
        train_acc = train()
        scheduler.step()
        test_acc = test()
        
        if test_acc > best_acc:
            best_acc = test_acc
            
        print(f"Epoch {epoch+1}/{num_epochs} - Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")

    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"======== {model_name} 实验结束，总耗时: {total_time:.2f}s ========")
    return best_acc, total_time


# --- 6. 主运行逻辑 (Main Execution) ---

if __name__ == '__main__':
    # 实例化三种模型
    models = OrderedDict([
        ("PlainNet18 (无残差)", PlainNet18()),
        ("ResNet18 (残差)", ResNet18()),
        ("ResNet50 (深度残差)", ResNet50()),
    ])

    results = {}
    NUM_EXPERIMENT_EPOCHS = 200

    for model_name, model_net in models.items():
        # 为每个模型独立运行训练
        best_acc, total_time = run_experiment(model_name, model_net, NUM_EXPERIMENT_EPOCHS)
        results[model_name] = {"Accuracy": best_acc, "Time": total_time}

    # 打印最终对比结果
    print("\n\n=============== 实验对比结果 ================")
    print(f"训练总轮次 (Epochs): {NUM_EXPERIMENT_EPOCHS}")
    print("-------------------------------------------------")
    print(f"| {'模型名称':<15} | {'最佳准确率 (%)':<15} | {'总耗时 (s)':<10} |")
    print("|" + "-"*17 + "|" + "-"*17 + "|" + "-"*12 + "|")
    for name, res in results.items():
        print(f"| {name:<15} | {res['Accuracy']:<15.2f} | {res['Time']:<10.2f} |")
    print("-------------------------------------------------")