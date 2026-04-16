import torch
from torch import nn

class ResNet(nn.Module):
    def __init__(self, n=2, num_filters=32, d1=64, d2=64):
        super().__init__()
        
        # 初始卷积层
        self.c1 = nn.Conv1d(
            in_channels=4,  
            out_channels=num_filters, 
            kernel_size=1, 
            padding=0,
            bias=False
        )
        self.bn1 = nn.BatchNorm1d(num_filters)
        self.relu = nn.ReLU()
        
        # 残差塔：n个残差块，每个块2层卷积
        self.res_tower = self._make_res_blocks(n, num_filters)
        
        # 预测头
        self.flatten = nn.Flatten()
        self.d1 = nn.Linear(num_filters * 32, d1, bias=False)
        self.bn2 = nn.BatchNorm1d(d1)
        self.d2 = nn.Linear(d1, d2, bias=False)
        self.bn3 = nn.BatchNorm1d(d2)
        self.d3 = nn.Linear(d2, 2)
        self.sigmoid = nn.Sigmoid()

    # 残差块：2层卷积
    class ResNetBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm1d(channels)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm1d(channels)
            self.relu = nn.ReLU()

        def forward(self, x):
            shortcut = x
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            out = self.conv2(out)
            out = self.bn2(out)
            out = self.relu(out)
            out = out + shortcut
            return out

    def _make_res_blocks(self, n, channels):
        blocks = []
        for _ in range(n):
            blocks.append(self.ResNetBlock(channels))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.c1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.res_tower(x)
        x = self.flatten(x)
        x = self.d1(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.d2(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.d3(x)
        x = self.sigmoid(x)
        return x


# 测试模型结构
if __name__=="__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    model = ResNet(2).to(device)
    # 测试输入：(batch, 4, 32)
    test_input = torch.randn(4, 4, 32).to(device)
    output = model(test_input)
    print(f"输入shape: {test_input.shape}")
    print(f"输出shape: {output.shape}")