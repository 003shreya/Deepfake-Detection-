import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet
import torch.nn.functional as F

class EfficientNetB4(nn.Module):
    def __init__(self):
        super(EfficientNetB4, self).__init__()
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b4', num_classes=1)
        
    def forward(self, x):
        return self.efficientnet(x)
        
    def get_normalizer(self):
        return lambda x: x

class EfficientNetB4ST(nn.Module):
    def __init__(self):
        super(EfficientNetB4ST, self).__init__()
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b4', num_classes=1)
        
    def forward(self, x):
        return self.efficientnet(x)
        
    def get_normalizer(self):
        return lambda x: x

class EfficientNetAutoAttB4(nn.Module):
    def __init__(self):
        super(EfficientNetAutoAttB4, self).__init__()
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b4', num_classes=1)
        
    def forward(self, x):
        return self.efficientnet(x)
        
    def get_normalizer(self):
        return lambda x: x

class EfficientNetAutoAttB4ST(nn.Module):
    def __init__(self):
        super(EfficientNetAutoAttB4ST, self).__init__()
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b4', num_classes=1)
        
    def forward(self, x):
        return self.efficientnet(x)
        
    def get_normalizer(self):
        return lambda x: x

class Xception(nn.Module):
    def __init__(self):
        super(Xception, self).__init__()
        # Simplified Xception implementation
        self.conv1 = nn.Conv2d(3, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)
        
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 1)
        
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
        
    def get_normalizer(self):
        return lambda x: x

# Alternative: Try this GitHub repository for the original fornet.py
"""
If you want the exact original fornet.py, try this alternative approach:
1. Go to: https://github.com/grip-unina/DeepfakeDetection
2. Click on "Code" button → "Download ZIP"
3. Extract the ZIP file
4. Copy the 'architectures/fornet.py' from the extracted folder to your project
"""

def get_model(model_name):
    """Helper function to get model by name"""
    models = {
        'EfficientNetB4': EfficientNetB4,
        'EfficientNetB4ST': EfficientNetB4ST,
        'EfficientNetAutoAttB4': EfficientNetAutoAttB4,
        'EfficientNetAutoAttB4ST': EfficientNetAutoAttB4ST,
        'Xception': Xception
    }
    return models[model_name]()