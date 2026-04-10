import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallMapNet(nn.Module):
    def __init__(self):
        super(SmallMapNet, self).__init__()
        # Encoder : Extraction des traits (Convolutional Layers)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        # Decoder : Reconstruction vers une heatmap 128x128
        self.fc1 = nn.Linear(128 * 16 * 16, 512) # Ajusté selon l'input par défaut
        self.fc_heatmap = nn.Linear(512, 128 * 128)

    def forward(self, x):
        # On force le redimensionnement en 128x128 en entrée pour la consistance
        x = F.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False)
        
        x = self.pool(F.relu(self.conv1(x))) # 64x64
        x = self.pool(F.relu(self.conv2(x))) # 32x32
        x = self.pool(F.relu(self.conv3(x))) # 16x16
        
        x = x.view(-1, 128 * 16 * 16)
        x = F.relu(self.fc1(x))
        heatmap = torch.sigmoid(self.fc_heatmap(x))
        
        return heatmap.view(-1, 128, 128)