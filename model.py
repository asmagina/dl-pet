import torch
import torch.nn as nn

class DoubleConv(nn.Module): 
    def __init__(self, in_ch, out_ch):
        super().__init__()
        p = 0.2
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )
    
    def forward(self, x):
        return self.conv(x)
    

class UNetModel(nn.Module):
    def __init__(self, num_channels: int, num_classes: int):
        super().__init__()
        
        self.conv1 = DoubleConv(num_channels, 64)
        self.down1 = nn.MaxPool2d(2)
        
        self.conv2 = DoubleConv(64, 128)
        self.down2 = nn.MaxPool2d(2)
        
        self.conv3 = DoubleConv(128, 256)
        
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride = 2)
        self.conv4 = DoubleConv(256, 128)
        
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride = 2)
        self.conv5 = DoubleConv(128, 64)
        
        self.out = nn.Conv2d(64, num_classes, 3, padding=1)       
    
    
    def forward(self, x):
        x1 = self.conv1(x)
        
        x2 = self.down1(x1)
        x2 = self.conv2(x2)
        
        x3 = self.down2(x2)
        x3 = self.conv3(x3)
        
        x = self.up1(x3)
        x = torch.cat([x, x2], dim=1)
        x = self.conv4(x)
        
        x = self.up2(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv5(x)
        
        return self.out(x)
        