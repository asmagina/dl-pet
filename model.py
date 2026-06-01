import torch
import torch.nn as nn

class DoubleConv(nn.Module): 
    def __init__(self, in_ch, out_ch):
        super.__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_ch, out_ch, padding=1),
            nn.RelU()
        )
    
    def forward(self, x):
        return self.conv(x)
    

class UNetModel(nn.Module):
    def __init__(self, num_channels: int, num_classes: int):
        super.__init__()
        
        self.conv1 = DoubleConv(1, 64)
        self.down1 = MaxPool2d(2)
        
        self.conv2 = DoubleConv(64, 128)
        self.down2 = MaxPool2d(2)
        
        self.conv3 = DoubleConv(128, 256)
        
        self.up1 = Upsample(scale_factor=2, model='bilinear', align_corners=True)
        self.conv4 = DoubleConv(256, 128)
        
        self.up2 = Upsample(scale_factor=2, model='bilinear', align_corners=True)
        self.conv5 = DoubleConv(128, 64)
        
        self.out = Conv2d(64, 1, padding=1)       
    
    
    def forward(self, x):
        x1 = self.conv1(x)
        
        x2 = self.down1(x1)
        x2 = self.conv2(x2)
        
        x3 = self.down2(x2)
        x3 = self.conv3(x3)
        
        x = self.up1(x3)
        x = torch.cat([x2, x], dim=1)
        x = self.conv4(x)
        
        x = self.up2(x)
        x = torch.cat([x1, x], dim=1)
        x = self.conv5(x)
        
        return self.out(x)
        