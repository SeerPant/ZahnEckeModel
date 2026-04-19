#importing neural network modules
import torch.nn as nn 
#for pre-defined architectures
from torchvision import models 

class ZahnEckeClassifier(nn.Module):
    def __init__(self, num_classes=5):
        #initializing the parent class (nn.module)
        super().__init__()
        #weights are set to none because we are loading our own weights, not image net's
        _resnet = models.resnet50(weights = None)
        #Wrapping all the layerrs except for the final layer of resnet
        self.backbone = nn.Sequential(*list(_resnet.children())[:-1])
        #custom head of the model
        self.classifier = nn.Sequential(
            nn.Flatten(), #converting into 1D vector with 2048 values
            nn.Dropout(0.5), 
            nn.Linear(2048,512), #compressing 2048 feaatures to 512 concepts
            nn.ReLU(), 
            nn.Dropout(0.3),#dropping 30% of 512 features 
            nn.Linear(512,num_classes)#mapping to 5 categories

        )
    
    #forward pass 
    def forward(self,x):
        features = self.backbone(x)
        return self.classifier(features)
    
    #freezing backbone for transfer learning 
    def freze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False #not changing the gradients for backbone layers 
    
    def unfreeze_backbone(self):
        for param in self.backbone.parameters(): 
            param.requires_grad = True #unfreezing the backbone


