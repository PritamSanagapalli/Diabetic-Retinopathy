import torch
import torch.nn as nn
from torchvision import models

class DiabeticRetinopathyEnsemble(nn.Module):
    def __init__(self, num_classes=5):
        super(DiabeticRetinopathyEnsemble, self).__init__()
        
        # Initialize base models
        self.resnet50 = models.resnet50(pretrained=True)
        self.resnet152v2 = models.resnet152(pretrained=True)
        self.vgg16 = models.vgg16(pretrained=True)
        self.vgg19 = models.vgg19(pretrained=True)
        self.densenet = models.densenet121(pretrained=True)
        
        # Modify the final layers of each model with dropout and batch normalization
        in_features_resnet50 = self.resnet50.fc.in_features
        in_features_resnet152 = self.resnet152v2.fc.in_features
        in_features_vgg16 = self.vgg16.classifier[6].in_features
        in_features_vgg19 = self.vgg19.classifier[6].in_features
        in_features_densenet = self.densenet.classifier.in_features
        
        self.resnet50.fc = nn.Sequential(
            nn.BatchNorm1d(in_features_resnet50),
            nn.Dropout(0.3),
            nn.Linear(in_features_resnet50, num_classes)
        )
        
        self.resnet152v2.fc = nn.Sequential(
            nn.BatchNorm1d(in_features_resnet152),
            nn.Dropout(0.3),
            nn.Linear(in_features_resnet152, num_classes)
        )
        
        self.vgg16.classifier[6] = nn.Sequential(
            nn.BatchNorm1d(in_features_vgg16),
            nn.Dropout(0.3),
            nn.Linear(in_features_vgg16, num_classes)
        )
        
        self.vgg19.classifier[6] = nn.Sequential(
            nn.BatchNorm1d(in_features_vgg19),
            nn.Dropout(0.3),
            nn.Linear(in_features_vgg19, num_classes)
        )
        
        self.densenet.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features_densenet),
            nn.Dropout(0.3),
            nn.Linear(in_features_densenet, num_classes)
        )
        
        # Ensemble weights (learnable parameters)
        self.ensemble_weights = nn.Parameter(torch.ones(5) / 5)
        self.softmax = nn.Softmax(dim=0)
        
    def forward(self, x):
        # Get predictions from each model
        resnet50_out = self.resnet50(x)
        resnet152_out = self.resnet152v2(x)
        vgg16_out = self.vgg16(x)
        vgg19_out = self.vgg19(x)
        densenet_out = self.densenet(x)
        
        # Normalize ensemble weights
        weights = self.softmax(self.ensemble_weights)
        
        # Weighted sum of predictions
        ensemble_out = (weights[0] * resnet50_out +
                       weights[1] * resnet152_out +
                       weights[2] * vgg16_out +
                       weights[3] * vgg19_out +
                       weights[4] * densenet_out)
        
        return ensemble_out

    def get_ensemble_weights(self):
        """Returns the normalized weights of each model in the ensemble"""
        return self.softmax(self.ensemble_weights).detach().cpu().numpy()