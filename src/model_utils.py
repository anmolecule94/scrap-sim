import torch
import torch.nn as nn
import torchvision.models as models

def get_resnet18(num_classes, pretrained=True):
    model = models.resnet18(pretrained=pretrained)
    # Replace final fc
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

def save_checkpoint(model, path):
    torch.save(model.state_dict(), path)

def load_checkpoint(model, path, map_location=None):
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state)
    return model
