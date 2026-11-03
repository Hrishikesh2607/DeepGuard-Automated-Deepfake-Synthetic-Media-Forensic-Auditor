import timm

def build_model(pretrained=True, drop_rate=0.3):
    return timm.create_model("legacy_xception", pretrained=pretrained, 
                             num_classes=1, drop_rate=drop_rate)

def freeze_backbone(model):
    head_ids= {id(p) for p in model.get_classifier().parameters()}
    for p in model.parameters():
        p.requires_grad= id(p) in head_ids

def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad= True