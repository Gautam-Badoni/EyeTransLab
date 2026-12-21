
import timm


def build_model(model_key, cfg, num_classes):

    model_name = cfg["models"][model_key]

    model = timm.create_model(
        model_name,
        pretrained=cfg.get("pretrained", True),
        num_classes=num_classes,
        drop_rate=cfg.get("dropout", 0.0)
    )

    return model, model_name
