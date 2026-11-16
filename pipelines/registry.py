from pipelines import cnn, lineal, mlp

PIPELINES = {
    "lineal": lineal.run,
    "mlp": mlp.run,
    "cnn": cnn.run,
}


def get_pipeline(model_type: str):
    if model_type not in PIPELINES:
        raise ValueError(f"Modelo no soportado: {model_type}")
    return PIPELINES[model_type]
