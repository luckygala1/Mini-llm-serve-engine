from pathlib import Path
from safetensors.torch import load_file


def load_qwen2_weights(model, model_path):
    root = Path(model_path)
    weight_files = sorted(root.glob('model*.safetensors'))
    if not weight_files:
        raise FileNotFoundError(f'No model*.safetensors in {root}')
    state_dict = {}
    for filename in weight_files:
        state_dict.update(load_file(str(filename), device='cpu'))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = set(missing)
    if getattr(model.config, 'tie_word_embeddings', False):
        missing -= {'lm_head.weight'}
    if missing or unexpected:
        raise RuntimeError(f'Checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}')
    return model
