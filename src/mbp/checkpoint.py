from dataclasses import asdict, fields
from pathlib import Path
import os

import torch

from .config import WaveFunctionConfig
from .wavefunction import WaveFunction

def save_checkpoint(
    path: str,
    wf: WaveFunction,
    optimizer: torch.optim,
    wf_cfg: WaveFunctionConfig,
    epochs: int,
    metrics=None
) -> bool:

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try: 
        torch.save(
            {
                "model_state": wf.state_dict(),
                "optimizer_type": type(optimizer).__name__,
                "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
                "wf_cfg": asdict(wf_cfg),
                "epoch": epochs,
                "metrics": metrics or {},

            },
            tmp_path,
        )
        os.replace(tmp_path, path)  # atomic write to expected file name
        return True
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        print(f"❌ Error saving checkpoint: {e}")
        return False

def load_checkpoint(
    path: str,
    device="cpu"
):
    try:
        checkpoint = torch.load(path, map_location=device)
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        # use below to stop
        #raise RuntimeError(f"Error loading checkpoint '{path}'") from e

    # use this one line for simple load / no unexpected attributes
    #wf_cfg = WaveFunctionConfig(**checkpoint["wf_cfg"])
    
    # use below to avoid crashes with incorrect attributes
    valid_keys = {f.name for f in fields(WaveFunctionConfig)}
    saved_cfg = checkpoint["wf_cfg"]
    ignored = set(saved_cfg) - valid_keys
    if ignored:
        print(
            f"Warning: Ignoring obsolete checkpoint config keys: {sorted(ignored)}"
        )
    wf_cfg =  WaveFunctionConfig(
        **{k: v for k, v in saved_cfg.items() if k in valid_keys}
    )

    return wf_cfg, checkpoint

def resolve_state_dict(model, checkpoint_state):
    model_state = model.state_dict()

    compatible = {}
    skipped = []

    for k, v in checkpoint_state.items():
        if k in model_state and model_state[k].shape == v.shape:
            compatible[k] = v
        else:
            skipped.append(
                (
                    k, tuple(v.shape), tuple(model_state[k].shape)
                    if k in model_state else None
                )
            )

    new_tensors = [
        k for k in model_state.keys()
        if k not in checkpoint_state
    ]

    model_state.update(compatible)
    model.load_state_dict(model_state)

    print("    State resolved:")
    print(f"    Loaded {len(compatible)} tensors")
    print(f"    Skipped {len(skipped)} tensors")
    for item in skipped:
        print("        skipped:", item)

    print(f"    Added {len(new_tensors)} new tensors")
    for item in new_tensors:
        print("        added:", item)
