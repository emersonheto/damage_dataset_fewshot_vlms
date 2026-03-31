import torch


def get_device(device_arg='auto'):
    """
    Auto-detect best available device.
    Priority: CUDA > MPS > CPU

    Args:
        device_arg: 'auto', 'cuda', 'mps', or 'cpu'

    Returns:
        Device string: 'cuda', 'mps', or 'cpu'
    """
    if device_arg == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        elif torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    elif device_arg == 'cuda' and torch.cuda.is_available():
        return 'cuda'
    elif device_arg == 'mps' and torch.backends.mps.is_available():
        return 'mps'
    else:
        # Fallback to CPU if requested device not available
        if device_arg in ['cuda', 'mps']:
            print(f"Warning: {device_arg.upper()} not available, falling back to CPU")
        return 'cpu'


def get_device_type_for_amp(device):
    """
    Get device_type for torch.amp.autocast.

    Note: MPS uses 'cpu' device_type (PyTorch limitation).

    Args:
        device: Device string ('cuda', 'mps', 'cpu')

    Returns:
        Device type for autocast: 'cuda' or 'cpu'
    """
    return 'cuda' if device == 'cuda' else 'cpu'


def should_use_grad_scaler(device):
    """
    Check if GradScaler should be used.

    Note: GradScaler is only supported on CUDA, not MPS.

    Args:
        device: Device string ('cuda', 'mps', 'cpu')

    Returns:
        bool: True if GradScaler should be used
    """
    return device == 'cuda'


def move_to_device(obj, device):
    """
    Move tensor or module to device, handling MPS properly.

    Args:
        obj: Tensor or nn.Module
        device: Device string ('cuda', 'mps', 'cpu')

    Returns:
        Object moved to device
    """
    if hasattr(obj, 'to'):
        return obj.to(device)
    return obj
