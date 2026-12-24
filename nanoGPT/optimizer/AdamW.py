import inspect

import torch


def build_optimizer(param_groups, learning_rate, betas, device_type):
    fused_available = "fused" in inspect.signature(
        torch.optim.AdamW
    ).parameters

    use_fused = fused_available and device_type == "cuda"
    extra_args = {"fused": True} if use_fused else {}

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=learning_rate,
        betas=betas,
        **extra_args,
    )

    print(f"using fused AdamW: {use_fused}")

    return optimizer