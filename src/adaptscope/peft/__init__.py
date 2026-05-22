"""PEFT planning and training API."""

from adaptscope.peft.rank_allocator import build_reg_peft_plan


def train_peft(*args, **kwargs):
    from adaptscope.train.trainer import train_peft as _train_peft

    return _train_peft(*args, **kwargs)

__all__ = ["build_reg_peft_plan", "train_peft"]
