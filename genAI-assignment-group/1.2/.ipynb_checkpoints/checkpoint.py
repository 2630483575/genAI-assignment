import os
import torch
from torch import nn, optim
from typing import Tuple, Dict, Any

class CheckpointManager:
    """
    A utility class to manage saving and loading of training checkpoints.

    This manager handles the state of the model, optimizer, epoch number,
    and the best validation score achieved so far. It maintains two primary
    checkpoint files:
    1. `last_checkpoint.pt`: Saves the state of the most recent epoch, allowing
       training to be resumed seamlessly.
    2. `best_model.pt`: Saves the state of the model that achieved the best
       validation score, ensuring the best-performing model is always preserved.
    """
    def __init__(self, checkpoint_dir: str):
        """
        Initializes the CheckpointManager.

        Args:
            checkpoint_dir (str): The directory where checkpoints will be saved.
        """
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        print(f"Checkpoint manager initialized. Checkpoints will be saved in: '{self.checkpoint_dir}'")

    def save(self, epoch: int, model: nn.Module, optimizer: optim.Optimizer, best_val_bpd: float, is_best: bool) -> None:
        """
        Saves the current training state to a checkpoint file.

        Args:
            epoch (int): The completed epoch number.
            model (nn.Module): The model to be saved.
            optimizer (optim.Optimizer): The optimizer to be saved.
            best_val_bpd (float): The best validation BPD (bits per dimension) score so far.
            is_best (bool): A flag indicating if the current model is the best one so far.
        """
        state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_bpd': best_val_bpd,
        }

        # Save the latest checkpoint
        last_checkpoint_path = os.path.join(self.checkpoint_dir, 'last_checkpoint.pt')
        torch.save(state, last_checkpoint_path)
        print(f"Epoch {epoch}: Saved latest checkpoint to '{last_checkpoint_path}'")

        # If this is the best model, also save it as the best model
        if is_best:
            best_model_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
            torch.save(state, best_model_path)
            print(f"Epoch {epoch}: New best model saved to '{best_model_path}' with BPD: {best_val_bpd:.4f}")

    def load(self, model: nn.Module, optimizer: optim.Optimizer, device: str) -> Tuple[int, float]:
        """
        Loads the most recent checkpoint to resume training.

        It looks for 'last_checkpoint.pt'. If found, it loads the states into the
        provided model and optimizer. If not found, it returns default values
        to start training from scratch.

        Args:
            model (nn.Module): The model instance to load the state into.
            optimizer (optim.Optimizer): The optimizer instance to load the state into.
            device (str): The device ('cuda' or 'cpu') to map the loaded tensors to.

        Returns:
            A tuple containing:
            - start_epoch (int): The epoch to start training from (e.g., if epoch 5 was
              saved, this will be 6).
            - best_val_bpd (float): The best validation BPD score from the loaded checkpoint.
        """
        checkpoint_path = os.path.join(self.checkpoint_dir, 'last_checkpoint.pt')

        if not os.path.exists(checkpoint_path):
            print("No checkpoint found. Starting training from scratch.")
            return 0, float('inf')

        try:
            # Load the checkpoint, ensuring it's mapped to the correct device
            checkpoint = torch.load(checkpoint_path, map_location=device)

            # Load states
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # The next epoch to start is the one after the saved one
            start_epoch = checkpoint['epoch'] + 1
            best_val_bpd = checkpoint['best_val_bpd']
            
            # Move optimizer states to the correct device
            # This is necessary if resuming on a different device than the one used for saving
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)

            print(f"Successfully loaded checkpoint from '{checkpoint_path}'.")
            print(f"Resuming training from epoch {start_epoch}. Best BPD so far: {best_val_bpd:.4f}")
            
            return start_epoch, best_val_bpd

        except Exception as e:
            print(f"Error loading checkpoint: {e}. Starting training from scratch.")
            return 0, float('inf')

    def load_best_model(self, model: nn.Module, device: str) -> None:
        """
        Loads only the best model's weights for inference or final evaluation.

        Args:
            model (nn.Module): The model instance to load the weights into.
            device (str): The device to map the tensors to.
        """
        best_model_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
        
        if not os.path.exists(best_model_path):
            print(f"Error: Best model checkpoint not found at '{best_model_path}'.")
            return

        try:
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Successfully loaded best model weights from '{best_model_path}'.")
            print(f"Best model achieved BPD: {checkpoint.get('best_val_bpd', 'N/A'):.4f} at epoch {checkpoint.get('epoch', 'N/A')}")
        except Exception as e:
            print(f"Error loading best model weights: {e}")