import numpy as np
import torch
import os

class EarlyStopping:
    """Early stops the training if validation metric doesn't improve after a given patience."""
    def __init__(self, patience=50, verbose=False, delta=0, run_name="default", mode="max"):
        """
        Args:
            patience (int): How long to wait after last time validation metric improved.
            verbose (bool): If True, prints a message for each validation metric improvement.
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
            run_name (str): Run name for the checkpoint.
            mode (str): 'max' or 'min'. If 'max', we stop when metric stops increasing.
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_metric_min = np.Inf if mode == "min" else -np.Inf
        self.delta = delta
        self.mode = mode
        self.run_name = run_name

    def __call__(self, val_metric, benchmark_run, epoch, logger):
        score = val_metric if self.mode == "max" else -val_metric

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_metric, benchmark_run, epoch, logger)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_metric, benchmark_run, epoch, logger)
            self.counter = 0

    def save_checkpoint(self, val_metric, benchmark_run, epoch, logger):
        '''Saves model when validation metric improves.'''
        if self.verbose:
            print(f'Validation metric improved ({self.val_metric_min:.6f} --> {val_metric:.6f}). Saving model...')
        
        from coralscapesScripts.logger import save_model_checkpoint
        save_model_checkpoint(benchmark_run, epoch, 0.0, 0.0, val_metric, 0.0, logger, final_checkpoint=False, is_best=True)
        self.val_metric_min = val_metric
