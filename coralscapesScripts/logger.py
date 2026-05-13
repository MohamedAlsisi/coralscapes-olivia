import numpy as np 

import torch 

import wandb
import os 
import json 
import time

from coralscapesScripts.visualization import denormalize_image, color_label, color_correctness
import matplotlib.pyplot as plt
import seaborn as sns

class Logger:
    def __init__(self, project, benchmark_run, config = None, log_epochs = 5, log_epochs_per_class = 25, log_checkpoint = 50, checkpoint_dir = ".", group = None, tags = None):
        self.config = config
        self.log_epochs = log_epochs
        self.log_epochs_per_class = log_epochs_per_class
        self.log_checkpoint = log_checkpoint
        self.checkpoint_dir = checkpoint_dir
        if(project is not None):
            # Use WANDB_DIR env var to redirect local run files away from ~/
            # Set WANDB_DIR in your SLURM scripts to a path on project storage.
            wandb_dir = os.environ.get("WANDB_DIR", ".")
            os.makedirs(wandb_dir, exist_ok=True)
            self.logger = wandb.init(
                project=project,
                name=benchmark_run.run_name,
                config=config,
                group=group,
                tags=tags,
                dir=wandb_dir,
            )
            self.logger.config.update({"N_classes": benchmark_run.N_classes})
        else:
            self.logger = None

    def log(self, log_dict, step):
        if(self.logger is not None):
            self.logger.log(log_dict, step = step)

    def log_image_predictions(self, image, label, pred, epoch, split = "train"):
        """
        Evaluates the given model using the provided dataloader and computes the metrics.
        Args:
            dataloader (torch.utils.data.DataLoader): DataLoader providing the validation data.
            model (torch.nn.Module): The model to be evaluated.
        Returns:
            dict: A dictionary containing the computed metric results.
        Notes:
            - The model is set to evaluation mode during the evaluation process.
            - The data is transferred to the appropriate device before making predictions.
            - The predictions are obtained by applying argmax on the model outputs.
            - The metrics are updated and computed based on the predictions and true labels.
        """
        
        if(self.logger is not None):
            log_dict = None
                                
            image = denormalize_image(image).transpose(1,2,0)
            correctness = color_correctness(label, pred)

            label = color_label(label)/255.
            pred = color_label(pred)/255.

            if(image.shape[-2:] == label.shape[-2:]):
                log_dict = {
                    f"{split}/imgs/image": wandb.Image(image, caption="Image"),
                    f"{split}/imgs/label": wandb.Image(0.4 * image/255. + 0.6 * label, caption="Label"),
                    f"{split}/imgs/prediction": wandb.Image(0.4 * image/255. + 0.6 * pred, caption="Prediction"),
                    f"{split}/imgs/correctness": wandb.Image(0.4 * image/255. + 0.6 * correctness, caption="Correctness"),
                        }
            else:
                log_dict = {
                    f"{split}/imgs/image": wandb.Image(image, caption="Image"),
                    f"{split}/imgs/label": wandb.Image(0.6 * label, caption="Label"),
                    f"{split}/imgs/prediction": wandb.Image(0.6 * pred, caption="Prediction"),
                    f"{split}/imgs/correctness": wandb.Image(0.6 * correctness, caption="Correctness"),
                        }
            self.logger.log(log_dict, step=epoch)

    def log_gpu_memory(self, step):
        if self.logger is not None and torch.cuda.is_available():
            max_mem = torch.cuda.max_memory_allocated() / (1024**3)
            self.logger.log({"hardware/gpu_max_memory_allocated_gb": max_mem}, step=step)

    def log_lr(self, optimizer, step):
        if self.logger is not None:
            lrs = {f"train/lr_group_{i}": param_group['lr'] for i, param_group in enumerate(optimizer.param_groups)}
            self.logger.log(lrs, step=step)

    def log_per_class_metrics(self, iou_array, f1_array, class_names, step, split="validation"):
        if self.logger is not None:
            data = []
            for i, (iou, f1) in enumerate(zip(iou_array, f1_array)):
                if i == 0: continue # Skip unlabeled/ignore_index
                val_iou = float(iou) if not np.isnan(iou) else 0.0
                val_f1 = float(f1) if not np.isnan(f1) else 0.0
                data.append([class_names[i], val_iou, val_f1])
                self.logger.log({f"{split}/class_{class_names[i]}/iou": val_iou,
                                 f"{split}/class_{class_names[i]}/f1": val_f1}, step=step)
            table = wandb.Table(data=data, columns=["Class", "IoU", "F1"])
            self.logger.log({f"{split}/per_class_metrics": table}, step=step)

    def log_confusion_matrix(self, conf_matrix, class_names, step, split="validation"):
        if self.logger is not None:
            # We plot the normalized confusion matrix as an image to avoid expanding millions of pixels
            plt.figure(figsize=(15, 12))
            # Normalize by row (true class)
            row_sums = conf_matrix.sum(axis=1, keepdims=True).astype(np.float64)
            norm_conf = np.divide(conf_matrix.astype(np.float64), row_sums, out=np.zeros_like(conf_matrix, dtype=np.float64), where=row_sums!=0)
            
            # Drop index 0 to ignore "unlabeled"
            sns.heatmap(norm_conf[1:, 1:], xticklabels=class_names[1:], yticklabels=class_names[1:], cmap="Blues", annot=False)
            plt.title("Confusion Matrix")
            plt.ylabel("True Class")
            plt.xlabel("Predicted Class")
            plt.tight_layout()
            self.logger.log({f"{split}/confusion_matrix": wandb.Image(plt)}, step=step)
            plt.close()

    def check_plateau_alert(self, val_iou_history, step):
        if self.logger is not None and len(val_iou_history) >= 10:
            last_10 = val_iou_history[-10:]
            previous_best = max(val_iou_history[:-10]) if len(val_iou_history) > 10 else 0
            if max(last_10) <= previous_best:
                wandb.alert(
                    title="Validation Plateau Alert",
                    text=f"Validation mIoU hasn't improved in 10 epochs. Max over last 10 is {max(last_10):.4f}.",
                    level=wandb.AlertLevel.WARN
                )

    def log_test_results_table(self, iou_array, f1_array, class_names, step):
        if self.logger is not None:
            data = []
            for i, (iou, f1) in enumerate(zip(iou_array, f1_array)):
                if i == 0: continue
                val_iou = float(iou) if not np.isnan(iou) else 0.0
                val_f1 = float(f1) if not np.isnan(f1) else 0.0
                data.append([class_names[i], val_iou, val_f1])
            table = wandb.Table(data=data, columns=["Class", "IoU", "F1"])
            self.logger.log({"test_final_results_table": table}, step=step)

def save_benchmark_run(benchmark_run, benchmark_metrics):
    """
    Save the attributes of a benchmark run and its metrics to a JSON file.
    Args:
        benchmark_run (object): An object containing the attributes of the benchmark run.
            Expected attributes:
                - run_name (str): The name of the benchmark run.
                - model_name (str): The name of the model used in the benchmark run.
                - N_classes (int): The number of classes in the dataset.
                - device (str): The device used for the benchmark run (e.g., 'cpu' or 'cuda').
                - training_hyperparameters (str): The hyperparameters used for training.
        benchmark_metrics (dict): A dictionary containing the metrics of the benchmark run.
            Expected keys:
                - validation_loss (float): The validation loss.
                - validation_mean_iou (float): The mean Intersection over Union (IoU) on the validation set.
                - validation_mean_accuracy (float): The accuracy on the validation set.
                - best_epoch (int): The epoch number with the best performance.
    Returns:
        None
    """

    benchmark_run_attributes = {
        'run_name': benchmark_run.run_name,
        'model_name': benchmark_run.model_name,
        'N_classes': int(benchmark_run.N_classes),
        'device': str(benchmark_run.device),
        'training_hyperparameters': str(benchmark_run.training_hyperparameters),
        "validation_loss": str(np.round(benchmark_metrics["validation_loss"], 3)),
        "validation_mean_iou": str(np.round(benchmark_metrics["validation_mean_iou"], 3)),
        "validation_mean_accuracy": str(np.round(benchmark_metrics["validation_mean_accuracy"], 3)),
        "best_epoch": int(benchmark_metrics["best_epoch"])
        }
    
    # Create directory if it does not exist
    if not os.path.exists('benchmark_run_results'):
        os.makedirs('benchmark_run_results')
    # Save attributes to a JSON file
    with open(f'benchmark_run_results/{benchmark_run.run_name}.json', 'w') as json_file:
        json.dump(benchmark_run_attributes, json_file, indent=4)

def save_model_checkpoint(benchmark_run, epoch, loss, vloss, val_mean_iou, val_mean_accuracy, logger, final_checkpoint = False, is_best = False):
    timestamp = time.strftime('%Y%m%d%H')

    checkpoint = {
        # Model and training state
        "model_state_dict": benchmark_run.model.state_dict(),
        "optimizer_state_dict": benchmark_run.optimizer.state_dict(),
        "scheduler_state_dict": benchmark_run.scheduler.state_dict() if hasattr(benchmark_run, 'scheduler') else None,
        "epoch": epoch,
        
        # Performance metrics
        "loss": loss,
        "val_metrics": {
            "validation_loss": vloss,
            "validation_mean_iou": val_mean_iou,
            "validation_mean_accuracy": val_mean_accuracy,
        },
        
        # Additional metadata (optional)
        "timestamp": timestamp
    }    
    
    model_path = f'{logger.checkpoint_dir}/model_checkpoints/{benchmark_run.run_name}/model_{timestamp}'
    if(epoch%logger.log_checkpoint==0 and epoch>0):
        model_path = f'{logger.checkpoint_dir}/model_checkpoints/{benchmark_run.run_name}/model_epoch{epoch}'
    if(final_checkpoint):
        model_path = f'{logger.checkpoint_dir}/model_checkpoints/{benchmark_run.run_name}/model_epoch{epoch}_final'
    if is_best:
        model_path = f'{logger.checkpoint_dir}/model_checkpoints/{benchmark_run.run_name}/model_best'

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(checkpoint, model_path)
    
    if is_best and logger and logger.logger is not None:
        try:
            artifact = wandb.Artifact(f"best_model_{benchmark_run.run_name}", type="model")
            artifact.add_file(model_path)
            logger.logger.log_artifact(artifact, aliases=["best"])
        except Exception as e:
            print("Failed to log artifact to WandB:", e)
