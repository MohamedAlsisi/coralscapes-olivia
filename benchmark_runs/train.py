import torch 

import albumentations as A

from torch.utils.data import DataLoader
from coralscapesScripts.datasets.dataset import Coralscapes
from coralscapesScripts.datasets.preprocess import get_preprocessor
from coralscapesScripts.datasets.utils import calculate_weights, calculate_inverse_frequency_weights
import os

from coralscapesScripts.segmentation.model import Benchmark_Run
from coralscapesScripts.segmentation.benchmarking import launch_benchmark

from coralscapesScripts.visualization import show_samples

from coralscapesScripts.logger import Logger, save_benchmark_run
from coralscapesScripts.io import setup_config, get_parser, update_config_with_args
import copy

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True

device_count = torch.cuda.device_count()
for i in range(device_count):
    print(f"CUDA Device {i}: {torch.cuda.get_device_name(i)}")
    
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

parser = get_parser()
args = parser.parse_args()

cfg_base_path = '../configs/base.yaml'
cfg = setup_config(args.config, cfg_base_path)
cfg = update_config_with_args(cfg, args)
cfg_logger = copy.deepcopy(cfg)

transforms = {}
for split in cfg.augmentation:
    transforms[split] = A.Compose(
        [
            getattr(A, transform_name)(**transform_params) for transform_name, transform_params
                                                                 in cfg.augmentation[split].items()
        ]
    )

train_dataset = Coralscapes(root = cfg.data.root, split = 'train', transform = transforms["train"])
transform_target = cfg.training.eval.transform_target if cfg.training.eval is not None and cfg.training.eval.transform_target is not None else True
val_dataset = Coralscapes(root = cfg.data.root, split = 'val', transform = transforms["val"], transform_target=transform_target) 
test_dataset = Coralscapes(root = cfg.data.root, split = 'test', transform = transforms["test"], transform_target=transform_target)

train_loader = DataLoader(train_dataset, batch_size=cfg.data.batch_size, shuffle=True, num_workers=2, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=cfg.data.batch_size_eval, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=cfg.data.batch_size_eval, shuffle=False, num_workers=2)

print(len(train_loader), len(val_loader), len(test_loader))


#TODO add arg to use calculate_inverse_frequency_weights if needed later -H
# if cfg.data.get('weight', False):
#     print("Computing Median Inverse Frequency Balancing class weights...")
#     weight = calculate_inverse_frequency_weights(train_dataset).to(device)
#     cfg.training.class_weights = weight
# else:
#     cfg.training.class_weights = None

#TODO Why weight is never used? It is a dead variable even in the original repo -H
#TODO maybe weight should be plumbed into get_loss_fn? -H
weight = calculate_weights(train_dataset).to(device) if(cfg.data.weight) else None #added back calculate_weights -H

benchmark_run = Benchmark_Run(run_name = cfg.run_name, model_name = cfg.model.name, 
                                    N_classes = train_dataset.N_classes, device= device, 
                                    model_kwargs = cfg.model.kwargs,
                                    model_checkpoint = cfg.model.checkpoint,
                                    lora_kwargs = cfg.lora,
                                    training_hyperparameters = cfg.training)

# --- Resume from checkpoint ---
resume_epoch = 0
if cfg.training.get('resume_from', None):
    print(f"Loading checkpoint from: {cfg.training.resume_from}")
    checkpoint = torch.load(cfg.training.resume_from, map_location=device)
    benchmark_run.model.load_state_dict(checkpoint['model_state_dict'])
    benchmark_run.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if hasattr(benchmark_run, 'scheduler') and checkpoint.get('scheduler_state_dict') is not None:
        benchmark_run.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    resume_epoch = checkpoint['epoch'] + 1
    print(f"Resumed from epoch {checkpoint['epoch']}. Starting at epoch {resume_epoch}.")

logger = Logger(
    project = cfg.logger.wandb_project,
    benchmark_run = benchmark_run,
    log_epochs = cfg.logger.log_epochs,
    log_epochs_per_class = cfg.logger.get("log_epochs_per_class", 25),
    config = cfg_logger,
    checkpoint_dir = "/cluster/projects/nn10058k/alsisi/repos/coralscapesScripts/checkpoints",
    group = cfg.logger.get("group", None),
    tags = list(cfg.logger.get("tags", [])) or None,
)

benchmark_run.print_trainable_parameters()

benchmark_metrics = launch_benchmark(train_loader, val_loader, test_loader, benchmark_run, logger = logger, start_epoch=resume_epoch)
save_benchmark_run(benchmark_run, benchmark_metrics)