import torch 
import numpy as np
import json
import pandas as pd
import os

from torchmetrics.classification import ConfusionMatrix
from torch.utils.data import DataLoader
import albumentations as A

from coralscapesScripts.datasets.dataset import Coralscapes
from coralscapesScripts.datasets.preprocess import get_preprocessor
from coralscapesScripts.segmentation.model import Benchmark_Run
from coralscapesScripts.segmentation.eval import Evaluator
from coralscapesScripts.io import setup_config, get_parser, update_config_with_args

def compute_metrics_from_conf_mat(conf_mat):
    tp = np.diag(conf_mat)
    fp = conf_mat.sum(axis=0) - tp
    fn = conf_mat.sum(axis=1) - tp
    
    iou_per_class = tp / (tp + fp + fn + 1e-10)
    acc_per_class = tp / (tp + fn + 1e-10)
    pixel_counts = conf_mat.sum(axis=1)
    
    valid_classes = (pixel_counts > 0)
    # Ignore index 0 in calculation
    valid_classes[0] = False 
    
    mean_iou = np.mean(iou_per_class[valid_classes])
    total_acc = tp[1:].sum() / (conf_mat[1:].sum() + 1e-10)
    
    return iou_per_class, acc_per_class, pixel_counts, total_acc, mean_iou

def main():
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    parser = get_parser()
    args = parser.parse_args()

    cfg_base_path = '../configs/base.yaml'
    cfg = setup_config(args.config, cfg_base_path)
    cfg = update_config_with_args(cfg, args)

    transforms = {}
    for split in cfg.augmentation:
        transforms[split] = A.Compose(
            [
                getattr(A, transform_name)(**transform_params) for transform_name, transform_params
                                                                     in cfg.augmentation[split].items()
            ]
        )

    transform_target = cfg.training.eval.transform_target if cfg.training.eval is not None and cfg.training.eval.transform_target is not None else True
    test_dataset = Coralscapes(root = cfg.data.root, split = 'test', transform = transforms["test"], transform_target=transform_target)
    test_loader = DataLoader(test_dataset, batch_size=cfg.data.batch_size_eval, shuffle=False, num_workers=2)

    N_classes = test_dataset.N_classes
    id2label = test_dataset.id2label

    benchmark_run = Benchmark_Run(run_name = cfg.run_name, model_name = cfg.model.name, 
                                        N_classes = N_classes, device= device, 
                                        model_kwargs = cfg.model.kwargs,
                                        model_checkpoint = cfg.model.checkpoint,
                                        lora_kwargs = cfg.lora,
                                        training_hyperparameters = cfg.training)
    benchmark_run.model.to(device)

    preprocessor = get_preprocessor(cfg.training.preprocessor) if cfg.training.preprocessor else None

    # Track only Confusion Matrix because it provides exactly what we need for IoU, Acc, and Confusions
    metric_dict = {
        "conf_mat": ConfusionMatrix(task="multiclass", num_classes=N_classes, ignore_index=0).to(device)
    }

    evaluator = Evaluator(N_classes=N_classes, device=device, metric_dict=metric_dict, preprocessor=preprocessor, eval_params=cfg.training.eval)

    print(f"Starting rigorous baseline evaluation of {cfg.run_name} on Coralscapes test set...")
    metrics = evaluator.evaluate_model(test_loader, benchmark_run.model, split="test")

    conf_mat = metrics["conf_mat"]

    print("Computing metrics...")
    iou_per_class, acc_per_class, pixel_counts, total_acc, mean_iou = compute_metrics_from_conf_mat(conf_mat)

    # 1. Build Per-Class Breakdown
    class_results = []
    for cls_id in range(1, N_classes): # Skip 0 (Unlabeled/Ignored)
        pix_count = pixel_counts[cls_id]
        if pix_count > 0:
            class_results.append({
                "class_id": cls_id,
                "label": id2label[cls_id],
                "iou": float(iou_per_class[cls_id]),
                "accuracy": float(acc_per_class[cls_id]),
                "pixel_count": int(pix_count)
            })

    # Sort worst to best IoU
    class_results = sorted(class_results, key=lambda x: x["iou"])

    # 2. Extract Top Confusions
    np.fill_diagonal(conf_mat, 0)
    top_confused = []
    for i in range(1, N_classes):
        for j in range(1, N_classes):
            if conf_mat[i, j] > 0:
                top_confused.append({
                    "true_class": id2label[i],
                    "pred_class": id2label[j],
                    "pixels": int(conf_mat[i, j])
                })
    top_confused = sorted(top_confused, key=lambda x: x["pixels"], reverse=True)[:10]

    # Save to JSON
    out_dir = "../workdir/eval_results"
    os.makedirs(out_dir, exist_ok=True)
    out_json = f"{out_dir}/{cfg.run_name}_baseline_results.json"
    
    final_output = {
        "model": cfg.run_name,
        "Total_Test_Accuracy": float(total_acc),
        "Test_mIoU": float(mean_iou),
        "per_class": class_results,
        "top_10_confusions": top_confused
    }

    with open(out_json, "w") as f:
        json.dump(final_output, f, indent=4)

    # Print Formatted Markdown
    print("\n" + "="*50)
    print(f"  EVALUATION RESULTS: {cfg.run_name}")
    print("="*50)
    print(f"**Test Accuracy:** {total_acc*100:.2f}%")
    print(f"**Test mIoU:** {mean_iou*100:.2f}%\n")
    
    print("### Per-Class Breakdown (Sorted from worst to best mIoU)")
    print("| Class Label | IoU | Accuracy | Pixel Count |")
    print("|-------------|-----|----------|-------------|")
    for cr in class_results:
        print(f"| {cr['label'].ljust(30)} | {cr['iou']*100:5.2f}% | {cr['accuracy']*100:5.2f}% | {cr['pixel_count']} |")
    
    print("\n### Top 10 Most Confused Class Pairs")
    print("| True Class | Predicted As | Misclassified Pixels |")
    print("|------------|--------------|----------------------|")
    for conf in top_confused:
        print(f"| {conf['true_class'].ljust(30)} | {conf['pred_class'].ljust(30)} | {conf['pixels']} |")
        
    print(f"\nFull detailed results saved to {out_json}")

if __name__ == "__main__":
    main()
