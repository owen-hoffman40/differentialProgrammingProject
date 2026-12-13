from torch.utils.data import DataLoader
from dataset import socialNavDataset, train_test_split
from model import temporalPoseEncoder, futureLatentPredictor, waypointHead
import torch
import copy
from pathlib import Path
import wandb
import argparse

@torch.no_grad()
def ema_update(teacher, online_encoder, momentum=0.99):
    for teacher_param, online_parm in zip(teacher.parameters(), online_encoder.parameters()):
        teacher_param.mul_(momentum).add_(online_parm, alpha=1 - momentum)
    return

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument ("--variant", choices=["full", "no_joints", "visual"], default="full")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    splits = train_test_split("/gammascratch/owenhoff/diffProgrammingProject/processed")
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    seed = 42
    torch.manual_seed(seed)
    lambda_jepa = .8
    pose_predictor = futureLatentPredictor().to(device)
    waypoint_head=waypointHead().to(device)
    if args.variant == "visual":
        visual_head = torch.nn.Sequential(torch.nn.Linear(768+2, 256), torch.nn.GELU(), torch.nn.Linear(256, 16),).to(device) # for ablation
        paramaters = visual_head.parameters()
    else:
        paramaters = list(pose_predictor.parameters())+list(waypoint_head.parameters())
    optimizer = torch.optim.AdamW(paramaters, lr=1e-4, weight_decay=1e-4)
    teacher = copy.deepcopy(pose_predictor.poseEncoder)
    teacher.requires_grad_(False)
    teacher.eval()
    pose_predictor.train()
    waypoint_head.train()
    train_dataset = socialNavDataset(splits["train"])
    test_dataset = socialNavDataset(splits["test"])
    val_dataset = socialNavDataset(splits["val"])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    num_epochs = 50
    best_val_error = float("inf")
    checkpoint_root = Path("/gammascratch/owenhoff/diffProgrammingProject/checkpoints")
    checkpoint_dir = checkpoint_root / f"bs{args.batch_size}-seed{seed}" / args.variant
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    run = wandb.init(entity="owenhoff-university-of-maryland3072", project=f"pose-navigation-course", name=f"{args.variant}-bs{args.batch_size}-seed{seed}", config={"epochs": num_epochs, "batch_size":args.batch_size, "variant":args.variant, "seed":seed, "learning_rate": 1e-4,
                                                               "lambda_jepa": lambda_jepa, "ema_momentum": .99})
    for epoch in range(num_epochs):
        pose_predictor.train()
        waypoint_head.train()
        if args.variant == "visual":    
            visual_head.train()
        teacher.eval()
        train_loss_sum = 0.0
        train_count = 0

        for batch in train_loader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            loss = {}
            if args.variant == "visual":
                inputs = torch.cat([batch["z_past"], batch["goal_xy"]], dim=-1)
                predicted_path = visual_head(inputs).reshape(-1,8,2)
                loss["path"] = torch.nn.functional.smooth_l1_loss(predicted_path, batch["path_xy"])
                loss["total"] = loss["path"]
            else:    
                past_poses = batch["past_poses"]
                future_poses = batch["future_poses"]
                if args.variant == "no_joints":
                    past_poses = torch.zeros_like(past_poses)
                    future_poses = torch.zeros_like(future_poses)
                predicted_poses = pose_predictor(batch["z_past"], past_poses, batch["past_boxes"], batch["past_mask"])
                predicted_path = waypoint_head(batch["z_past"], predicted_poses, batch["goal_xy"])

                with torch.no_grad():
                    target_poses = teacher(future_poses, batch["future_boxes"], batch["future_mask"])

                
                loss["path"] = torch.nn.functional.smooth_l1_loss(predicted_path, batch["path_xy"])

                target_poses = torch.nn.functional.layer_norm(target_poses, (target_poses.shape[-1],))
                per_person_loss = torch.nn.functional.smooth_l1_loss(predicted_poses, target_poses, reduction="none").mean(dim=-1)
                matched = (batch["past_mask"].any(dim=1)&batch["future_mask"].any(dim=1))
                loss["jepa_loss"] = (per_person_loss*matched).sum()/matched.sum().clamp(min=1)
                loss["total"] = loss["jepa_loss"] * lambda_jepa + loss["path"]

            optimizer.zero_grad(set_to_none=True)
            loss["total"].backward()
            optimizer.step()

            if args.variant != "visual":
                ema_update(teacher, pose_predictor.poseEncoder, momentum=0.99)
            global_step += 1
            if global_step % 5 == 0:
                with torch.no_grad():
                    waypoint_error = torch.linalg.vector_norm(predicted_path - batch["path_xy"], dim=-1).mean()
                    metrics = {"train/step": global_step, "train/batch_total_loss": loss["total"].item(), "train/path_loss": loss["path"].item(), "train/batch_waypoint_error_m": waypoint_error.item()}
                    if args.variant != "visual":
                        metrics["train/jepa_loss"] = loss["jepa_loss"].item()
                        metrics["train/matched_tracks"] = matched.sum().item()
                    run.log(metrics)

            batch_size = batch["z_past"].shape[0]
            train_loss_sum += loss["total"].item() * batch_size
            train_count += batch_size

        train_loss = train_loss_sum / train_count
        pose_predictor.eval()
        waypoint_head.eval()
        if args.variant == "visual":    
            visual_head.eval()
        val_error_sum =0.0
        val_count = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = {name: tensor.to(device) for name, tensor in batch.items()}
                if args.variant == "visual":
                    inputs = torch.cat([batch["z_past"], batch["goal_xy"]], dim=-1)
                    predicted_path = visual_head(inputs).reshape(-1,8,2)
                else:
                    past_poses = batch["past_poses"]
                    if args.variant == "no_joints":
                        past_poses = torch.zeros_like(past_poses)
                    predicted_poses = pose_predictor(batch["z_past"], past_poses, batch["past_boxes"], batch["past_mask"])
                    predicted_path = waypoint_head(batch["z_past"], predicted_poses, batch["goal_xy"])
                per_clip_error = torch.linalg.vector_norm(predicted_path - batch["path_xy"], dim=-1).mean(dim=1)
                val_error_sum += per_clip_error.sum().item()
                val_count += per_clip_error.shape[0]
            val_error = val_error_sum / val_count

            print(f"Epoch {epoch + 1}/{num_epochs} "
                f"train loss={train_loss:.4f} "
                f"validation waypoint error={val_error:.3f} m",
                flush=True,)
        improved = val_error < best_val_error
        if improved:
            best_val_error = val_error
        if args.variant != "visual":
            checkpoint = {"epoch": epoch +1, "variant": args.variant, "batch_size": args.batch_size, "seed": seed, "pose_predictor": pose_predictor.state_dict(), "waypoint_head": waypoint_head.state_dict(),
                      "teacher": teacher.state_dict(), "optimizer": optimizer.state_dict(), "best_val_error": best_val_error, "lambda_jepa": lambda_jepa,
                      "splits": {name: [str(path) for path in files] for name, files in splits.items()}}
        else:
            checkpoint = {"epoch": epoch +1, "variant": args.variant, "batch_size": args.batch_size, "seed": seed, "pose_predictor": pose_predictor.state_dict(), "waypoint_head": waypoint_head.state_dict(),
                                  "teacher": teacher.state_dict(), "visual_head": visual_head.state_dict(), "optimizer": optimizer.state_dict(), "best_val_error": best_val_error, "lambda_jepa": lambda_jepa,
                                  "splits": {name: [str(path) for path in files] for name, files in splits.items()}}

        temp_path = checkpoint_dir / "last.pt.tmp"
        torch.save(checkpoint, temp_path)
        temp_path.replace(checkpoint_dir / "last.pt")

        if improved:
            temp_path = checkpoint_dir / "best.pt.tmp"
            torch.save(checkpoint, temp_path)
            temp_path.replace(checkpoint_dir / "best.pt")
        run.log({"epoch": epoch +1, "train/total_loss": train_loss, "val/waypoint_error_m": val_error, "val/best_waypoint_error_m": best_val_error})
    run.finish()        

if __name__ == "__main__":
    main()