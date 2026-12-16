from torch.utils.data import DataLoader
from dataset import socialNavDataset, train_test_split
from model import temporalPoseEncoder, futureLatentPredictor, waypointHead, pedestrianMotionHead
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
    parser.add_argument ("--variant", choices=["visual", "tracking", "pose", "jepa", "full"], default="full")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--cutoff_time", type=int, default=50)
    args = parser.parse_args()
    splits = train_test_split("/gammascratch/owenhoff/diffProgrammingProject/processed_with_stride4")
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    seed = 42
    torch.manual_seed(seed)
    lambda_jepa = .1
    lambda_motion = 0.5
    pose_predictor = futureLatentPredictor(hidden_dim=512).to(device)
    waypoint_head=waypointHead(hidden_dim=256).to(device)
    motion_head = pedestrianMotionHead(hidden_dim=128).to(device)
    if args.variant == "visual":
        visual_head = torch.nn.Sequential(torch.nn.Linear(768+3, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 16)).to(device) # for ablation
        paramaters = visual_head.parameters()
    else:
        paramaters = list(pose_predictor.parameters())+list(waypoint_head.parameters())
        if args.variant == "full":
            paramaters+= list(motion_head.parameters())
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
    
    num_epochs = args.epochs
    best_val_error = float("inf")
    epochs_without_improvement = 0
    patience_reference = float("inf")
    min_delta = 0.0005
    checkpoint_root = Path("/gammascratch/owenhoff/diffProgrammingProject/checkpoints/goalfree-stride4")
    checkpoint_dir = checkpoint_root / f"bs{args.batch_size}-seed{seed}" / args.variant
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    if args.variant == "visual":
        modules = [visual_head]

    elif args.variant in ["tracking", "pose"]:
        modules = [pose_predictor.poseEncoder, waypoint_head]

    elif args.variant == "jepa":
        modules = [pose_predictor, waypoint_head]

    else:
        modules = [pose_predictor, waypoint_head, motion_head]
    num_parameters = 0
    for model in modules:
        for p in model.parameters():
            if p.requires_grad:
                num_parameters += p.numel()

    print(f"Training variant: {args.variant}")
    print(f"Trainable parameters: {num_parameters:,}")
    run = wandb.init(entity="owenhoff-university-of-maryland3072", project=f"pose-navigation-course", name=f"{args.variant}-goalfree-stride4-bs{args.batch_size}-seed{seed}", config={"epochs": num_epochs, "batch_size":args.batch_size, "variant":args.variant, "seed":seed, "learning_rate": 1e-4,
                                                               "lambda_jepa": lambda_jepa, "lambda_motion": lambda_motion, "ema_momentum": .99, "weight_decay": 1e-4, "trainable_parameters": num_parameters, "patience": args.cutoff_time, "min_delta": min_delta,})
    for epoch in range(num_epochs):
        pose_predictor.train()
        waypoint_head.train()
        motion_head.train()
        if args.variant == "visual":    
            visual_head.train()
        teacher.eval()
        train_loss_sum = 0.0
        train_count = 0

        for batch in train_loader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            loss = {}
            if args.variant == "visual":
                inputs = torch.cat([batch["z_past"], batch["ego_motion"]], dim=-1)
                predicted_path = visual_head(inputs).reshape(-1,8,2)
                loss["path"] = torch.nn.functional.l1_loss(predicted_path, batch["path_xy"])
                loss["total"] = loss["path"]
            else:    
                past_poses = batch["past_poses"]
                # future_poses = batch["future_poses"]
                if args.variant == "tracking":
                    past_poses = torch.zeros_like(past_poses)
                    # future_poses = torch.zeros_like(future_poses)
                
                if args.variant in ["tracking", "pose"]:
                    past_features = pose_predictor.poseEncoder(past_poses, batch["past_boxes"], batch["past_mask"])
                    predicted_poses = torch.zeros_like(past_features)
                else:
                    predicted_poses, past_features = pose_predictor(batch["z_past"], past_poses, batch["past_boxes"], batch["past_mask"])
                predicted_path = waypoint_head(batch["z_past"], predicted_poses, past_features, batch["ego_motion"])

                loss["path"] = torch.nn.functional.l1_loss(predicted_path, batch["path_xy"])
                loss["total"] = loss["path"]
                if args.variant in ["jepa", "full"]:
                    with torch.no_grad():
                        target_poses = teacher(batch["future_poses"], batch["future_boxes"], batch["future_mask"])
                    target_poses = torch.nn.functional.layer_norm(target_poses, (target_poses.shape[-1],))
                    per_person_loss = torch.nn.functional.smooth_l1_loss(predicted_poses, target_poses, reduction="none").mean(dim=-1)
                    matched = (batch["past_mask"].any(dim=1)&batch["future_mask"].any(dim=1))
                    loss["jepa_loss"] = (per_person_loss*matched).sum()/matched.sum().clamp(min=1)
                    loss["total"] = loss["jepa_loss"] * lambda_jepa + loss["path"]
                if args.variant == 'full':
                    predicted_motion = motion_head(predicted_poses)
                    past_centers=batch["past_boxes"][...,:2]
                    future_centers = batch["future_boxes"][...,:2]
                    past_mask = batch["past_mask"]
                    future_mask = batch["future_mask"]
                    last_centers = torch.zeros_like(past_centers[:,0])
                    for i in range(past_centers.shape[1]):
                        last_centers = torch.where(past_mask[:,i].unsqueeze(-1),past_centers[:,i], last_centers)
                    target_motion = future_centers - last_centers.unsqueeze(1)
                    motion_mask = past_mask.any(dim=1).unsqueeze(1) & future_mask
                    motion_error = torch.nn.functional.l1_loss(predicted_motion, target_motion, reduction="none").mean(dim=-1)
                    loss["motion_loss"] = (motion_error * motion_mask).sum() / motion_mask.sum().clamp(min=1)
                    loss["total"] = loss["total"] + lambda_motion*loss["motion_loss"]

            optimizer.zero_grad(set_to_none=True)
            loss["total"].backward()
            optimizer.step()

            if args.variant in ['full', "jepa"]:
                ema_update(teacher, pose_predictor.poseEncoder, momentum=0.99)
            global_step += 1
            if global_step % 5 == 0:
                with torch.no_grad():
                    waypoint_error = torch.linalg.vector_norm(predicted_path - batch["path_xy"], dim=-1).mean()
                    metrics = {"train/step": global_step, "train/batch_total_loss": loss["total"].item(), "train/path_loss": loss["path"].item(), "train/batch_waypoint_error_m": waypoint_error.item()}
                    if args.variant in ['full', "jepa"]:
                        metrics["train/jepa_loss"] = loss["jepa_loss"].item()
                        metrics["train/matched_tracks"] = matched.sum().item()


                    if args.variant == "full":
                        metrics["train/motion_loss"] = loss["motion_loss"].item()
                    run.log(metrics)

            batch_size = batch["z_past"].shape[0]
            train_loss_sum += loss["total"].item() * batch_size
            train_count += batch_size

        train_loss = train_loss_sum / train_count
        pose_predictor.eval()
        waypoint_head.eval()
        motion_head.eval()
        if args.variant == "visual":    
            visual_head.eval()
        val_error_sum =0.0
        val_count = 0

        motion_loss_sum = 0.0
        pedestrian_ade_sum = 0.0
        pedestrian_fde_sum = 0.0

        pedestrian_count = 0
        pedestrian_final_count = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = {name: tensor.to(device) for name, tensor in batch.items()}
                if args.variant == "visual":
                    inputs = torch.cat([batch["z_past"], batch["ego_motion"]], dim=-1)
                    predicted_path = visual_head(inputs).reshape(-1,8,2)
                else:
                    past_poses = batch["past_poses"]
                    if args.variant == "tracking":
                        past_poses = torch.zeros_like(past_poses)
                    if args.variant in ["tracking", "pose"]:
                        past_features = pose_predictor.poseEncoder(past_poses, batch["past_boxes"], batch["past_mask"])
                        predicted_poses = torch.zeros_like(past_features)
                    else:
                        predicted_poses, past_features = pose_predictor(batch["z_past"], past_poses, batch["past_boxes"], batch["past_mask"])
                    predicted_path = waypoint_head(batch["z_past"], predicted_poses, past_features, batch["ego_motion"])
                per_clip_error = torch.linalg.vector_norm(predicted_path - batch["path_xy"], dim=-1).mean(dim=1)
                val_error_sum += per_clip_error.sum().item()
                val_count += per_clip_error.shape[0]
                if args.variant == "full":
                    predicted_motion = motion_head(predicted_poses)
                    past_centers = batch["past_boxes"][..., :2]
                    future_centers = batch["future_boxes"][..., :2]

                    past_mask = batch["past_mask"]
                    future_mask = batch["future_mask"]

                    last_centers = torch.zeros_like(past_centers[:, 0])

                    for i in range(past_centers.shape[1]):
                        last_centers = torch.where(
                            past_mask[:, i].unsqueeze(-1),
                            past_centers[:, i],
                            last_centers
                        )

                    target_motion = future_centers - last_centers.unsqueeze(1)

                    motion_mask = past_mask.any(dim=1).unsqueeze(1) & future_mask
                    motion_error = torch.nn.functional.l1_loss(predicted_motion, target_motion, reduction="none").mean(dim=-1)

                    motion_loss_sum += (motion_error * motion_mask).sum().item()
                    pedestrian_error = torch.linalg.vector_norm(predicted_motion - target_motion, dim=-1)

                    pedestrian_ade_sum += (pedestrian_error * motion_mask).sum().item()
                    pedestrian_count += motion_mask.sum().item()
                    final_mask = motion_mask[:, -1]

                    pedestrian_fde_sum += (pedestrian_error[:, -1] * final_mask).sum().item()

                    pedestrian_final_count += final_mask.sum().item()

            val_error = val_error_sum / val_count

            print(f"Epoch {epoch + 1}/{num_epochs} "
                f"train loss={train_loss:.4f} "
                f"validation waypoint error={val_error:.3f} m",
                flush=True,)
        improved = val_error < best_val_error
        if improved:
            best_val_error = val_error
        if val_error < patience_reference - min_delta:
            patience_reference = val_error
            epochs_without_improvement = 0
        else:
            epochs_without_improvement +=1
        if args.variant != "visual":
            checkpoint = {"epoch": epoch +1, "variant": args.variant, "batch_size": args.batch_size, "seed": seed, "pose_predictor": pose_predictor.state_dict(), "waypoint_head": waypoint_head.state_dict(),
                      "teacher": teacher.state_dict(), "optimizer": optimizer.state_dict(), "best_val_error": best_val_error, "lambda_jepa": lambda_jepa,
                      "splits": {name: [str(path) for path in files] for name, files in splits.items()}}
        else:
            checkpoint = {"epoch": epoch +1, "variant": args.variant, "batch_size": args.batch_size, "seed": seed, "pose_predictor": pose_predictor.state_dict(), "waypoint_head": waypoint_head.state_dict(),
                                  "teacher": teacher.state_dict(), "visual_head": visual_head.state_dict(), "optimizer": optimizer.state_dict(), "best_val_error": best_val_error, "lambda_jepa": lambda_jepa,
                                  "splits": {name: [str(path) for path in files] for name, files in splits.items()}}
        if args.variant=="full":
            checkpoint["motion_head"]= motion_head.state_dict()
            checkpoint["lambda_motion"] = lambda_motion

        temp_path = checkpoint_dir / "last.pt.tmp"
        torch.save(checkpoint, temp_path)
        temp_path.replace(checkpoint_dir / "last.pt")

        if improved:
            temp_path = checkpoint_dir / "best.pt.tmp"
            torch.save(checkpoint, temp_path)
            temp_path.replace(checkpoint_dir / "best.pt")
        metrics = {"epoch": epoch +1, "train/total_loss": train_loss, "val/waypoint_error_m": val_error, "val/best_waypoint_error_m": best_val_error}
        if args.variant == "full":
            if pedestrian_count > 0:
                metrics["val/motion_loss"] = motion_loss_sum / pedestrian_count
                metrics["val/pedestrian_ade"] = pedestrian_ade_sum / pedestrian_count
            if pedestrian_final_count > 0:
                metrics["val/pedestrian_fde"] = pedestrian_fde_sum / pedestrian_final_count
            metrics["val/pedestrian_count"] = pedestrian_count
            metrics["val/pedestrian_final_count"] = pedestrian_final_count
        run.log(metrics)
        if epochs_without_improvement >= args.cutoff_time:
            print(f"Early stopping at epoch {epoch + 1}", flush=True)
            break
    run.finish()        

if __name__ == "__main__":
    main()