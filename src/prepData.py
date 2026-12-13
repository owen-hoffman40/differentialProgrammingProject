import torch
from ultralytics import YOLO
import cv2
from pathlib import Path
import json
import numpy as np
import csv
from acme_dataset import list_trajectories

def load_video(video_path):
    vidCap = cv2.VideoCapture(video_path)
    fps = vidCap.get(cv2.CAP_PROP_FPS)
    frame_index = 0
    frames = []
    timestamps = []
    while vidCap.isOpened():
        ret, frame = vidCap.read()
        if not ret:
            break
        timestamp_sec = frame_index / fps
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        timestamps.append(timestamp_sec)
        frame_index += 1
    vidCap.release()
    return frames, timestamps

def load_acme_data(traj, camera=None):
    odom = traj.odometry.sort_values("frame_idx")
    indicies = odom["frame_idx"].to_numpy()
    timestamps = traj.timestamps

    if not np.array_equal(indicies, np.arange(len(timestamps))):
        raise ValueError("Frame indices do not match the expected range.")
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps are not strictly increasing or contain non-finite values.")
    
    odometry = odom[["position_x", "position_y", "yaw"]].to_numpy(dtype=np.float64)

    if not np.isfinite(odometry).all():
        raise ValueError("Odometry contains non-finite values.")
    
    frames = []
    for i in indicies:
        frame = traj.image(int(i), camera=camera)
        if frame is None:
            raise FileNotFoundError(f"Failed to load frame {i}")
        frames.append(frame)

    return frames, timestamps, odometry

def load_visual_encoder(device):
    encoder, _ = torch.hub.load(
        "facebookresearch/vjepa2",
        "vjepa2_1_vit_base_384",
        pretrained=True
    )

    encoder = encoder.to(device)
    encoder.eval()

    for param in encoder.parameters():
        param.requires_grad = False

    processor = torch.hub.load("facebookresearch/vjepa2", "vjepa2_preprocessor", crop_size=384)
    return encoder, processor


@torch.no_grad()
def extractVisualEmbeddings(frames, encoder, processor, device):
    video_tensor = processor(frames)[0]
    video_tensor = video_tensor.unsqueeze(0).to(device)
    features = encoder(video_tensor)
    embeddings = features.mean(dim=1)
    return embeddings

def extractPedestrianFeatures(frames, timestamps, yoloModel, device, max_people=5):
    # yolo_model = YOLO("yolo26l-pose.pt")
    predictor = getattr(yoloModel, "predictor", None)
    for tracker in getattr(predictor, "trackers", ()):
        tracker.reset()
    T = len(frames)
    assert len(timestamps) == T
    poses = torch.zeros((T, max_people, 17, 3))
    boxes = torch.zeros((T, max_people, 6))
    mask = torch.zeros((T, max_people), dtype=torch.bool)
    past_steps = 8
    people = {}

    for t, frame in enumerate(frames):
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        result = yoloModel.track(bgr, persist=True, tracker="bytetrack.yaml", device=device, verbose=False)[0]
        if result.boxes is None or result.boxes.id is None or result.keypoints is None:
            continue
        ids = result.boxes.id.int().cpu().tolist()
        xywh = result.boxes.xywhn.cpu()
        keypoints = result.keypoints.xyn.cpu()
        confidence = result.keypoints.conf

        if confidence is not None:
            confidence = confidence.cpu()
        for i, person_id in enumerate(ids):
            if person_id not in people:
                if t>= past_steps or len(people) >= max_people:
                    continue
                people[person_id] = len(people)
            poses[t, people[person_id], :, :2] = keypoints[i]
            if confidence is not None:
                poses[t, people[person_id], :, 2] = confidence[i]
            else:
                poses[t, people[person_id], :, 2] = 1.0 
            boxes[t, people[person_id], :4] = xywh[i]
            mask[t, people[person_id]] = True

            if t>0 and mask[t-1, people[person_id]]:
                dt = timestamps[t] - timestamps[t-1]
                if dt > 0:
                    boxes[t, people[person_id], 4:6] = (boxes[t, people[person_id], :2] - boxes[t-1, people[person_id], :2]) / dt

    return poses, boxes, mask

def make_navigation_targets(timestamps, odometry, current_index):
    t0 = timestamps[current_index]
    waypoint_offset = np.arange(1,9)*.25
    query_times = t0 + np.append(waypoint_offset, 4.0)
    if query_times[-1] > timestamps[-1]:
        return None
    
    x = np.interp(query_times, timestamps, odometry[:, 0])
    y = np.interp(query_times, timestamps, odometry[:, 1])
    x0, y0, yaw0 = odometry[current_index]
    dx = x - x0
    dy = y-y0
    forward = dx * np.cos(yaw0) + dy * np.sin(yaw0)
    left = -dx * np.sin(yaw0) + dy * np.cos(yaw0)

    points = torch.as_tensor(np.stack([forward, left], axis=-1), dtype=torch.float32)

    return points[:8], points[8]


def create_samples(frames, timestamps, odometry, yoloModel, device, encoder, processor):
    samples = {"z_past": [], "past_poses": [], "future_poses": [], "past_boxes": [], "future_boxes": [], "past_mask": [], "future_mask": [], "path_xy": [], "goal_xy": [], "ego_motion": []}
    pastLength = 16
    futureLength = 16

    for start in range(0, len(frames) - pastLength - futureLength + 1, 32):
        
        pastFramesEnd = start + pastLength
        targets = make_navigation_targets(timestamps, odometry, pastFramesEnd - 1)
        if targets is None:
            continue
        path_xy, goal_xy = targets
        futureFramesStart = pastFramesEnd
        pastFrames = frames[start:pastFramesEnd]
        futureFrames = frames[futureFramesStart:futureFramesStart+futureLength]

        clip_end = futureFramesStart + futureLength
        poseFrames = frames[start:clip_end:2]
        poseTimes = timestamps[start:clip_end:2]
        pastSteps = len(pastFrames[::2])

        z_past = extractVisualEmbeddings(pastFrames, encoder, processor, device)
        # z_future = extractVisualEmbeddings(futureFrames, encoder, processor, device)

        poses, boxes, mask = extractPedestrianFeatures(poseFrames, poseTimes, yoloModel, device)
        ego_motion = make_ego_motion(timestamps, odometry, pastFramesEnd-1)

        samples["z_past"].append(z_past.squeeze(0).cpu())
        # samples["z_future"].append(z_future.squeeze(0).cpu())
        samples["past_poses"].append(poses[:pastSteps])
        samples["future_poses"].append(poses[pastSteps:])
        samples["past_boxes"].append(boxes[:pastSteps])
        samples["future_boxes"].append(boxes[pastSteps:])
        samples["past_mask"].append(mask[:pastSteps])
        samples["future_mask"].append(mask[pastSteps:])
        samples["path_xy"].append(path_xy)
        samples["goal_xy"].append(goal_xy)
        samples["ego_motion"].append(ego_motion)
        

    if not samples["z_past"]:
        return None
    samples["z_past"] = torch.stack(samples["z_past"])
    # samples["z_future"] = torch.stack(samples["z_future"])
    samples["past_poses"] = torch.stack(samples["past_poses"])
    samples["future_poses"] = torch.stack(samples["future_poses"])
    samples["past_boxes"] = torch.stack(samples["past_boxes"])
    samples["future_boxes"] = torch.stack(samples["future_boxes"])
    samples["past_mask"] = torch.stack(samples["past_mask"])
    samples["future_mask"] = torch.stack(samples["future_mask"])
    samples["path_xy"] = torch.stack(samples["path_xy"])
    samples["goal_xy"] = torch.stack(samples["goal_xy"])
    # samples["path_xy"] = torch.stack(samples["path_xy"])
    samples["ego_motion"] = torch.stack(samples["ego_motion"])
    
    print("Past embeddings:", samples["z_past"][0, :5])
    # print("Future embeddings:", samples["z_future"][0, :5])

    print("Visible pedestrian detections:",
        samples["past_mask"].sum().item() + samples["future_mask"].sum().item())

    print("Nonzero pose values:",
        torch.count_nonzero(samples["past_poses"]).item() + torch.count_nonzero(samples["future_poses"]).item())

    print("Nonzero velocities:",
        torch.count_nonzero(samples["past_boxes"][..., 4:6]).item() + torch.count_nonzero(samples["future_boxes"][..., 4:6]).item())

    for name, tensor in samples.items():
        assert torch.isfinite(tensor).all(), f"Invalid {name}"
    return samples
    
def save_dataset(samples, output_path):
    torch.save(samples, output_path)

def test_yolo_pose():
    # Load a model
    model = YOLO("yolo26l-pose.pt")  # load an official model

    # Predict with the model
    results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image

    # Access the results
    for result in results:
        print("here")
        result.save("output.jpg")
        xy = result.keypoints.xy  # x and y coordinates
        print(xy)
        xyn = result.keypoints.xyn  # normalized
        print(xyn)
        boxes = result.boxes[3]  # bounding boxes
        print("boxes", boxes.xyxy)
        kpts = result.keypoints.data  # x, y, visibility (if available)
        print(kpts)

def make_ego_motion(timestamps, odometry, anchor_idx):
    start = anchor_idx -3
    times = np.asarray(timestamps[start:anchor_idx+1])
    poses = np.asarray(odometry[start:anchor_idx+1])
    dt = times[-1] - times[0]
    if len(times) != 4 or dt <= 0:
        raise ValueError("Need 4 increasing points")
    velocity_world = (poses[-1,:2] - poses[0, :2]) / dt
    yaw = np.unwrap(poses[:,2])
    yaw_rate = (yaw[-1] - yaw[0]) /dt
    c,s = np.cos(yaw[-1]), np.sin(yaw[-1])
    forward = c*velocity_world[0] + s*velocity_world[1]
    left = -s*velocity_world[0] + c*velocity_world[1]
    return torch.tensor([forward, left, yaw_rate], dtype=torch.float32)

def main():
    # test_yolo_pose()
    test = False
    dataset_root = Path("/media/owen-hoff/data/datasets/ACME")
    output_root = Path("/media/owen-hoff/data/diffProgrammingProject/processed_with_odometry")
    script_dir = Path(__file__).resolve().parent
    yoloModel = YOLO(str(script_dir / "yolo26l-pose.pt")) 
    
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    encoder, processor = load_visual_encoder(device)

    for site in ("cmu", "gmu"):
        trajectories = list_trajectories(dataset_root, institution=site)
        output_dir = output_root / site
        output_dir.mkdir(parents=True, exist_ok = True)
        for traj in trajectories:
            output_path = output_dir / f"{traj.name}.pt"
            if output_path.exists():
                continue
            if len(traj.timestamps) < 32:
                continue
            
            
    # trajectories = list_trajectories(dataset_root, institution="cmu")
    # for traj in trajectories:
    #     if (len(traj.cameras) == 1 and len(traj.timestamps) >= 32
    #             and traj.timestamps[-1] - traj.timestamps[15] >= 4.0):
    #         camera = traj.cameras[0]
    #         break
    # else:
    #     raise RuntimeError("No eligible single-camera CMU recording found")
        
            frames, timestamps, odometry = load_acme_data(traj, camera ="imgs")
        
            samples = create_samples(frames, timestamps, odometry, yoloModel, device, encoder, processor)
            if samples is None:
                continue
            # output_dir = Path("/tmp/acme-course-check")
            # output_dir.mkdir(parents = True, exist_ok=True)
            # output_path = output_dir / f"{traj.name}.pt"
            # save_dataset(samples, output_path)
            # # save_dataset(samples, dataset_root + "processed/" + site + "/" + traj.name +".pt")
            # print(f"Saved {output_path}")

            temp_path = output_path.with_suffix(".pt.tmp")
            save_dataset(samples, temp_path)
            temp_path.replace(output_path)
            print(f"saved {output_path}", flush=True)
            for name, tensor in samples.items():
                print(name, tuple(tensor.shape))
            if test:
                return

if __name__ == "__main__":
    main()