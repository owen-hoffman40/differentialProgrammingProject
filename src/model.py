import torch
import torch.nn as nn

class temporalPoseEncoder(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.jointMLP = nn.Sequential(nn.Linear(17*3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.frameMLP = nn.Sequential(nn.Linear(hidden_dim+6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, dim_feedforward= 4*hidden_dim, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.timeEmbedding = nn.Embedding(8, hidden_dim)


    def forward(self, poses, boxes, mask):
        B, T, P, J, C = poses.shape
        poses = poses.reshape(B, T, P, 17*3)
        x = self.jointMLP(poses)

        x = torch.cat([x, boxes], dim=-1)
        x = self.frameMLP(x)
        x = x.permute(0,2,1,3)
        x = x.reshape(B*P, T, -1)
        
        positions = torch.arange(T, device=x.device)
        x = x + self.timeEmbedding(positions).unsqueeze(0)

        visible = mask.permute(0,2,1).reshape(B*P, T)
        padding_mask = ~visible.clone()
        empty = padding_mask.all(dim=1)
        padding_mask[empty, 0] = False
        x = self.transformer(x, src_key_padding_mask=padding_mask)

        weights = visible.unsqueeze(-1).float()
        x = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        x = x.reshape(B, P, -1)
        valid = mask.any(dim=1).unsqueeze(-1).float()
        x = x * valid

        return x
    

class futureLatentPredictor(nn.Module):
    def __init__(self, visual_dim = 768, pose_dim=128, max_people=5, hidden_dim = 512):
        super().__init__()
        self.poseEncoder = temporalPoseEncoder(hidden_dim=pose_dim)
        inputDim = visual_dim + (pose_dim*max_people)
        self.max_people = max_people
        self.pose_dim=pose_dim

        self.predictor = nn.Sequential(nn.Linear(inputDim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, max_people * pose_dim))

    def forward(self, z_past, poses, boxes, mask):
        poseFeatures = self.poseEncoder(poses, boxes, mask)
        flat_features = poseFeatures.flatten(start_dim=1)
        dimsCombined = torch.cat([z_past, flat_features], dim=-1)
        predicted = self.predictor(dimsCombined)
        predicted = predicted.reshape(z_past.shape[0], self.max_people, self.pose_dim)
        past_seen = mask.any(dim=1)
        predicted = predicted * past_seen.unsqueeze(-1)
        return predicted


class waypointHead(nn.Module):
    def __init__(self, visual_dim = 768, pose_dim =128, hidden_dim=256, num_waypoints=8):
        super().__init__()
        self.num_waypoints = num_waypoints
        max_people = 5
        input_dim = visual_dim + (max_people * pose_dim) + 2
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, num_waypoints *2))

    def forward(self, z_past, predicted_poses, goal_xy):
        pose_features = predicted_poses.flatten(start_dim=1)

        inputs = torch.cat([z_past, pose_features, goal_xy], dim=-1)
        output=self.mlp(inputs)
        return output.reshape(z_past.shape[0], self.num_waypoints, 2)
