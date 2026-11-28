import torch
from torchviz import make_dot
from config import WORLD_SIZE, HIDDEN_CHANNELS
from gpu_handler import GPUHandler
from main import EnergyDistributionCNN

# Initialize device
gpu_handler = GPUHandler()
device = gpu_handler.get_device()

# Create model instance
model = EnergyDistributionCNN(device)
model.eval()

# Create dummy input tensors matching the forward signature
energy = torch.randn(WORLD_SIZE, WORLD_SIZE, device=device)
terrain = torch.randn(WORLD_SIZE, WORLD_SIZE, device=device)
hidden_channels = torch.randn(HIDDEN_CHANNELS, WORLD_SIZE, WORLD_SIZE, device=device)
rotation_matrix = torch.randn(WORLD_SIZE, WORLD_SIZE, device=device)

# Forward pass to get output
k_env, k_energy, hidden_logits = model(energy, terrain, hidden_channels, rotation_matrix, torch.ones_like(energy))

# Visualize from hidden_logits so the graph includes all of conv2's heads
dot = make_dot(hidden_logits, params=dict(model.named_parameters()), show_attrs=True, show_saved=True)

output_file = 'cnn_architecture'
dot.render(output_file, format='png', cleanup=True)

print(f"CNN diagram saved to {output_file}.png")
print(f"Architecture:")
print(f"  CPPN: 3 -> 16 -> 16 -> 1")
print(f"  Conv1: {model.IN_CHANNELS} channels -> 32 channels, kernel_size=3, stride=1")
print(f"  Conv2: 32 channels -> {model.OUT_CHANNELS} channels, kernel_size=1")
print(f"  Output: K_env (1), K_energy (8), hidden logits ({HIDDEN_CHANNELS})")
print(f"  Shapes: {tuple(k_env.shape)}, {tuple(k_energy.shape)}, {tuple(hidden_logits.shape)}")
