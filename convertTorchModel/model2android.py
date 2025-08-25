import torch
from time_xyj import MultiTaskIMUEMGDecoderModel

device = torch.device('cpu')
output = "model_mobile_xyj.pt"

# 1. 初始化并加载权重
model = MultiTaskIMUEMGDecoderModel(
    imu_dim=24, emg_dim=6,
    d_model=128, n_heads=4, num_layers=2
)
ckpt = torch.load("best_model_fine1.pth", map_location=device)
model.load_state_dict(ckpt)
model.eval()

# 2. 量化并移动到 CPU
model_quant = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear, torch.nn.LSTM},
    dtype=torch.qint8
).to("cpu")

# 3. 准备输入（也在 CPU）
seq_len = 30
imu_example = torch.randn(1, seq_len, 24).to("cpu")
emg_example = torch.randn(1, seq_len, 6).to("cpu")

# 4. Trace 并保存
traced = torch.jit.trace(model, (imu_example, emg_example))
traced.save(output)

# scripted = torch.jit.script(model_quant)
# scripted.save(output)
print(f"Saved TorchScript model to {output}")
