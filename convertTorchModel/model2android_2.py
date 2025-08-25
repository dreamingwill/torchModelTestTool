# conversion_script.py
import torch
from time_xyj import MultiTaskIMUEMGDecoderModel

output = "model_mobile_xyj.pt"

def convert_model():
    # 加载原始模型
    model = MultiTaskIMUEMGDecoderModel(
        imu_dim=24,
        emg_dim=6,
        d_model=128,
        n_heads=4,
        num_layers=2
    ).cpu().eval()
    
    # 加载checkpoint
    checkpoint = torch.load("best_model_fine1.pth", map_location='cpu')
    model.load_state_dict(checkpoint)
    
    # 创建示例输入
    dummy_imu = torch.randn(1, 30, 24)  # [batch, seq_len, features]
    dummy_emg = torch.randn(1, 30, 6)
    
    # 转换为TorchScript
    traced_model = torch.jit.trace(model, (dummy_imu, dummy_emg))
    traced_model.save(output)

    # scripted = torch.jit.script(model)
    # scripted.save(output)

    print("Conversion done! Model saved as {output}")

if __name__ == "__main__":

    convert_model()