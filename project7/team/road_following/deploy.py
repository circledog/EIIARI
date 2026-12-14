"""JetBot 本機驗證及 TensorRT 轉換。相容 Python 3.6；不啟動馬達。"""
from pathlib import Path
import json
import hashlib
import time
import platform
import numpy as np
from PIL import Image
import torch
from .model import build_model, preprocess_bgr


def load_state(path):
    # 僅讀取此部署包自己的權重；舊 JetBot torch 沒有 weights_only 參數。
    try:
        return torch.load(str(path), map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location='cpu')


def read_manifest(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    weights = folder / manifest['state_file']
    actual = hashlib.sha256(weights.read_bytes()).hexdigest()
    if actual != manifest['state_sha256']:
        raise ValueError('權重 SHA256 不符，請重新複製完整部署包。')
    return manifest


def load_predictor(folder, use_trt=False):
    folder = Path(folder)
    manifest = read_manifest(folder)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if use_trt:
        if device != 'cuda':
            raise RuntimeError('TensorRT 需要 JetBot CUDA 環境。')
        from torch2trt import TRTModule
        model = TRTModule()
        model.load_state_dict(load_state(folder / 'best_steering_model_xy_trt.pth'))
    else:
        from .candidate_factory import build_candidate
        model = build_candidate(manifest)
        model.load_state_dict(load_state(folder / manifest['state_file']))
        model = model.to(device).eval()
    return model, manifest, device


def sanity_check(folder, model, manifest, device, tolerance_px=1.0):
    folder = Path(folder)
    rows = json.loads((folder / 'sanity/expected.json').read_text())
    errors = []
    for row in rows:
        rgb = np.asarray(Image.open(folder / 'sanity' / row['file']).convert('RGB'))
        tensor = preprocess_bgr(rgb[:, :, ::-1].copy(), manifest['coord_channels'], device)
        with torch.no_grad():
            prediction = model(tensor).detach().cpu().numpy()[0]
        if not np.isfinite(prediction).all():
            raise RuntimeError('模型產生非有限數值。')
        errors.append(float(np.max(np.abs(prediction - row['expected_xy'])) * 112))
    maximum = max(errors)
    if maximum > tolerance_px:
        raise RuntimeError('部署輸出差異 %.3f px，超過 %.3f px；請勿啟動行走。' % (maximum, tolerance_px))
    return {'samples': len(rows), 'max_coordinate_error_px': maximum,
            'tolerance_px': tolerance_px, 'passed': True}


def build_trt(folder):
    from torch2trt import torch2trt
    folder = Path(folder)
    model, manifest, device = load_predictor(folder, False)
    if device != 'cuda':
        raise RuntimeError('請在 JetBot 執行此步驟。')
    fp32_check = sanity_check(folder, model, manifest, device)
    sample = torch.zeros(tuple(manifest['input_shape']), device=device)
    # FP32 輸入、FP16 內部運算；前處理不需改成 half。
    converted = torch2trt(model, [sample], fp16_mode=True, max_workspace_size=1 << 25)
    converted_check = sanity_check(folder, converted, manifest, device, 2.0)
    state_path = folder / 'best_steering_model_xy_trt.pth'
    torch.save(converted.state_dict(), str(state_path))
    reloaded, _, _ = load_predictor(folder, True)
    reload_check = sanity_check(folder, reloaded, manifest, device, 2.0)
    timings = []
    with torch.no_grad():
        for _ in range(20):
            reloaded(sample)
        for _ in range(100):
            torch.cuda.synchronize()
            start = time.perf_counter()
            reloaded(sample)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
    report = {'fp32': fp32_check, 'trt': converted_check, 'trt_reload': reload_check,
              'device': torch.cuda.get_device_name(0), 'python': platform.python_version(),
              'torch': torch.__version__, 'median_model_ms': float(np.median(timings)),
              'p95_model_ms': float(np.percentile(timings, 95)),
              'timing_scope': 'batch=1 model-only, excludes camera/preprocessing/control',
              'source_state_sha256': manifest['state_sha256'],
              'engine_sha256': hashlib.sha256(state_path.read_bytes()).hexdigest()}
    (folder / 'trt_validation.json').write_text(json.dumps(report, indent=2))
    return report
