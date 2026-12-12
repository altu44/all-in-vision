import sys, time
from ultralytics import YOLO, RTDETR
img = sys.argv[1]
for nombre, m in [("yolo26n", YOLO("/proyecto/models/yolo26n.pt")), ("rtdetr-l", RTDETR("rtdetr-l.pt"))]:
    from ultralytics.utils.torch_utils import get_flops
    params = sum(p.numel() for p in m.model.parameters()); gflops = get_flops(m.model, 640)
    m.predict(img, imgsz=640, device="cpu", verbose=False)  # calentamiento
    t = []
    for _ in range(5):
        t0 = time.perf_counter(); m.predict(img, imgsz=640, device="cpu", verbose=False); t.append(time.perf_counter() - t0)
    print(f"{nombre}: {params/1e6:.1f} M parámetros, {gflops:.1f} GFLOPs, {1000*sorted(t)[2]:.0f} ms/imagen (mediana de 5, CPU, 640)")
