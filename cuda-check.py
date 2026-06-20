import onnxruntime as ort

# Настраиваем логирование: выводим всё (VERBOSE) в консоль
opts = ort.SessionOptions()
opts.log_severity_level = 0  # 0 означает максимальную подробность (Verbose)
onnx_model_path = r"C:\code\mai\model\labse_model.onnx"

print("--- НАЧАЛО ЛОГА ИНИЦИАЛИЗАЦИИ ---")
# Замените "your_model.onnx" на имя вашего файла
session = ort.InferenceSession(onnx_model_path, sess_options=opts, providers=['CUDAExecutionProvider'])
print("--- КОНЕЦ ЛОГА ---")

print("\nВ итоге сессия выбрала провайдер:", session.get_providers())