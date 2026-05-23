# AzartDetector — iOS-приложение для обнаружения эмоции азарта

Приложение определяет уровень азарта по лицу пользователя в реальном времени, используя видеопоток с камеры iPhone (фронтальной или тыловой). Эмоция азарта вычисляется как сумма вероятностей `happiness + surprise` от ML-модели **FER+**, исполняемой через Core ML.

## Структура

```
.
├── conversion/                              ← скрипт конвертации ML-модели
│   ├── venv/                                ← Python virtualenv (создаётся)
│   ├── emotion-ferplus-8.onnx               ← скачанный ONNX-файл
│   ├── convert.py                           ← ONNX → Core ML конвертер
│   └── FERPlus.mlpackage                    ← результат (создаётся после запуска)
└── AzartDetector/                           ← Xcode-проект
    ├── AzartDetector.xcodeproj              ← открывать в Xcode
    └── AzartDetector/
        ├── AzartDetectorApp.swift           ← точка входа SwiftUI App
        ├── ContentView.swift                ← главный экран (превью + UI)
        ├── CameraPreviewView.swift          ← UIViewRepresentable для AVCaptureVideoPreviewLayer
        ├── CameraSessionManager.swift       ← обёртка над AVCaptureSession
        ├── EmotionAnalyzer.swift            ← Vision face detection + Core ML + softmax + азарт
        ├── AzartViewModel.swift             ← ObservableObject, связь камеры/анализатора/UI
        ├── FERPlus.mlpackage                ← кладётся сюда после конвертации
        └── Assets.xcassets                  ← иконки, цвета
```

## Технические параметры

| Параметр | Значение |
|---|---|
| Имя проекта | AzartDetector |
| Bundle Identifier | `com.tmm.AzartDetector` |
| Минимальная iOS | 17.0 |
| Целевое устройство | iPhone (только) |
| Язык | Swift 5 |
| UI | SwiftUI (+ UIKit-мост для превью камеры) |
| ML | Core ML + Vision |
| Camera | AVFoundation |
| Модель | FER+ (Emotion FERPlus, ONNX → Core ML) |
| FPS обработки | 10 кадров/сек (период 100 мс) |
| Порог азарта | `P(happiness) + P(surprise) > 0.6` |

## Сборка и тестирование

### Шаг 0. Сконвертировать ML-модель (если ещё не сконвертирована)

> Если в `AzartDetector/AzartDetector/FERPlus.mlpackage` уже лежит готовая модель — пропустите.

```bash
cd conversion
# venv уже создан; если его нет:
# /opt/homebrew/opt/python@3.13/bin/python3.13 -m venv venv
source venv/bin/activate
pip install 'numpy<2' onnx onnx2torch 'torch>=2.1' 'coremltools>=8.0'
python convert.py
cp -R FERPlus.mlpackage ../AzartDetector/AzartDetector/
deactivate
```

После этого в `AzartDetector/AzartDetector/` появится `FERPlus.mlpackage`. Открыв проект в Xcode, нужно проверить, что этот файл показан в Project Navigator (если нет — перетащить из Finder в группу `AzartDetector`, поставив галочку «Add to target: AzartDetector»).

### Шаг 1. Открыть проект в Xcode

```bash
open AzartDetector/AzartDetector.xcodeproj
```

Или двойной клик по `AzartDetector.xcodeproj` в Finder. Xcode 26.5 откроет проект, в навигаторе слева будет видна группа `AzartDetector` со всеми Swift-файлами и моделью.

### Шаг 2. Подписать приложение своим Apple ID

Для запуска на физическом iPhone (симулятор не подойдёт — у него нет камеры):

1. **Xcode → Settings → Accounts**: нажать «+», выбрать Apple ID, войти под своим аккаунтом.
2. Выбрать таргет **AzartDetector** в Project Navigator (синяя иконка проекта вверху).
3. Вкладка **Signing & Capabilities** → раздел **Signing**:
   - Поставить галочку **Automatically manage signing**.
   - В **Team** выбрать свой Personal Team (появится после входа в Apple ID).
4. Если Xcode пожалуется на bundle ID — поменять `PRODUCT_BUNDLE_IDENTIFIER` на уникальный, например `com.tmm.AzartDetector.<ваш-ник>`.

### Шаг 3. Подключить iPhone и включить Developer Mode

1. Подключить iPhone к Mac кабелем (или через Wi-Fi после первой связки).
2. На iPhone: **Settings → Privacy & Security → Developer Mode** → включить, перезагрузить.
3. В Xcode в верхней панели выбрать ваш iPhone как Run Destination (выпадающий список рядом со схемой `AzartDetector`).

### Шаг 4. Собрать и запустить

- **Cmd + B** — Build. Должен пройти без ошибок.
- **Cmd + R** — Build & Run. Приложение установится на iPhone и запустится.
- При первом запуске iOS попросит разрешение на камеру — согласиться.

### Что должно работать на устройстве

- Превью с фронтальной камеры на весь экран.
- Сверху текст «Эмоция: …» и «Уровень азарта: X%», прогресс-бар (зелёный → жёлтый → красный по диапазонам 0–30 / 31–60 / 61–100 %).
- При улыбке/удивлении процент растёт; при значении >60% появляется красный текст **«АЗАРТ!»**.
- В правом нижнем углу — круглая кнопка с иконкой ↻ переключает камеру на тыловую и обратно.
- Если лицо не найдено в кадре — показывается «лицо не найдено», процент сбрасывается.

### Тестирование сборки из терминала (опционально)

Без запуска на устройстве можно проверить, что код компилируется под симулятор:

```bash
/Applications/Xcode.app/Contents/Developer/usr/bin/xcodebuild \
  -project AzartDetector/AzartDetector.xcodeproj \
  -scheme AzartDetector \
  -destination 'generic/platform=iOS Simulator' \
  -configuration Debug \
  build
```

(На симуляторе само приложение запустится, но превью камеры будет пустым — это нормально.)

## Архитектура

```
AzartViewModel (ObservableObject, @MainActor)
    ├── CameraSessionManager  ──► AVCaptureSession
    │      └── delegate: CameraDelegateBridge ──► onFrame(pixelBuffer, orientation)
    │
    └── EmotionAnalyzer
           ├── VNDetectFaceRectanglesRequest   (Vision — найти лицо)
           └── VNCoreMLRequest(FERPlus)        (Core ML — 8 эмоций → softmax)
                  └── azartScore = happy + surprise; isAzart = score > 0.6

ContentView
    ├── CameraPreviewView(session)   (UIKit-мост)
    ├── VStack индикаторов (эмоция, %, прогресс-бар)
    ├── Текст «АЗАРТ!» (когда isAzart)
    └── Button.switchCamera (фронт ↔ тыл)
```

Поток обработки: камера выдаёт кадры на `videoQueue` → `CameraSessionManager` пробрасывает в `AzartViewModel` → throttle до 10 FPS (минимум 100 мс между обработками, + flag `isProcessing` — не наслаивать) → `EmotionAnalyzer` ищет лицо и инферит эмоции → результат публикуется в UI на `@MainActor`.

## Решённые архитектурные моменты

- **coremltools 8.x не поддерживает ONNX напрямую** (поддержка удалена с 7.x). Поэтому `convert.py` использует мост `onnx2torch`: ONNX → torch.nn.Module → torch.jit.trace → coremltools.convert. Результат — `FERPlus.mlpackage` (новый формат вместо устаревшего `.mlmodel`).
- **`.mlpackage` vs `.mlmodel`**: спека упоминала `.mlmodel`, но при `convert_to="mlprogram"` coremltools всегда выдаёт `.mlpackage`. На API это не влияет — авто-генерируется тот же Swift-класс `FERPlus`.
- **GENERATE_INFOPLIST_FILE = YES**: Xcode 14+ автогенерирует Info.plist из build-настроек. `NSCameraUsageDescription` зашит как `INFOPLIST_KEY_NSCameraUsageDescription` в pbxproj, отдельный `Info.plist`-файл не нужен.
            