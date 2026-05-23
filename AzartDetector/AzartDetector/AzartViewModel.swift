import Foundation
import Combine
import SwiftUI
import AVFoundation
import Vision
import ImageIO

@MainActor
final class AzartViewModel: ObservableObject {

    @Published var topEmotionRu: String = "—"
    @Published var azartPercent: Int = 0
    @Published var isAzart: Bool = false
    @Published var cameraPosition: AVCaptureDevice.Position = .front
    @Published var errorMessage: String? = nil

    let cameraManager = CameraSessionManager()
    private var analyzer: EmotionAnalyzer?

    private var lastProcessedAt: CFTimeInterval = 0
    private let minFrameInterval: CFTimeInterval = 0.1
    private var isProcessing = false

    private let delegateBridge = CameraDelegateBridge()

    init() {
        do {
            self.analyzer = try EmotionAnalyzer()
        } catch {
            self.errorMessage = "Не удалось загрузить ML-модель: \(error.localizedDescription)"
        }

        delegateBridge.onFrame = { [weak self] pixelBuffer, orientation in
            self?.handleFrame(pixelBuffer: pixelBuffer, orientation: orientation)
        }
        cameraManager.delegate = delegateBridge
        cameraManager.configure()
    }

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self else { return }
            DispatchQueue.main.async {
                if granted {
                    self.cameraManager.start()
                } else {
                    self.errorMessage = "Нет доступа к камере. Разреши в Настройках."
                }
            }
        }
    }

    func stop() {
        cameraManager.stop()
    }

    func switchCamera() {
        cameraManager.switchCamera()
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.cameraPosition = self.cameraManager.currentPosition
        }
    }

    private nonisolated func handleFrame(pixelBuffer: CVPixelBuffer,
                                          orientation: CGImagePropertyOrientation) {
        Task { @MainActor [weak self] in
            guard let self else { return }
            let now = CACurrentMediaTime()
            guard now - self.lastProcessedAt >= self.minFrameInterval, !self.isProcessing else { return }
            self.lastProcessedAt = now
            self.isProcessing = true

            guard let analyzer = self.analyzer else {
                self.isProcessing = false
                return
            }

            analyzer.analyze(pixelBuffer: pixelBuffer, orientation: orientation) { [weak self] result in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if let result {
                        self.topEmotionRu = result.topEmotion
                        self.azartPercent = Int((result.azartScore * 100).rounded())
                        self.isAzart = result.isAzart
                    } else {
                        self.topEmotionRu = "лицо не найдено"
                        self.azartPercent = 0
                        self.isAzart = false
                    }
                    self.isProcessing = false
                }
            }
        }
    }
}

final class CameraDelegateBridge: NSObject, CameraSessionManagerDelegate {
    var onFrame: ((CVPixelBuffer, CGImagePropertyOrientation) -> Void)?

    func cameraSession(_ manager: CameraSessionManager,
                       didOutput pixelBuffer: CVPixelBuffer,
                       orientation: CGImagePropertyOrientation) {
        onFrame?(pixelBuffer, orientation)
    }
}
