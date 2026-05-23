import AVFoundation
import CoreVideo
import Foundation
import ImageIO

protocol CameraSessionManagerDelegate: AnyObject {
    func cameraSession(_ manager: CameraSessionManager,
                       didOutput pixelBuffer: CVPixelBuffer,
                       orientation: CGImagePropertyOrientation)
}

enum CameraError: Error {
    case deviceNotFound
}

final class CameraSessionManager: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {

    let session = AVCaptureSession()

    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "azart.camera.session")
    private let videoQueue = DispatchQueue(label: "azart.camera.video")

    private(set) var currentPosition: AVCaptureDevice.Position = .front
    private var currentInput: AVCaptureDeviceInput?

    weak var delegate: CameraSessionManagerDelegate?

    private var didConfigure = false

    func configure() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            guard !self.didConfigure else { return }
            self.didConfigure = true

            self.session.beginConfiguration()
            self.session.sessionPreset = .high

            do {
                let input = try self.makeDeviceInput(for: self.currentPosition)
                if self.session.canAddInput(input) {
                    self.session.addInput(input)
                    self.currentInput = input
                }
            } catch {
                self.session.commitConfiguration()
                return
            }

            self.videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            self.videoOutput.alwaysDiscardsLateVideoFrames = true
            self.videoOutput.setSampleBufferDelegate(self, queue: self.videoQueue)

            if self.session.canAddOutput(self.videoOutput) {
                self.session.addOutput(self.videoOutput)
            }

            if let connection = self.videoOutput.connection(with: .video) {
                if connection.isVideoOrientationSupported {
                    connection.videoOrientation = .portrait
                }
                connection.isVideoMirrored = (self.currentPosition == .front)
            }

            self.session.commitConfiguration()
        }
    }

    func start() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    func stop() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    func switchCamera() {
        sessionQueue.async { [weak self] in
            guard let self else { return }

            let newPosition: AVCaptureDevice.Position = (self.currentPosition == .front) ? .back : .front

            self.session.beginConfiguration()

            if let oldInput = self.currentInput {
                self.session.removeInput(oldInput)
                self.currentInput = nil
            }

            do {
                let newInput = try self.makeDeviceInput(for: newPosition)
                if self.session.canAddInput(newInput) {
                    self.session.addInput(newInput)
                    self.currentInput = newInput
                    self.currentPosition = newPosition
                }
            } catch {
                self.session.commitConfiguration()
                return
            }

            if let connection = self.videoOutput.connection(with: .video) {
                if connection.isVideoOrientationSupported {
                    connection.videoOrientation = .portrait
                }
                connection.isVideoMirrored = (self.currentPosition == .front)
            }

            self.session.commitConfiguration()
        }
    }

    private func makeDeviceInput(for position: AVCaptureDevice.Position) throws -> AVCaptureDeviceInput {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera],
            mediaType: .video,
            position: position
        )
        guard let device = discovery.devices.first else {
            throw CameraError.deviceNotFound
        }
        return try AVCaptureDeviceInput(device: device)
    }

    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let orientation: CGImagePropertyOrientation = (currentPosition == .front) ? .leftMirrored : .right

        delegate?.cameraSession(self, didOutput: pixelBuffer, orientation: orientation)
    }
}
