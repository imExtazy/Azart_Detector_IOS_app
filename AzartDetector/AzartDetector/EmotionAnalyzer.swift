import Vision
import CoreML
import CoreVideo
import Foundation
import UIKit
import ImageIO

struct EmotionResult {
    let topEmotion: String
    let azartScore: Double
    let isAzart: Bool
    let probabilities: [String: Double]
}

final class EmotionAnalyzer {

    private let coreMLModel: VNCoreMLModel
    private let faceDetectionRequest = VNDetectFaceRectanglesRequest()

    private let labelOrder: [String] = [
        "neutral", "happiness", "surprise", "sadness",
        "anger", "disgust", "fear", "contempt"
    ]

    private let labelRu: [String: String] = [
        "neutral": "нейтрально",
        "happiness": "радость",
        "surprise": "удивление",
        "sadness": "грусть",
        "anger": "злость",
        "disgust": "отвращение",
        "fear": "страх",
        "contempt": "презрение"
    ]

    init() throws {
        let config = MLModelConfiguration()
        let model = try FERPlus(configuration: config).model
        self.coreMLModel = try VNCoreMLModel(for: model)
    }

    func analyze(pixelBuffer: CVPixelBuffer,
                 orientation: CGImagePropertyOrientation,
                 completion: @escaping (EmotionResult?) -> Void) {

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer,
                                            orientation: orientation,
                                            options: [:])

        do {
            try handler.perform([faceDetectionRequest])
        } catch {
            completion(nil)
            return
        }

        guard let faces = faceDetectionRequest.results as? [VNFaceObservation],
              let firstFace = faces.first else {
            completion(nil)
            return
        }

        let coreMLRequest = VNCoreMLRequest(model: coreMLModel)
        coreMLRequest.imageCropAndScaleOption = .scaleFill
        coreMLRequest.regionOfInterest = firstFace.boundingBox

        do {
            try handler.perform([coreMLRequest])
        } catch {
            completion(nil)
            return
        }

        guard let observation = coreMLRequest.results?.first as? VNCoreMLFeatureValueObservation,
              let multi = observation.featureValue.multiArrayValue else {
            completion(nil)
            return
        }

        let count = multi.count
        guard count >= labelOrder.count else {
            completion(nil)
            return
        }

        var rawLogits: [Double] = []
        rawLogits.reserveCapacity(labelOrder.count)
        for i in 0..<labelOrder.count {
            let idx = (multi.shape.count == 2) ? [NSNumber(value: 0), NSNumber(value: i)] : [NSNumber(value: i)]
            let value = multi[idx].doubleValue
            rawLogits.append(value)
        }

        let softmax = softmax(rawLogits)

        var probabilities: [String: Double] = [:]
        for (i, label) in labelOrder.enumerated() {
            probabilities[label] = softmax[i]
        }

        var topLabel = labelOrder[0]
        var topProb = -Double.infinity
        for (label, p) in probabilities where p > topProb {
            topLabel = label
            topProb = p
        }

        let topEmotionRu = labelRu[topLabel] ?? topLabel

        let happy = probabilities["happiness"] ?? 0.0
        let surprise = probabilities["surprise"] ?? 0.0
        let azartScore = min(happy + surprise, 1.0)
        let isAzart = azartScore > 0.6

        let result = EmotionResult(
            topEmotion: topEmotionRu,
            azartScore: azartScore,
            isAzart: isAzart,
            probabilities: probabilities
        )
        completion(result)
    }

    private func softmax(_ logits: [Double]) -> [Double] {
        guard let maxVal = logits.max() else { return logits }
        let exps = logits.map { exp($0 - maxVal) }
        let sum = exps.reduce(0, +)
        guard sum > 0 else { return Array(repeating: 0, count: logits.count) }
        return exps.map { $0 / sum }
    }
}
