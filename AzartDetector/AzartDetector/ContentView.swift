import SwiftUI
import AVFoundation

struct ContentView: View {
    @StateObject private var viewModel = AzartViewModel()

    var body: some View {
        ZStack {
            CameraPreviewView(session: viewModel.cameraManager.session)
                .ignoresSafeArea()

            VStack {
                LinearGradient(
                    colors: [Color.black.opacity(0.7), Color.black.opacity(0.0)],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .frame(height: 220)
                .ignoresSafeArea(edges: .top)
                Spacer()
            }

            VStack(alignment: .leading, spacing: 12) {
                Text("Эмоция: \(viewModel.topEmotionRu)")
                    .font(.title3)
                    .foregroundColor(.white)
                    .shadow(color: .black.opacity(0.7), radius: 3, x: 0, y: 1)

                Text("Уровень азарта: \(viewModel.azartPercent)%")
                    .font(.title2.bold())
                    .foregroundColor(.white)
                    .shadow(color: .black.opacity(0.7), radius: 3, x: 0, y: 1)

                ProgressView(value: Double(viewModel.azartPercent), total: 100)
                    .progressViewStyle(.linear)
                    .tint(progressColor(for: viewModel.azartPercent))
                    .scaleEffect(x: 1, y: 1.6, anchor: .center)
                    .padding(.trailing, 24)

                if viewModel.isAzart {
                    Text("АЗАРТ!")
                        .font(.system(size: 40, weight: .heavy))
                        .foregroundColor(.red)
                        .shadow(color: .black.opacity(0.8), radius: 4, x: 0, y: 2)
                        .padding(.top, 4)
                }

                Spacer()
            }
            .padding(.horizontal, 20)
            .padding(.top, 60)
            .frame(maxWidth: .infinity, alignment: .leading)

            VStack {
                Spacer()
                HStack {
                    Spacer()
                    Button(action: { viewModel.switchCamera() }) {
                        Image(systemName: "camera.rotate")
                            .font(.system(size: 24, weight: .semibold))
                            .foregroundColor(.white)
                            .frame(width: 56, height: 56)
                            .background(Color.black.opacity(0.6))
                            .clipShape(Circle())
                    }
                    .padding(24)
                }
            }
        }
        .onAppear { viewModel.start() }
        .onDisappear { viewModel.stop() }
        .alert("Ошибка",
               isPresented: Binding(
                get: { viewModel.errorMessage != nil },
                set: { if !$0 { viewModel.errorMessage = nil } }
               )) {
            Button("OK", role: .cancel) { viewModel.errorMessage = nil }
        } message: {
            Text(viewModel.errorMessage ?? "")
        }
    }

    private func progressColor(for percent: Int) -> Color {
        switch percent {
        case 0...30: return .green
        case 31...60: return .yellow
        default: return .red
        }
    }
}

#Preview {
    ContentView()
}
