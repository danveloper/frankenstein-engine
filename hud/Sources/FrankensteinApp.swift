import AppKit
import SwiftUI

final class FloatingCyberWindow: NSWindow {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var window: FloatingCyberWindow!
    private var state: FrankensteinState!
    private var bridge: EngineBridge!
    private var server: OpenAIServer!
    private var savedFullFrame: NSRect = NSRect(x: 0, y: 0, width: 960, height: 562)

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)

        state = FrankensteinState()
        let env = ProcessInfo.processInfo.environment
        let port: UInt16 = env["FRANKENSTEIN_PORT"].flatMap { UInt16($0) } ?? 8420
        state.serverPort = Int(port)
        if let rawCtx = env["FRANKENSTEIN_MAX_CTX"]?.lowercased().trimmingCharacters(in: .whitespacesAndNewlines), !rawCtx.isEmpty {
            if rawCtx == "1m" {
                state.contextPreset = 1_048_576
            } else if rawCtx.hasSuffix("k"), let n = UInt32(rawCtx.dropLast()) {
                state.contextPreset = n * 1024
            } else if let n = UInt32(rawCtx), n >= 4096 {
                state.contextPreset = n
            }
        }
        bridge = EngineBridge(state: state)
        server = OpenAIServer(port: port, bridge: bridge)

        // Position in top-right quadrant of main screen so terminal / pi fits cleanly beside it
        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1512, height: 940)
        let w: CGFloat = 960
        let h: CGFloat = 562
        let x = screenFrame.maxX - w - 20
        let y = screenFrame.maxY - h - 18
        savedFullFrame = NSRect(x: max(screenFrame.minX + 16, x), y: max(screenFrame.minY + 16, y), width: w, height: h)

        window = FloatingCyberWindow(
            contentRect: savedFullFrame,
            styleMask: [.borderless, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = true
        window.level = .floating
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        window.isMovableByWindowBackground = false
        window.minSize = NSSize(width: 780, height: 56)
        window.title = "FRANKENSTEIN // SILICON OVERDRIVE"

        let rootView = CyberpunkHUDView(
            state: state,
            onTogglePin: { [weak self] pinned in
                self?.window.level = pinned ? .floating : .normal
            },
            onToggleMini: { [weak self] isMini in
                self?.applyMiniMode(isMini)
            },
            onSelectContext: { [weak self] ctx in
                self?.bridge.restartEngine(maxCtx: ctx)
            },
            onSelectModel: { [weak self] model in
                self?.bridge.switchModel(model)
            },
            onDemoPulse: { [weak self] in
                self?.bridge.fireDemoPulse()
            },
            onResetStats: { [weak self] in
                self?.state.resetStats()
            },
            onCycleGrit: { [weak self] in
                guard let self = self else { return }
                let seedOn = self.state.thinkSeedEnabled
                let curA = self.state.steerAlpha
                if !seedOn && curA < 0.05 {
                    self.bridge.setGritMode(seed: true, alpha: 0.0)
                } else if curA < 0.05 && self.state.steerReady {
                    self.bridge.setGritMode(seed: true, alpha: 0.25)
                } else if curA < 0.35 && self.state.steerReady {
                    self.bridge.setGritMode(seed: true, alpha: 0.45)
                } else {
                    self.bridge.setGritMode(seed: false, alpha: 0.0)
                }
            },
            onClose: {
                NSApp.terminate(nil)
            }
        )

        let hosting = NSHostingView(rootView: rootView)
        hosting.frame = window.contentView?.bounds ?? savedFullFrame
        hosting.autoresizingMask = [.width, .height]
        window.contentView = hosting
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        // Start OpenAI HTTP server immediately + auto-detect installed Frankenstein engine!
        server.start()
        bridge.startAll(maxCtx: state.contextPreset, model: EngineBridge.detectInitialModel())
    }

    private func applyMiniMode(_ isMini: Bool) {
        let cur = window.frame
        if isMini {
            savedFullFrame = cur
            let newH: CGFloat = 60
            let newW: CGFloat = 890
            let newRect = NSRect(x: cur.maxX - newW, y: cur.maxY - newH, width: newW, height: newH)
            window.setFrame(newRect, display: true, animate: true)
        } else {
            let newW = max(960, savedFullFrame.width)
            let newH = max(562, savedFullFrame.height)
            let newRect = NSRect(x: cur.maxX - newW, y: cur.maxY - newH, width: newW, height: newH)
            window.setFrame(newRect, display: true, animate: true)
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        server?.stop()
        bridge?.shutdown()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }
}

@main
struct FrankensteinHUDMain {
    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }
}
