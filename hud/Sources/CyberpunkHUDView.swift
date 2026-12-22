import SwiftUI
import AppKit

// MARK: - Cyberpunk Palette
enum Cyber {
    static let bg          = Color(red: 0.025, green: 0.035, blue: 0.065)
    static let cardBg      = Color(red: 0.045, green: 0.062, blue: 0.105)
    static let cyan        = Color(red: 0.00, green: 0.94, blue: 1.00)
    static let magenta     = Color(red: 1.00, green: 0.16, blue: 0.52)
    static let amber       = Color(red: 1.00, green: 0.72, blue: 0.00)
    static let emerald     = Color(red: 0.00, green: 1.00, blue: 0.62)
    static let violet      = Color(red: 0.70, green: 0.42, blue: 1.00)
    static let acidLime    = Color(red: 0.65, green: 1.00, blue: 0.08)
    static let laserOrange = Color(red: 1.00, green: 0.42, blue: 0.16)
    static let dimText     = Color(red: 0.52, green: 0.62, blue: 0.74)
    static let brightText  = Color(red: 0.92, green: 0.97, blue: 1.00)

    static func phaseColor(_ phase: String) -> Color {
        switch phase {
        case "PREFILL": return cyan
        case "VISION":  return violet
        case "DECODE":  return emerald
        case "FUSED":   return magenta
        case "RT_BVH":  return violet
        case "BOOT":    return amber
        default:        return cyan.opacity(0.65)
        }
    }
}

// MARK: - Chamfered Tactical Frame Shape
struct ChamferRect: Shape {
    var cut: CGFloat = 10
    func path(in rect: CGRect) -> Path {
        let c = min(cut, min(rect.width, rect.height) * 0.25)
        var p = Path()
        p.move(to: CGPoint(x: rect.minX + c, y: rect.minY))
        p.addLine(to: CGPoint(x: rect.maxX - c, y: rect.minY))
        p.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + c))
        p.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY - c))
        p.addLine(to: CGPoint(x: rect.maxX - c, y: rect.maxY))
        p.addLine(to: CGPoint(x: rect.minX + c, y: rect.maxY))
        p.addLine(to: CGPoint(x: rect.minX, y: rect.maxY - c))
        p.addLine(to: CGPoint(x: rect.minX, y: rect.minY + c))
        p.closeSubpath()
        return p
    }
}

// MARK: - Visual Effect Blur + Native Window Drag Handle
struct VisualEffectBlur: NSViewRepresentable {
    func makeNSView(context: Context) -> NSVisualEffectView {
        let v = NSVisualEffectView()
        v.material = .hudWindow
        v.blendingMode = .behindWindow
        v.state = .active
        v.appearance = NSAppearance(named: .darkAqua)
        return v
    }
    func updateNSView(_ nsView: NSVisualEffectView, context: Context) {}
}

struct WindowDragHandle: NSViewRepresentable {
    final class DragNSView: NSView {
        override func mouseDown(with event: NSEvent) {
            window?.performDrag(with: event)
        }
    }
    func makeNSView(context: Context) -> DragNSView { DragNSView() }
    func updateNSView(_ nsView: DragNSView, context: Context) {}
}

// MARK: - Zero-GPU-Overhead Static Tactical Grid + CRT Scanline Backdrop (cached once, never steals Metal GPU frames!)
struct CyberBackdrop: View {
    let accent: Color
    var body: some View {
        Canvas { ctx, size in
            let step: CGFloat = 28
            var grid = Path()
            var x: CGFloat = 0
            while x < size.width {
                grid.move(to: CGPoint(x: x, y: 0))
                grid.addLine(to: CGPoint(x: x, y: size.height))
                x += step
            }
            var y: CGFloat = 0
            while y < size.height {
                grid.move(to: CGPoint(x: 0, y: y))
                grid.addLine(to: CGPoint(x: size.width, y: y))
                y += step
            }
            ctx.stroke(grid, with: .color(accent.opacity(0.05)), lineWidth: 0.5)

            // Corner tactical reticle brackets
            let b: CGFloat = 18
            var brackets = Path()
            brackets.move(to: CGPoint(x: 16, y: 16 + b)); brackets.addLine(to: CGPoint(x: 16, y: 16)); brackets.addLine(to: CGPoint(x: 16 + b, y: 16))
            brackets.move(to: CGPoint(x: size.width - 16 - b, y: 16)); brackets.addLine(to: CGPoint(x: size.width - 16, y: 16)); brackets.addLine(to: CGPoint(x: size.width - 16, y: 16 + b))
            brackets.move(to: CGPoint(x: 16, y: size.height - 16 - b)); brackets.addLine(to: CGPoint(x: 16, y: size.height - 16)); brackets.addLine(to: CGPoint(x: 16 + b, y: size.height - 16))
            brackets.move(to: CGPoint(x: size.width - 16 - b, y: size.height - 16)); brackets.addLine(to: CGPoint(x: size.width - 16, y: size.height - 16)); brackets.addLine(to: CGPoint(x: size.width - 16, y: size.height - 16 - b))
            ctx.stroke(brackets, with: .color(accent.opacity(0.32)), lineWidth: 1.2)

            // Faint CRT horizontal scanlines every 4px
            var crt = Path()
            var sy: CGFloat = 0
            while sy < size.height {
                crt.move(to: CGPoint(x: 0, y: sy))
                crt.addLine(to: CGPoint(x: size.width, y: sy))
                sy += 4
            }
            ctx.stroke(crt, with: .color(Color.black.opacity(0.16)), lineWidth: 1)
        }
        .drawingGroup()
        .allowsHitTesting(false)
    }
}

// MARK: - Glowing Area Sparkline
struct NeonSparkline: View {
    let values: [Double]
    let color: Color
    let floorMax: Double

    var body: some View {
        Canvas { ctx, size in
            guard values.count >= 2 else { return }
            let hi = max(floorMax, values.max() ?? floorMax)
            let dx = size.width / CGFloat(values.count - 1)
            var line = Path()
            var area = Path()
            for (i, v) in values.enumerated() {
                let x = CGFloat(i) * dx
                let norm = min(1.0, max(0.0, v / hi))
                let y = size.height - CGFloat(norm) * (size.height - 4) - 2
                let pt = CGPoint(x: x, y: y)
                if i == 0 {
                    line.move(to: pt)
                    area.move(to: CGPoint(x: x, y: size.height))
                    area.addLine(to: pt)
                } else {
                    line.addLine(to: pt)
                    area.addLine(to: pt)
                }
            }
            area.addLine(to: CGPoint(x: size.width, y: size.height))
            area.closeSubpath()

            ctx.fill(
                area,
                with: .linearGradient(
                    Gradient(colors: [color.opacity(0.32), color.opacity(0.02)]),
                    startPoint: CGPoint(x: 0, y: 0),
                    endPoint: CGPoint(x: 0, y: size.height)
                )
            )
            ctx.stroke(line, with: .color(color.opacity(0.35)), lineWidth: 3.5)
            ctx.stroke(line, with: .color(color), lineWidth: 1.5)
        }
    }
}

// MARK: - Segmented LED Telemetry Bar
struct SegmentedBar: View {
    let fraction: Double
    let color: Color
    var segments: Int = 18

    var body: some View {
        let lit = Int((min(1.0, max(0.0, fraction)) * Double(segments)).rounded())
        HStack(spacing: 2) {
            ForEach(0..<segments, id: \.self) { idx in
                let isLit = idx < lit
                RoundedRectangle(cornerRadius: 1)
                    .fill(isLit ? color : color.opacity(0.11))
                    .shadow(color: isLit ? color.opacity(0.7) : .clear, radius: 2)
            }
        }
        .frame(height: 6)
    }
}

// MARK: - Fabric Telemetry Card
struct FabricCard: View {
    let title: String
    let subtitle: String
    let utilPct: Double?
    let primaryMetric: String
    let secondaryMetric: String
    let badge: String
    let accent: Color

    private var isActive: Bool { (utilPct ?? 0) >= 2.0 }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .center, spacing: 6) {
                Circle()
                    .fill(isActive ? accent : accent.opacity(0.28))
                    .frame(width: 6, height: 6)
                    .shadow(color: isActive ? accent : .clear, radius: 4)
                Text(title)
                    .font(.system(size: 10.5, weight: .black, design: .monospaced))
                    .foregroundColor(isActive ? Cyber.brightText : Cyber.brightText.opacity(0.82))
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(badge)
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(isActive ? Cyber.bg : accent)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(
                        RoundedRectangle(cornerRadius: 2)
                            .fill(isActive ? accent : accent.opacity(0.14))
                    )
                    .lineLimit(1)
            }

            HStack(alignment: .firstTextBaseline) {
                Text(utilPct.map { String(format: "%3.0f%%", $0) } ?? "—")
                    .font(.system(size: 19, weight: .heavy, design: .monospaced))
                    .foregroundColor(isActive ? accent : Cyber.dimText)
                    .monospacedDigit()
                Spacer()
                VStack(alignment: .trailing, spacing: 1) {
                    Text(primaryMetric)
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.brightText)
                        .monospacedDigit()
                        .lineLimit(1)
                    Text(secondaryMetric)
                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                        .foregroundColor(Cyber.dimText)
                        .monospacedDigit()
                        .lineLimit(1)
                }
            }

            if let utilPct { SegmentedBar(fraction: utilPct / 100.0, color: accent) }

            Text(subtitle)
                .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                .foregroundColor(Cyber.dimText.opacity(0.9))
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(
            ChamferRect(cut: 7)
                .fill(Cyber.cardBg.opacity(isActive ? 0.94 : 0.72))
        )
        .overlay(
            ChamferRect(cut: 7)
                .stroke(
                    isActive ? accent.opacity(0.85) : accent.opacity(0.24),
                    lineWidth: isActive ? 1.2 : 0.8
                )
        )
        .shadow(color: isActive ? accent.opacity(0.22) : .clear, radius: 8)
        .animation(.easeOut(duration: 0.18), value: isActive)
    }
}

// MARK: - Main Cyberpunk HUD View
struct CyberpunkHUDView: View {
    @ObservedObject var state: FrankensteinState
    let onTogglePin: (Bool) -> Void
    let onToggleMini: (Bool) -> Void
    let onSelectContext: (UInt32) -> Void
    let onSelectModel: (FrankensteinModel) -> Void
    let onDemoPulse: () -> Void
    let onResetStats: () -> Void
    let onCycleGrit: () -> Void
    let onClose: () -> Void

    private var accent: Color { Cyber.phaseColor(state.phase) }

    var body: some View {
        ZStack {
            ChamferRect(cut: state.miniMode ? 10 : 14)
                .fill(Cyber.bg.opacity(0.94))
            CyberBackdrop(accent: accent)
                .clipShape(ChamferRect(cut: state.miniMode ? 10 : 14))

            if state.miniMode {
                miniBarLayout
            } else {
                fullHudLayout
            }
        }
        .overlay(
            ChamferRect(cut: state.miniMode ? 10 : 14)
                .stroke(
                    LinearGradient(
                        colors: [accent.opacity(0.9), Cyber.magenta.opacity(0.55), Cyber.cyan.opacity(0.75)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 1.4
                )
        )
        .padding(2)
    }

    // MARK: - Sleek Mini Top-Bar Pill Mode
    private var miniBarLayout: some View {
        HStack(spacing: 12) {
            ZStack {
                WindowDragHandle()
                HStack(spacing: 7) {
                    Circle()
                        .fill(state.isReady ? accent : Cyber.amber)
                        .frame(width: 8, height: 8)
                        .shadow(color: accent, radius: 5)
                    Text("FRANKENSTEIN")
                        .font(.system(size: 11, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.brightText)
                    Text(state.phase)
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.bg)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(RoundedRectangle(cornerRadius: 2).fill(accent))
                }
            }
            .frame(width: 175)

            miniChip("AGNT", "\(state.activeSlots)/\(state.maxSlots)", state.activeSlots >= 2 ? Cyber.magenta : Cyber.emerald)
            miniChip("GPU", String(format: "%2.0f%%", state.gpuUtil), Cyber.cyan)
            miniChip("ANE", String(format: "%2.0f%%", state.aneUtil), Cyber.magenta)
            miniChip("TMU", String(format: "%2.0f%%", state.tmuUtil), Cyber.amber)
            miniChip("FPGA", state.fpgaUtil == nil ? "—" : (state.fpgaTBitOps > 0.1 ? String(format: "%.1fT", state.fpgaTBitOps) : "RDY"), Cyber.acidLime)
            miniChip("PF", formatTps(state.prefillTps), Cyber.cyan)
            miniChip("DEC", String(format: "%.1f", state.decodeTps), state.phase == "FUSED" ? Cyber.magenta : Cyber.emerald)
            miniChip("MTP", String(format: "K%d %.1fx", state.mtpK, state.mtpTokPerStep), Cyber.amber)
            miniChip("RAM", String(format: "%.1fG", state.memEngineGb), Cyber.violet)
            miniChip("HIT", String(format: "%.0f%%", state.cacheHitPct), Cyber.acidLime)

            Spacer(minLength: 2)

            if state.activeModel == .qwen4 && state.isReady {
                let hasVec = state.steerReady && state.steerAlpha >= 0.05
                let on = hasVec || state.thinkSeedEnabled
                let lbl = hasVec ? String(format: "GRIT +%.2g", state.steerAlpha) : (state.thinkSeedEnabled ? "GRIT SEED" : "GRIT OFF")
                let col: Color = hasVec ? Cyber.laserOrange : (state.thinkSeedEnabled ? Cyber.emerald : Cyber.dimText)
                cyberIconButton(label: lbl, active: on, color: col) {
                    onCycleGrit()
                }
            }
            cyberIconButton(label: state.statsResetFlash ? "RST✓" : "↻RST", active: state.statsResetFlash, color: Cyber.emerald) {
                onResetStats()
            }
            cyberIconButton(label: "FULL", active: false, color: Cyber.cyan) {
                state.miniMode = false
                onToggleMini(false)
            }
            cyberIconButton(label: state.alwaysOnTop ? "PIN" : "UNP", active: state.alwaysOnTop, color: Cyber.magenta) {
                state.alwaysOnTop.toggle()
                onTogglePin(state.alwaysOnTop)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private func miniChip(_ k: String, _ v: String, _ c: Color) -> some View {
        VStack(spacing: 1) {
            Text(k).font(.system(size: 7.5, weight: .bold, design: .monospaced)).foregroundColor(c.opacity(0.8))
            Text(v).font(.system(size: 11, weight: .black, design: .monospaced)).foregroundColor(Cyber.brightText).monospacedDigit()
        }
        .padding(.horizontal, 5)
        .padding(.vertical, 2)
        .background(RoundedRectangle(cornerRadius: 3).fill(c.opacity(0.10)))
    }

    // MARK: - Full Cyberpunk Command Console
    private var fullHudLayout: some View {
        VStack(spacing: 8) {
            headerBar

            if !state.isReady {
                bootBanner
            }

            heroSpeedometerRow

            // Row 1 of Silicon Fabrics (4 primary compute accelerators)
            HStack(spacing: 8) {
                FabricCard(
                    title: "\(state.hw.gpuCores)c METAL GPU",
                    subtitle: state.activeModel == .nemotron3
                        ? "23L Mamba-2 + 23L MoE + 6L NoPE • \(state.hwProfile)"
                        : ((state.activeModel == .muse15 ? "52L FQ4 + ViT-G/14" : "Apple \(state.chipName)")
                           + (state.engineTensorOps ? " • Neural Accel" : " • simdgroup") + " • \(state.hwProfile)"),
                    utilPct: state.gpuUtil,
                    primaryMetric: String(format: "%.0f GB/s", state.gpuBwGbs),
                    secondaryMetric: String(format: "%.1f ms/step", state.gpuMs),
                    badge: state.phase == "IDLE" ? "IDLE" : state.phase,
                    accent: Cyber.cyan
                )
                FabricCard(
                    title: "16c ANE h15g",
                    subtitle: state.activeModel == .nemotron3
                        ? "46-Model SRAM INT8 Shared+Gate"
                        : (state.activeModel == .muse15 ? "107-Model INT8 FFN+Gate • Zero-Copy" : "44-Model Fleet • Zero-Copy Event"),
                    utilPct: state.aneUtil,
                    primaryMetric: String(format: "%.1f TF", state.aneTflops),
                    secondaryMetric: "\(state.aneEvals) evals (\(String(format: "%.0f", state.aneEvalsSec))/s)",
                    badge: "\(state.aneModels) MOD",
                    accent: Cyber.magenta
                )
                FabricCard(
                    title: "HW TMU LUT",
                    subtitle: "1 KiB RG16F Texture Dequantizer",
                    utilPct: state.tmuUtil,
                    primaryMetric: String(format: "%.1f GLut/s", state.tmuGops),
                    secondaryMetric: state.activeModel == .nemotron3
                        ? "oQ4e 4-bit SwitchMLP + 8-bit Dense"
                        : (state.activeModel == .muse15 ? "FQ4 gs=256 + ViT I4A" : "MXFP4 + Q4_0 Zero-ALU"),
                    badge: "L1-LOCK",
                    accent: Cyber.amber
                )
                FabricCard(
                    title: "\(state.hw.amxUnits)x CPU AMX",
                    subtitle: state.activeModel == .nemotron3
                        ? "Accelerate SharedExpert Prefill"
                        : (state.activeModel == .muse15
                            ? (state.engineAmx ? "Raw FMA16 FFN+O_proj split" : "Raw AMX disabled")
                            : "Layer-1 PLE GEMM Double-Buf"),
                    utilPct: state.amxUtil,
                    primaryMetric: String(format: "%.0f GFLOPS", state.amxGflops),
                    secondaryMetric: "\(state.amxCalls) async calls",
                    badge: "AMX×\(state.hw.amxUnits)",
                    accent: Cyber.emerald
                )
            }

            // Row 2 of Silicon Fabrics (RT-Core + Soft-FPGA + NVMe SSD)
            HStack(spacing: 8) {
                FabricCard(
                    title: state.hw.hasHardwareRT ? "HW RT-CORE" : "SW BVH (NO HW RT)",
                    subtitle: state.activeModel == .nemotron3
                        ? "6L Global NoPE BVH • 1M Sparse"
                        : (state.activeModel == .muse15 ? "Quest AABB + Soft-FPGA Sparse 8K" : "4-Tree Ortho BVH • 1M Sparse QSA"),
                    utilPct: state.rtUtil,
                    primaryMetric: state.rtRaysSec > 0 ? String(format: "%.1f MRays/s", state.rtRaysSec / 1e6) : "\(state.rtQueries) \(state.rtUtil == nil ? "queries" : "rays")",
                    secondaryMetric: String(format: "%.1f MiB BVH • %u blks", state.rtBvhMb, state.rtBvhBlocks),
                    badge: "40×BVH",
                    accent: Cyber.violet
                )
                FabricCard(
                    title: "SOFT-FPGA bitop10",
                    subtitle: state.fpgaUtil == nil ? "Binary KV candidate scoring" : "163,840 1-bit LUT2/cyc • Binary KV",
                    utilPct: state.fpgaUtil,
                    primaryMetric: state.fpgaUtil == nil ? "Rate unavailable" : String(format: "%.1f TBitOps/s", state.fpgaTBitOps > 0 ? state.fpgaTBitOps : state.fpgaPeakTBitOps),
                    secondaryMetric: "\(formatBig(state.fpgaGates)) \(state.fpgaUtil == nil ? "est. gate ops" : "1-bit gates")",
                    badge: "SWAR32",
                    accent: Cyber.acidLime
                )
                FabricCard(
                    title: state.activeModel == .qwen4 ? "NVMe SSD OFFLOAD" : "UNIFIED RAM RESIDENT",
                    subtitle: state.activeModel == .nemotron3
                        ? "17.6 GB oQ4e + FP16 KV + DiskKV"
                        : (state.activeModel == .muse15 ? "17.8 GB INT4+ViT+DFlash2 → 0 SSD Stall" : "40.96 GB PLE Table → 0 B GPU RAM"),
                    utilPct: min(100.0, state.ssdReadsSec / 250.0),
                    primaryMetric: state.activeModel == .qwen4 ? String(format: "%.2f GB OFF", state.ssdOffloadGb) : "0.00 GB OFF",
                    secondaryMetric: state.activeModel == .qwen4 ? String(format: "%.1f MB • %.0fµs wait", state.ssdMbRead, state.ssdWaitUs) : "100% Zero-Copy MMap",
                    badge: state.activeModel == .qwen4 ? (state.ssdWaitUs < 25.0 && state.ssdReads > 0 ? "0µs HIDE" : "0B RAM") : "0 STALL",
                    accent: Cyber.laserOrange
                )
            }

            multiAgentSlotMatrix

            memoryAndContextStrip

            neuralTokenStream
        }
        .padding(11)
    }

    // MARK: - Header Bar
    private var headerBar: some View {
        HStack(spacing: 8) {
            ZStack(alignment: .leading) {
                WindowDragHandle()
                HStack(spacing: 8) {
                    ZStack {
                        Circle().fill(accent.opacity(0.25)).frame(width: 16, height: 16)
                        Circle().fill(state.isReady ? accent : Cyber.amber).frame(width: 8, height: 8)
                            .shadow(color: accent, radius: 6)
                    }
                    VStack(alignment: .leading, spacing: 0.5) {
                        HStack(spacing: 6) {
                            Text("FRANKENSTEIN // \(state.chipName)")
                                .font(.system(size: 12, weight: .black, design: .monospaced))
                                .foregroundColor(Cyber.brightText)
                                .lineLimit(1)
                            Text(state.phase)
                                .font(.system(size: 8.5, weight: .black, design: .monospaced))
                                .foregroundColor(Cyber.bg)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1.5)
                                .background(RoundedRectangle(cornerRadius: 2).fill(accent))
                        }
                        Text("\(state.activeModel.hudBanner) • \(state.activeClient)")
                            .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                            .foregroundColor(Cyber.dimText)
                            .lineLimit(1)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .frame(height: 30)

            // Active Model Hot-Swap Pill (QWEN4 | MUSE 1.5 | CASCADE 3)
            HStack(spacing: 2) {
                ForEach(FrankensteinModel.allCases, id: \.self) { m in
                    let sel = state.activeModel == m
                    let c: Color = (m == .muse15) ? Cyber.magenta : (m == .nemotron3 ? Cyber.acidLime : Cyber.cyan)
                    Button {
                        if !sel { onSelectModel(m) }
                    } label: {
                        Text(m.shortName)
                            .font(.system(size: 8.5, weight: .black, design: .monospaced))
                            .foregroundColor(sel ? Cyber.bg : c.opacity(0.85))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 4)
                            .background(RoundedRectangle(cornerRadius: 2).fill(sel ? c : c.opacity(0.10)))
                            .overlay(RoundedRectangle(cornerRadius: 2).stroke(c.opacity(sel ? 1.0 : 0.35), lineWidth: 0.7))
                    }
                    .buttonStyle(.plain)
                }
            }

            // Endpoint Copy Pill
            Button {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(state.endpointURL, forType: .string)
                state.copiedEndpoint = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { state.copiedEndpoint = false }
            } label: {
                HStack(spacing: 5) {
                    Circle()
                        .fill(state.serverRunning ? Cyber.emerald : Cyber.magenta)
                        .frame(width: 6, height: 6)
                    Text(state.copiedEndpoint ? "COPIED ✓" : "127.0.0.1:\(String(state.serverPort))/v1")
                        .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                        .foregroundColor(state.copiedEndpoint ? Cyber.emerald : Cyber.cyan)
                    Text("[\(state.reqCount)]")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.dimText)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(RoundedRectangle(cornerRadius: 3).fill(Cyber.cyan.opacity(0.10)))
                .overlay(RoundedRectangle(cornerRadius: 3).stroke(Cyber.cyan.opacity(0.45), lineWidth: 0.8))
            }
            .buttonStyle(.plain)

            // Context Window Preset Selector
            HStack(spacing: 2) {
                ctxButton("128K", 131072)
                ctxButton("256K", 262144)
                ctxButton("1M",   1048576)
            }

            if state.activeModel == .qwen4 && state.isReady {
                let hasVec = state.steerReady && state.steerAlpha >= 0.05
                let on = hasVec || state.thinkSeedEnabled
                let lbl = hasVec ? String(format: "GRIT +%.2g", state.steerAlpha) : (state.thinkSeedEnabled ? "GRIT SEED" : "GRIT OFF")
                let col: Color = hasVec ? Cyber.laserOrange : (state.thinkSeedEnabled ? Cyber.emerald : Cyber.dimText)
                cyberIconButton(label: lbl, active: on, color: col) {
                    onCycleGrit()
                }
                .help("Qwen4 grit mode: OFF (stock) -> SEED (on-manifold <think> seed) -> +0.25 -> +0.45 (decaying L20-L27 steer, tau=150)")
            }

            cyberIconButton(label: "⚡PULSE", active: false, color: Cyber.amber) {
                onDemoPulse()
            }
            .disabled(!state.isReady)

            cyberIconButton(label: state.statsResetFlash ? "RST✓" : "↻RST", active: state.statsResetFlash, color: Cyber.emerald) {
                onResetStats()
            }
            .help("Reset telemetry peaks, graphs, and counters")

            cyberIconButton(label: "MINI", active: false, color: Cyber.cyan) {
                state.miniMode = true
                onToggleMini(true)
            }

            cyberIconButton(label: state.alwaysOnTop ? "PIN✓" : "PIN", active: state.alwaysOnTop, color: Cyber.magenta) {
                state.alwaysOnTop.toggle()
                onTogglePin(state.alwaysOnTop)
            }

            Button(action: onClose) {
                Text("✕")
                    .font(.system(size: 10.5, weight: .black, design: .monospaced))
                    .foregroundColor(Cyber.magenta)
                    .frame(width: 22, height: 22)
                    .background(RoundedRectangle(cornerRadius: 3).fill(Cyber.magenta.opacity(0.14)))
                    .overlay(RoundedRectangle(cornerRadius: 3).stroke(Cyber.magenta.opacity(0.45), lineWidth: 0.8))
            }
            .buttonStyle(.plain)
        }
    }

    private func ctxButton(_ label: String, _ size: UInt32) -> some View {
        let sel = state.contextPreset == size
        return Button {
            if state.contextPreset != size {
                onSelectContext(size)
            }
        } label: {
            Text(label)
                .font(.system(size: 8.5, weight: .black, design: .monospaced))
                .foregroundColor(sel ? Cyber.bg : Cyber.violet)
                .padding(.horizontal, 5)
                .padding(.vertical, 4)
                .background(RoundedRectangle(cornerRadius: 2).fill(sel ? Cyber.violet : Cyber.violet.opacity(0.12)))
                .overlay(RoundedRectangle(cornerRadius: 2).stroke(Cyber.violet.opacity(0.45), lineWidth: 0.7))
        }
        .buttonStyle(.plain)
    }

    private func cyberIconButton(label: String, active: Bool, color: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(label)
                .font(.system(size: 9, weight: .black, design: .monospaced))
                .foregroundColor(active ? Cyber.bg : color)
                .padding(.horizontal, 7)
                .padding(.vertical, 4)
                .background(RoundedRectangle(cornerRadius: 3).fill(active ? color : color.opacity(0.12)))
                .overlay(RoundedRectangle(cornerRadius: 3).stroke(color.opacity(0.55), lineWidth: 0.8))
        }
        .buttonStyle(.plain)
    }

    // MARK: - Boot Sequence Bar
    private var bootBanner: some View {
        let isErr = (state.phase == "ERROR" || state.phase == "CRASH" || state.phase == "NO WEIGHTS")
        let tint = isErr ? Cyber.magenta : Cyber.amber
        return HStack(spacing: 10) {
            Text(isErr ? state.phase : "BOOT \(Int(state.bootPct))%")
                .font(.system(size: 10, weight: .black, design: .monospaced))
                .foregroundColor(tint)
            if !isErr {
                SegmentedBar(fraction: state.bootPct / 100.0, color: tint, segments: 28)
            }
            Text(state.bootStage)
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .foregroundColor(Cyber.brightText)
                .lineLimit(1)
                .truncationMode(.tail)
            if isErr { Spacer() }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(ChamferRect(cut: 6).fill(tint.opacity(0.10)))
        .overlay(ChamferRect(cut: 6).stroke(tint.opacity(0.65), lineWidth: 1))
    }

    // MARK: - Hero Speedometer Triad (Prefill / Decode / MTP)
    private var heroSpeedometerRow: some View {
        HStack(spacing: 8) {
            // Prefill Pod (Aggregate Processed Prefill Velocity across active chunks & slots)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("PREFILL VELOCITY")
                        .font(.system(size: 9.5, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.cyan)
                    Spacer()
                    Text("PEAK \(formatTps(state.peakPrefillTps))")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.dimText)
                }
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(formatTps(state.prefillTps))
                        .font(.system(size: 30, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.cyan)
                        .shadow(color: Cyber.cyan.opacity(0.45), radius: 8)
                        .monospacedDigit()
                    Text("tok/s")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.cyan.opacity(0.75))
                    Spacer()
                    Text(state.activeModel == .nemotron3 ? "23M+23E+6A • ANE46" : (state.activeModel == .muse15 ? "3-WAY GPU+ANE+AMX" : "44-ANE+FLAT64"))
                        .font(.system(size: 8, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.magenta)
                }
                NeonSparkline(values: state.prefillHistory, color: Cyber.cyan, floorMax: 1400)
                    .frame(height: 28)
            }
            .padding(.horizontal, 11)
            .padding(.vertical, 8)
            .background(ChamferRect(cut: 8).fill(Cyber.cardBg.opacity(0.88)))
            .overlay(ChamferRect(cut: 8).stroke(Cyber.cyan.opacity(state.phase == "PREFILL" ? 0.9 : 0.32), lineWidth: state.phase == "PREFILL" ? 1.4 : 0.9))

            // Decode Pod
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("DECODE VELOCITY")
                        .font(.system(size: 9.5, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.emerald)
                    Spacer()
                    Text(String(format: "PEAK %.1f", state.peakDecodeTps))
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.dimText)
                }
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text(String(format: "%.1f", state.decodeTps))
                        .font(.system(size: 30, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.emerald)
                        .shadow(color: Cyber.emerald.opacity(0.45), radius: 8)
                        .monospacedDigit()
                    Text("tok/s")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.emerald.opacity(0.75))
                    Spacer()
                    Text(state.phase == "FUSED" ? "FUSED ×\(state.activeSlots) AGG" : "\(state.totalTokensGen) TOT")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundColor(state.phase == "FUSED" ? Cyber.magenta : Cyber.dimText)
                }
                NeonSparkline(values: state.decodeHistory, color: state.phase == "FUSED" ? Cyber.magenta : Cyber.emerald, floorMax: 180)
                    .frame(height: 28)
            }
            .padding(.horizontal, 11)
            .padding(.vertical, 8)
            .background(ChamferRect(cut: 8).fill(Cyber.cardBg.opacity(0.88)))
            .overlay(ChamferRect(cut: 8).stroke(
                (state.phase == "FUSED" ? Cyber.magenta : Cyber.emerald).opacity((state.phase == "DECODE" || state.phase == "FUSED") ? 0.9 : 0.32),
                lineWidth: (state.phase == "DECODE" || state.phase == "FUSED") ? 1.4 : 0.9
            ))

            // Speculator / Hybrid-SSM Pod
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text(state.activeModel == .nemotron3
                         ? (state.mtpK > 0 ? "EAGLE-3 + 4G SPECULATOR" : "HYBRID MAMBA-2 + MoE")
                         : (state.activeModel == .muse15
                            ? "DFLASH-2 B16 SPECULATOR"
                            : (state.phase == "FUSED" && state.activeSlots == 2 ? "FUSED S=2 • MTP-K1" : "ADAPTIVE MTP-K\(state.mtpK)")))
                        .font(.system(size: 9.5, weight: .black, design: .monospaced))
                        .foregroundColor((state.activeModel == .nemotron3 && state.mtpK == 0) ? Cyber.acidLime : (state.phase == "FUSED" && state.activeSlots == 2 ? Cyber.magenta : Cyber.amber))
                    Spacer()
                    Text((state.activeModel == .nemotron3 && state.mtpK == 0) ? "3.2B ACT" : String(format: "%.0f%% ACC", state.mtpAcceptPct))
                        .font(.system(size: 9, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.bg)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(RoundedRectangle(cornerRadius: 2).fill((state.activeModel == .nemotron3 && state.mtpK == 0) ? Cyber.acidLime : Cyber.amber))
                }
                HStack(alignment: .firstTextBaseline, spacing: 4) {
                    Text((state.activeModel == .nemotron3 && state.mtpK == 0) ? "6/128" : String(format: "%.2f", state.mtpTokPerStep))
                        .font(.system(size: 30, weight: .black, design: .monospaced))
                        .foregroundColor((state.activeModel == .nemotron3 && state.mtpK == 0) ? Cyber.acidLime : Cyber.amber)
                        .shadow(color: ((state.activeModel == .nemotron3 && state.mtpK == 0) ? Cyber.acidLime : Cyber.amber).opacity(0.45), radius: 8)
                        .monospacedDigit()
                    Text((state.activeModel == .nemotron3 && state.mtpK == 0) ? "experts + 1 sh" : (state.phase == "FUSED" && state.activeSlots == 2 ? "tok/agent" : "tok/step"))
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundColor(((state.activeModel == .nemotron3 && state.mtpK == 0) ? Cyber.acidLime : Cyber.amber).opacity(0.75))
                    Spacer()
                }
                // Dynamic pipeline indicator
                HStack(spacing: 3) {
                    if state.activeModel == .nemotron3 && state.mtpK == 0 {
                        mtpSlot("23M", lit: true, color: Cyber.acidLime)
                        mtpSlot("23E", lit: true, color: Cyber.cyan)
                        mtpSlot("6A", lit: true, color: Cyber.magenta)
                        mtpSlot("FP16", lit: true, color: Cyber.amber)
                        Spacer(minLength: 2)
                        Text("1M CTX")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundColor(Cyber.dimText)
                    } else {
                        mtpSlot("TGT", lit: true, color: Cyber.cyan)
                        ForEach(1...(state.activeModel == .nemotron3 ? 6 : max(2, min(6, state.mtpK))), id: \.self) { idx in
                            mtpSlot("D\(idx)", lit: state.mtpTokPerStep >= Double(idx) + 0.35, color: state.phase == "FUSED" && state.activeSlots == 2 ? Cyber.magenta : Cyber.amber)
                        }
                        Spacer(minLength: 2)
                        Text("\(state.mtpAccepted)/\(state.mtpDrafted)")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundColor(Cyber.dimText)
                            .monospacedDigit()
                    }
                }
                .frame(height: 24)
            }
            .padding(.horizontal, 11)
            .padding(.vertical, 8)
            .background(ChamferRect(cut: 8).fill(Cyber.cardBg.opacity(0.88)))
            .overlay(ChamferRect(cut: 8).stroke(Cyber.amber.opacity((state.phase == "DECODE" || (state.phase == "FUSED" && state.activeSlots == 2)) ? 0.80 : 0.30), lineWidth: 1))
        }
    }

    private func mtpSlot(_ label: String, lit: Bool, color: Color) -> some View {
        Text(label)
            .font(.system(size: 8.5, weight: .black, design: .monospaced))
            .foregroundColor(lit ? Cyber.bg : color.opacity(0.5))
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(RoundedRectangle(cornerRadius: 2).fill(lit ? color : color.opacity(0.12)))
            .shadow(color: lit ? color.opacity(0.55) : .clear, radius: 4)
    }

    // MARK: - 4-Slot Multi-Agent Continuous Batching + Prefix KV Cache Matrix
    private var multiAgentSlotMatrix: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Text("CONCURRENT AGENT SLOTS [\(state.activeSlots)/\(state.maxSlots)]")
                    .font(.system(size: 9, weight: .black, design: .monospaced))
                    .foregroundColor(state.activeSlots >= 2 ? Cyber.magenta : Cyber.cyan)
                Text(state.activeSlots >= 2 ? "FUSED MULTI-SESSION GPU PASS" : "DUAL-CHECKPOINT PREFIX CACHE ACTIVE")
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .foregroundColor(Cyber.dimText)
                Spacer()
                HStack(spacing: 5) {
                    Text("KV CACHE HIT")
                        .font(.system(size: 8, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.dimText)
                    Text(String(format: "%.0f%%", state.cacheHitPct))
                        .font(.system(size: 9, weight: .black, design: .monospaced))
                        .foregroundColor(state.cacheHitPct > 0 ? Cyber.bg : Cyber.acidLime)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(RoundedRectangle(cornerRadius: 2).fill(state.cacheHitPct > 0 ? Cyber.acidLime : Cyber.acidLime.opacity(0.14)))
                    Text("\(formatBig(state.cachedTokensTotal)) SAVED")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.acidLime.opacity(0.9))
                        .monospacedDigit()
                }
            }

            HStack(spacing: 6) {
                ForEach(state.slots) { sl in
                    slotMiniCard(sl)
                }
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(ChamferRect(cut: 6).fill(Cyber.cardBg.opacity(0.84)))
        .overlay(ChamferRect(cut: 6).stroke(
            (state.activeSlots >= 2 ? Cyber.magenta : Cyber.cyan).opacity(state.activeSlots > 0 ? 0.52 : 0.24),
            lineWidth: state.activeSlots >= 2 ? 1.2 : 0.8
        ))
    }

    private func slotMiniCard(_ sl: SlotStatus) -> some View {
        let color: Color = {
            if sl.state.hasPrefix("FUSED") { return Cyber.magenta }
            if sl.state.hasPrefix("COPY-") { return Cyber.acidLime }
            if sl.state.hasPrefix("MTP-")  { return Cyber.emerald }
            if sl.state == "VISION"        { return Cyber.violet }
            if sl.state == "PREFILL"       { return Cyber.cyan }
            if sl.state == "DECODE" || sl.state == "MONO" { return Cyber.emerald }
            if sl.state == "WARM"          { return Cyber.violet }
            return Cyber.dimText
        }()
        let isHot = sl.state.hasPrefix("FUSED") || sl.state.hasPrefix("COPY-") || sl.state.hasPrefix("MTP-") || sl.state == "PREFILL" || sl.state == "VISION" || sl.state == "DECODE" || sl.state == "MONO"
        let isWarm = sl.state == "WARM"
        let hitPct = sl.prompt > 0 ? Int((Double(sl.cached) * 100.0 / Double(sl.prompt)).rounded()) : 0
        let posStr = sl.pos >= 1000 ? String(format: "%.1fK", Double(sl.pos) / 1000.0) : "\(sl.pos)"

        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 4) {
                Circle()
                    .fill(isHot ? color : (isWarm ? color.opacity(0.75) : color.opacity(0.22)))
                    .frame(width: 5, height: 5)
                    .shadow(color: isHot ? color : .clear, radius: 3)
                Text("S\(sl.id)")
                    .font(.system(size: 9.5, weight: .black, design: .monospaced))
                    .foregroundColor(isHot || isWarm ? Cyber.brightText : Cyber.dimText)
                Text(sl.client.isEmpty ? "OPEN" : sl.client)
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(isHot ? color : Cyber.dimText)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(sl.state)
                    .font(.system(size: 7.5, weight: .black, design: .monospaced))
                    .foregroundColor(isHot ? Cyber.bg : color)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(RoundedRectangle(cornerRadius: 2).fill(isHot ? color : color.opacity(0.14)))
            }

            HStack(spacing: 4) {
                Text("CTX \(posStr)")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundColor(sl.pos > 0 ? Cyber.brightText.opacity(0.92) : Cyber.dimText.opacity(0.6))
                    .monospacedDigit()
                if hitPct > 0 {
                    Text("⚡\(hitPct)%")
                        .font(.system(size: 8, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.acidLime)
                }
                Spacer(minLength: 2)
                if isHot && sl.tps > 0.1 {
                    Text("\(formatTps(sl.tps)) t/s")
                        .font(.system(size: 8.5, weight: .black, design: .monospaced))
                        .foregroundColor(color)
                        .monospacedDigit()
                } else if isWarm {
                    Text("CACHED")
                        .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.violet.opacity(0.9))
                } else {
                    Text("IDLE")
                        .font(.system(size: 7.5, weight: .medium, design: .monospaced))
                        .foregroundColor(Cyber.dimText.opacity(0.5))
                }
            }
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 5)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 3).fill(Color.black.opacity(isHot ? 0.45 : 0.25)))
        .overlay(RoundedRectangle(cornerRadius: 3).stroke(color.opacity(isHot ? 0.85 : (isWarm ? 0.45 : 0.18)), lineWidth: isHot ? 1.1 : 0.7))
    }

    // MARK: - Unified Memory (48GB) + Context Bar
    private var memoryAndContextStrip: some View {
        HStack(spacing: 8) {
            // Unified Memory Breakdown
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("UNIFIED MEMORY (\(String(format: "%.0f", state.totalRamGb)) GB)")
                        .font(.system(size: 9, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.cyan)
                    Spacer()
                    Text(String(format: "ENGINE %.2fG  •  KV %.2fG (%@)  •  SYS %.1fG",
                                state.memEngineGb, state.memKvGb, state.kvQuant.uppercased(), state.sysUsedRamGb))
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.brightText)
                        .monospacedDigit()
                }
                GeometryReader { geo in
                    let tot = max(1.0, state.totalRamGb)
                    let engW = max(0, (state.memEngineGb - state.memKvGb) / tot) * geo.size.width
                    let kvW  = max(0, state.memKvGb / tot) * geo.size.width
                    let othW = max(0, (state.sysUsedRamGb - state.memEngineGb) / tot) * geo.size.width
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 2).fill(Color.white.opacity(0.06))
                        HStack(spacing: 1) {
                            Rectangle().fill(Cyber.cyan).frame(width: min(geo.size.width, engW))
                            Rectangle().fill(Cyber.magenta).frame(width: min(geo.size.width, kvW))
                            Rectangle().fill(Cyber.dimText.opacity(0.45)).frame(width: min(geo.size.width, othW))
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 2))
                    }
                }
                .frame(height: 8)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(ChamferRect(cut: 6).fill(Cyber.cardBg.opacity(0.82)))
            .overlay(ChamferRect(cut: 6).stroke(Cyber.cyan.opacity(0.26), lineWidth: 0.8))

            // Context Window + SSD Offload Ratio
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("CONTEXT WINDOW")
                        .font(.system(size: 9, weight: .black, design: .monospaced))
                        .foregroundColor(Cyber.violet)
                    Spacer()
                    Text("\(state.ctxPos) / \(state.ctxMax / 1024)K")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundColor(Cyber.brightText)
                        .monospacedDigit()
                }
                SegmentedBar(fraction: Double(state.ctxPos) / Double(max(1, state.ctxMax)), color: Cyber.violet, segments: 20)
            }
            .frame(width: 245)
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(ChamferRect(cut: 6).fill(Cyber.cardBg.opacity(0.82)))
            .overlay(ChamferRect(cut: 6).stroke(Cyber.violet.opacity(0.28), lineWidth: 0.8))
        }
    }

    // MARK: - Live Neural Token Stream Ribbon
    private var neuralTokenStream: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Text("NEURAL STREAM")
                    .font(.system(size: 9, weight: .black, design: .monospaced))
                    .foregroundColor(Cyber.emerald)
                Text(state.lastPromptPreview)
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .foregroundColor(Cyber.dimText)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer()
                HStack(spacing: 6) {
                    legendDot("MTP", Cyber.amber)
                    legendDot("TGT", Cyber.cyan)
                    legendDot("THK", Cyber.violet)
                    legendDot("TOOL", Cyber.magenta)
                }
            }

            ScrollViewReader { proxy in
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        if state.recentTokens.isEmpty {
                            Text("▸ READY FOR PI-DOT-DEV OR OPENAI API REQUEST ON HTTP://127.0.0.1:\(String(state.serverPort))/V1 ...")
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundColor(Cyber.dimText.opacity(0.75))
                        } else {
                            ForEach(state.recentTokens) { pill in
                                let c = pillColor(pill.source)
                                Text(pill.text)
                                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                    .foregroundColor(Cyber.brightText)
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 2)
                                    .background(RoundedRectangle(cornerRadius: 2).fill(c.opacity(0.18)))
                                    .overlay(
                                        Rectangle().fill(c).frame(width: 2),
                                        alignment: .leading
                                    )
                                    .id(pill.id)
                            }
                        }
                    }
                    .padding(.vertical, 2)
                }
                .onChange(of: state.recentTokens.count) { _, _ in
                    if let last = state.recentTokens.last {
                        proxy.scrollTo(last.id, anchor: .trailing)
                    }
                }
            }
            .frame(height: 24)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(ChamferRect(cut: 6).fill(Color.black.opacity(0.45)))
        .overlay(ChamferRect(cut: 6).stroke(Cyber.emerald.opacity(0.28), lineWidth: 0.8))
    }

    private func legendDot(_ label: String, _ color: Color) -> some View {
        HStack(spacing: 3) {
            Rectangle().fill(color).frame(width: 6, height: 6)
            Text(label).font(.system(size: 8, weight: .bold, design: .monospaced)).foregroundColor(color.opacity(0.9))
        }
    }

    private func pillColor(_ src: TokenSource) -> Color {
        switch src {
        case .mtpAccepted: return Cyber.amber
        case .target, .prefill: return Cyber.cyan
        case .thinking: return Cyber.violet
        case .toolCall: return Cyber.magenta
        }
    }

    private func formatTps(_ v: Double) -> String {
        if v >= 1_000_000 { return String(format: "%.2fM", v / 1e6) }
        if v >= 10_000 { return String(format: "%.1fK", v / 1e3) }
        return String(format: "%.0f", v)
    }

    private func formatBig(_ n: UInt64) -> String {
        if n >= 1_000_000_000_000 { return String(format: "%.2fT", Double(n) / 1e12) }
        if n >= 1_000_000_000 { return String(format: "%.2fB", Double(n) / 1e9) }
        if n >= 1_000_000 { return String(format: "%.1fM", Double(n) / 1e6) }
        if n >= 1_000 { return String(format: "%.1fK", Double(n) / 1e3) }
        return "\(n)"
    }
}
