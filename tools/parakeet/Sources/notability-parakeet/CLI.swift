import AVFoundation
import FluidAudio
import Foundation

struct Offsets: Encodable {
    let from: UInt64
    let to: UInt64
}
struct Segment: Encodable {
    let offsets: Offsets
    let text: String
}
struct Transcript: Encodable {
    let transcription: [Segment]
}
enum Failure: Error {
    case arguments, format, buffer, missingTimings
}

private struct VocabularyBoost {
    let vocabulary: CustomVocabularyContext
    let spotter: CtcKeywordSpotter
    let rescorer: VocabularyRescorer

    static func load(ctcDirectory: URL) async throws -> VocabularyBoost? {
        let env = ProcessInfo.processInfo.environment
        let context = (env["NOTABILITY_VOCABULARY_CONTEXT"] ?? "").lowercased()
        var terms: [String] = []
        if let path = env["NOTABILITY_VOCABULARY_CONTEXTS"],
           FileManager.default.fileExists(atPath: path) {
            let groups = try JSONDecoder().decode(
                [String: [String]].self, from: Data(contentsOf: URL(fileURLWithPath: path)))
            for (keyword, vocabulary) in groups where context.contains(keyword.lowercased()) {
                terms += vocabulary
            }
        }
        // Operator-provided terms live locally, never in the public repository.
        if let path = env["NOTABILITY_VOCABULARY_FILE"],
           FileManager.default.fileExists(atPath: path) {
            terms += try String(contentsOfFile: path, encoding: .utf8)
                .split(whereSeparator: { $0.isNewline }).map(String.init)
        }
        terms = Array(Set(terms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && !$0.hasPrefix("#") })).sorted()
        guard !terms.isEmpty else { return nil }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        try terms.joined(separator: "\n").write(to: file, atomically: true, encoding: .utf8)
        let models = try await CtcModels.downloadAndLoad(to: ctcDirectory, variant: .ctc110m)
        let tokenizer = try await CtcTokenizer.load(from: ctcDirectory)
        let parsed = try CustomVocabularyContext.loadFromSimpleFormat(from: file)
        let vocabulary = CustomVocabularyContext(terms: parsed.terms.compactMap { term in
            let tokens = tokenizer.encode(term.text)
            guard !tokens.isEmpty else { return nil }
            return CustomVocabularyTerm(text: term.text, weight: term.weight,
                                        aliases: term.aliases, tokenIds: nil, ctcTokenIds: tokens)
        })
        let spotter = CtcKeywordSpotter(models: models, blankId: models.vocabulary.count)
        let rescorer = try await VocabularyRescorer.create(
            spotter: spotter, vocabulary: vocabulary,
            ctcModelDirectory: ctcDirectory)
        return VocabularyBoost(vocabulary: vocabulary, spotter: spotter, rescorer: rescorer)
    }
}

private func tokenText(_ tokens: [TokenTiming]) -> String {
    tokens.map { $0.token.replacingOccurrences(of: "▁", with: " ") }
        .joined().trimmingCharacters(in: .whitespacesAndNewlines)
}

// Split at word boundaries, using punctuation, pauses and actual token times.
private func tokenGroups(_ tokens: [TokenTiming]) -> [[TokenTiming]] {
    var groups: [[TokenTiming]] = []
    var current: [TokenTiming] = []
    for token in tokens where !["", "<blank>", "<pad>"].contains(token.token) {
        if let first = current.first, let last = current.last,
           token.token.first.map({ $0.isWhitespace || $0 == "▁" }) == true {
            let duration = last.endTime - first.startTime
            let endsSentence = last.token.last.map { ".!?".contains($0) } ?? false
            if duration >= 12 || (duration >= 2 && endsSentence)
                || token.startTime - last.endTime >= 0.8 {
                groups.append(current)
                current = []
            }
        }
        current.append(token)
    }
    if !current.isEmpty { groups.append(current) }
    return groups
}

@main struct CLI {
    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        if args == ["--version"] {
            print("notability-parakeet 0.3.1 (Parakeet TDT v3 with vocabulary rescoring)")
            return
        }
        guard args == ["--prepare"] || args.count == 2 else { throw Failure.arguments }
        let root = URL(fileURLWithPath:
            ProcessInfo.processInfo.environment["NOTABILITY_MODELS_DIR"] ?? "library/ml/models",
            isDirectory: true).appendingPathComponent("parakeet", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let asrDirectory = root.appendingPathComponent(
            AsrModels.defaultCacheDirectory(for: .v3).lastPathComponent, isDirectory: true)
        let ctcDirectory = root.appendingPathComponent(
            CtcModels.defaultCacheDirectory(for: .ctc110m).lastPathComponent, isDirectory: true)
        let models = try await AsrModels.downloadAndLoad(to: asrDirectory, version: .v3)
        if args == ["--prepare"] {
            _ = try await CtcModels.downloadAndLoad(to: ctcDirectory, variant: .ctc110m)
            return
        }
        let boost = try await VocabularyBoost.load(ctcDirectory: ctcDirectory)
        let manager = AsrManager(config: .default)
        try await manager.loadModels(models)
        let audio = try AVAudioFile(forReading: URL(fileURLWithPath: args[0]),
                                    commonFormat: .pcmFormatFloat32, interleaved: false)
        guard audio.processingFormat.channelCount == 1,
              audio.processingFormat.sampleRate == 16000 else { throw Failure.format }
        let frameLimit: AVAudioFrameCount = 60 * 16000
        guard let buffer = AVAudioPCMBuffer(pcmFormat: audio.processingFormat,
                                            frameCapacity: frameLimit) else { throw Failure.buffer }
        var segments: [Segment] = []
        while audio.framePosition < audio.length {
            let base = Double(audio.framePosition) / 16000
            try audio.read(into: buffer, frameCount: AVAudioFrameCount(min(Int64(frameLimit), audio.length - audio.framePosition)))
            guard buffer.frameLength > 0, let channel = buffer.floatChannelData?[0] else { throw Failure.buffer }
            let samples = Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
            var decoderState = try TdtDecoderState()
            let result = try await manager.transcribe(samples, decoderState: &decoderState)
            let text = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if text.isEmpty { continue }
            let duration = Double(buffer.frameLength) / 16000
            let timings = result.tokenTimings ?? []
            let groups = tokenGroups(timings)
            // Preserve the original model text if token reconstruction differs.
            // Never silently drop words to obtain more precise timestamps.
            let reconstructed = groups.map { tokenText($0) }.joined(separator: " ")
            let aligned = !groups.isEmpty
                && reconstructed.filter { !$0.isWhitespace } == text.filter { !$0.isWhitespace }
            let pieces = aligned ? groups.map { (tokenText($0), $0) } : [(text, timings)]
            let acoustic: CtcKeywordSpotter.SpotKeywordsResult?
            if let boost, aligned {
                acoustic = try await boost.spotter.spotKeywordsWithLogProbs(
                    audioSamples: samples, customVocabulary: boost.vocabulary)
            } else {
                acoustic = nil
            }
            for (original, tokens) in pieces {
                var finalText = original
                if aligned, let boost, let acoustic, !acoustic.logProbs.isEmpty,
                   !tokens.isEmpty {
                    let rescored = boost.rescorer.ctcTokenRescore(
                        transcript: original, tokenTimings: tokens,
                        logProbs: acoustic.logProbs, frameDuration: acoustic.frameDuration,
                        cbw: 3.0, minSimilarity: 0.65)
                    if rescored.wasModified, !rescored.text.isEmpty { finalText = rescored.text }
                }
                let first = tokens.first?.startTime ?? 0
                let last = tokens.last?.endTime ?? duration
                let start = min(duration, max(0, first.isFinite ? first : 0))
                let end = min(duration, max(start, last.isFinite ? last : duration))
                segments.append(Segment(offsets: Offsets(from: UInt64((base + start) * 1000),
                                                         to: UInt64((base + end) * 1000)), text: finalText))
            }
        }
        let data = try JSONEncoder().encode(Transcript(transcription: segments))
        try data.write(to: URL(fileURLWithPath: args[1]), options: .atomic)
    }
}
