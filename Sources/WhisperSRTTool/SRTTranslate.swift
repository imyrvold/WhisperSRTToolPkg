import Foundation

// MARK: - Errors

struct RuntimeError: Error, CustomStringConvertible {
    let description: String
}

// MARK: - Helpers

func expandTilde(_ path: String) -> String {
    if path.hasPrefix("~") {
        return (path as NSString).expandingTildeInPath
    }
    return path
}

func fileExists(_ path: String) -> Bool {
    FileManager.default.fileExists(atPath: path)
}

func ensureParentDir(for path: String) throws {
    let url = URL(fileURLWithPath: path)
    let dir = url.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
}

func env(_ name: String) -> String? { ProcessInfo.processInfo.environment[name] }

// MARK: - OpenAI (Responses API) — native Swift translator

struct OpenAIAPIErrorEnvelope: Decodable {
    struct APIError: Decodable {
        let message: String
        let type: String?
        let param: String?
        let code: String?
    }
    let error: APIError
}

struct OpenAIResponsesResponse: Decodable {
    struct OutputItem: Decodable {
        struct ContentItem: Decodable {
            let type: String
            let text: String?
        }
        let type: String
        let role: String?
        let content: [ContentItem]?
    }

    struct ResponseError: Decodable {
        let message: String
        let type: String?
        let param: String?
        let code: String?
    }

    let id: String?
    let status: String?
    let error: ResponseError?
    let output: [OutputItem]?
}

struct OpenAIResponsesRequest: Encodable {
    struct InputItem: Encodable {
        let role: String
        let content: String
    }
    struct Reasoning: Encodable {
        let effort: String
    }

    let model: String
    let input: [InputItem]
    let reasoning: Reasoning?
    let max_output_tokens: Int?
}

final class LockedBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: T?

    init(_ value: T? = nil) {
        self.value = value
    }

    func set(_ newValue: T?) {
        lock.lock()
        value = newValue
        lock.unlock()
    }

    func get() -> T? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

func httpPostJSONSync(url: URL, apiKey: String, jsonBody: Data) throws -> Data {
    var req = URLRequest(url: url)
    req.httpMethod = "POST"
    req.httpBody = jsonBody
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

    let sem = DispatchSemaphore(value: 0)

    let dataBox = LockedBox<Data>()
    let errBox = LockedBox<Error>()

    URLSession.shared.dataTask(with: req) { data, response, error in
        defer { sem.signal() }

        if let error {
            errBox.set(error)
            return
        }

        guard let http = response as? HTTPURLResponse else {
            errBox.set(RuntimeError(description: "Ugyldig HTTP-respons fra OpenAI"))
            return
        }

        guard (200...299).contains(http.statusCode) else {
            if let data,
               let env = try? JSONDecoder().decode(OpenAIAPIErrorEnvelope.self, from: data) {
                errBox.set(RuntimeError(description: "OpenAI-feil (\(http.statusCode)): \(env.error.message)"))
            } else {
                let body = data.flatMap { String(data: $0, encoding: .utf8) } ?? "(ingen body)"
                errBox.set(RuntimeError(description: "OpenAI-feil (\(http.statusCode)): \(body)"))
            }
            return
        }

        dataBox.set(data ?? Data())
    }.resume()

    sem.wait()

    if let err = errBox.get() { throw err }
    return dataBox.get() ?? Data()
}

func extractOutputText(from response: OpenAIResponsesResponse) -> String {
    var parts: [String] = []
    for item in response.output ?? [] {
        guard item.type == "message" else { continue }
        for c in item.content ?? [] {
            if c.type == "output_text", let t = c.text {
                parts.append(t)
            }
        }
    }
    return parts.joined(separator: "")
}

func openAITranslateBatch(
    lines: [String],
    fullTargetLanguage: String,
    model: String,
    reasoningEffort: String,
    maxOutputTokens: Int,
    apiKey: String
) throws -> [String] {
    let batchText = lines.joined(separator: "\n")
    let prompt =
        "Translate the following movie subtitle lines directly to \(fullTargetLanguage). " +
        "Keep the tone natural. Do not merge lines. " +
        "Return exactly the same number of lines as input. " +
        "Do not include line numbers or timestamps, just the text.\n\n" +
        batchText

    let url = URL(string: "https://api.openai.com/v1/responses")!

    // Some models (e.g. gpt-4o-mini) do not support reasoning.effort.
    // Only include it for GPT-5* models.
    let reasoning: OpenAIResponsesRequest.Reasoning? = {
        let v = reasoningEffort.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !v.isEmpty else { return nil }
        guard model.lowercased().hasPrefix("gpt-5") else { return nil }
        return .init(effort: v)
    }()

    let reqObj = OpenAIResponsesRequest(
        model: model,
        input: [.init(role: "user", content: prompt)],
        reasoning: reasoning,
        max_output_tokens: maxOutputTokens
    )

    let encoder = JSONEncoder()
    encoder.outputFormatting = []
    let body = try encoder.encode(reqObj)

    let data = try httpPostJSONSync(url: url, apiKey: apiKey, jsonBody: body)
    let decoded = try JSONDecoder().decode(OpenAIResponsesResponse.self, from: data)

    if let err = decoded.error {
        throw RuntimeError(description: "OpenAI-feil: \(err.message)")
    }

    let text = extractOutputText(from: decoded).trimmingCharacters(in: .whitespacesAndNewlines)
    // Split preserving empty trailing lines as best as possible
    var out = text.components(separatedBy: "\n")

    // Enforce exact line count
    if out.count != lines.count {
        if out.count < lines.count {
            out.append(contentsOf: Array(repeating: "", count: lines.count - out.count))
        } else {
            out = Array(out.prefix(lines.count))
        }
    }

    return out
}

func computeSrtOutputPath(inputFile: String, targetLang: String) -> String {
    let pattern = "\\.[a-z0-9-]+\\.original\\.srt$"
    if let re = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) {
        let range = NSRange(location: 0, length: inputFile.utf16.count)
        if re.firstMatch(in: inputFile, options: [], range: range) != nil {
            let replacement = ".\(targetLang).srt"
            return re.stringByReplacingMatches(in: inputFile, options: [], range: range, withTemplate: replacement)
        }
    }
    if inputFile.contains(".original.") {
        return inputFile.replacingOccurrences(of: ".original.", with: ".\(targetLang).")
    }
    let nsPath = inputFile as NSString
    if nsPath.pathExtension.lowercased() == "srt" {
        let dir = nsPath.deletingLastPathComponent
        let base = nsPath.lastPathComponent as NSString
        let nameWithoutExtension = base.deletingPathExtension
        let outputName = "\(nameWithoutExtension).\(targetLang).srt"

        if dir.isEmpty || dir == "." {
            return outputName
        }
        return (dir as NSString).appendingPathComponent(outputName)
    }
    return inputFile + ".\(targetLang).srt"
}

func translateSrtNative(inputFile: String, targetLang: String) throws {
    let langMap: [String: String] = [
        "no": "Norwegian",
        "nb": "Norwegian Bokmål",
        "nn": "Norwegian Nynorsk",
        "en": "English",
        "ru": "Russian",
        "es": "Spanish",
        "fr": "French",
        "de": "German"
    ]

    let fullLang = langMap[targetLang] ?? targetLang

    guard let apiKey = env("OPENAI_API_KEY"), !apiKey.isEmpty else {
        throw RuntimeError(description: "Fant ikke OPENAI_API_KEY. Sett den som miljøvariabel.")
    }

    let model = env("OPENAI_MODEL") ?? "gpt-5-mini"
    let reasoningEffort = env("OPENAI_REASONING_EFFORT") ?? "low"
    let maxOutputTokens = Int(env("OPENAI_MAX_OUTPUT_TOKENS") ?? "1200") ?? 1200

    let outputFile = computeSrtOutputPath(inputFile: inputFile, targetLang: targetLang)
    let batchSize = Int(env("SRT_BATCH_LINES") ?? "30") ?? 30

    print("📖  Leser: \(inputFile)")
    let usesReasoning = model.lowercased().hasPrefix("gpt-5")
    if usesReasoning {
        print("🧠  Bruker OpenAI (\(model), reasoning=\(reasoningEffort)) for å oversette til: \(fullLang)")
    } else {
        print("🧠  Bruker OpenAI (\(model)) for å oversette til: \(fullLang)")
    }

    let contents: String
    do {
        contents = try String(contentsOfFile: inputFile, encoding: .utf8)
    } catch {
        throw RuntimeError(description: "Kunne ikke lese filen: \(error)")
    }

    let lines = contents.components(separatedBy: .newlines)
    // Preserve newline endings similar to Python: we will add "\n" on write.

    let timeRegex = try NSRegularExpression(pattern: "\\d{2}:\\d{2}:\\d{2},\\d{3} --> \\d{2}:\\d{2}:\\d{2},\\d{3}", options: [])

    var translatedLines = lines
    var textBuffer: [String] = []
    var indexBuffer: [Int] = []

    func isTimestampLine(_ s: String) -> Bool {
        let range = NSRange(location: 0, length: s.utf16.count)
        return timeRegex.firstMatch(in: s, options: [], range: range) != nil
    }

    func isDigitsOnly(_ s: String) -> Bool {
        guard !s.isEmpty else { return false }
        return s.allSatisfy { $0.isNumber }
    }

    func hasAlpha(_ s: String) -> Bool {
        return s.unicodeScalars.contains { CharacterSet.letters.contains($0) }
    }

    var count = 0

    func flushBuffer() throws {
        if textBuffer.isEmpty { return }

        do {
            let resultLines = try openAITranslateBatch(
                lines: textBuffer,
                fullTargetLanguage: fullLang,
                model: model,
                reasoningEffort: reasoningEffort,
                maxOutputTokens: maxOutputTokens,
                apiKey: apiKey
            )

            for (i, translated) in resultLines.enumerated() {
                let originalIdx = indexBuffer[i]
                translatedLines[originalIdx] = translated.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        } catch {
            // Keep original text for this block
            fputs("\n⚠️  AI-feil: \(error). Bruker originaltekst for denne blokken.\n", stderr)
        }

        textBuffer.removeAll(keepingCapacity: true)
        indexBuffer.removeAll(keepingCapacity: true)

        // Progress
        let msg = "\r⏳  Behandler linje \(count) av \(lines.count)..."
        FileHandle.standardOutput.write(Data(msg.utf8))
    }

    for i in 0..<lines.count {
        let line = lines[i]
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)

        let isText = !(isTimestampLine(trimmed) || isDigitsOnly(trimmed) || trimmed.isEmpty)

        if isText && hasAlpha(trimmed) {
            textBuffer.append(trimmed)
            indexBuffer.append(i)

            if textBuffer.count >= batchSize {
                try flushBuffer()
            }
        }

        count += 1
    }

    try flushBuffer()

    print("\n✅  Ferdig! Lagret til: \(outputFile)")

    // Write file with \n line endings like Python implementation.
    let outText = translatedLines.joined(separator: "\n") + "\n"
    do {
        try outText.write(toFile: outputFile, atomically: true, encoding: .utf8)
    } catch {
        throw RuntimeError(description: "Kunne ikke skrive output: \(error)")
    }
}

// MARK: - Process running

/// Tracks all spawned child processes so they can be terminated if the tool
/// is interrupted (Ctrl-C). Without this, killing the wrapper leaves orphaned
/// ffmpeg/whisper-cli processes running in the background.
final class ProcessRegistry: @unchecked Sendable {
    static let shared = ProcessRegistry()
    private let lock = NSLock()
    private var processes: [Process] = []

    func add(_ p: Process) {
        lock.lock(); processes.append(p); lock.unlock()
    }

    func remove(_ p: Process) {
        lock.lock(); processes.removeAll { $0 === p }; lock.unlock()
    }

    /// SIGTERM all children, then SIGKILL any that are still alive.
    func terminateAll() {
        lock.lock(); let snapshot = processes; lock.unlock()
        for p in snapshot where p.isRunning { p.terminate() }
        usleep(200_000)
        for p in snapshot where p.isRunning { kill(p.processIdentifier, SIGKILL) }
    }
}

// Keep the dispatch sources alive for the lifetime of the process.
nonisolated(unsafe) private var signalSources: [DispatchSourceSignal] = []

/// Install handlers so interrupting the tool also stops any child processes.
func installSignalHandlers() {
    for sig in [SIGINT, SIGTERM] {
        signal(sig, SIG_IGN)
        let src = DispatchSource.makeSignalSource(signal: sig, queue: .global())
        src.setEventHandler {
            FileHandle.standardError.write(Data("\n🛑  Avbryter — stopper underprosesser...\n".utf8))
            ProcessRegistry.shared.terminateAll()
            exit(130)
        }
        src.resume()
        signalSources.append(src)
    }
}

@discardableResult
func runProcess(
    _ executable: String,
    _ args: [String],
    environment: [String: String] = [:],
    stdin: Any? = nil,
    stdout: Any? = FileHandle.standardOutput,
    stderr: Any? = FileHandle.standardError,
    currentDirectory: String? = nil
) throws -> Int32 {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: executable)
    p.arguments = args

    var envMerged = ProcessInfo.processInfo.environment
    for (k, v) in environment { envMerged[k] = v }
    p.environment = envMerged

    if let currentDirectory {
        p.currentDirectoryURL = URL(fileURLWithPath: currentDirectory)
    }

    if let stdin { p.standardInput = stdin }
    if let stdout { p.standardOutput = stdout }
    if let stderr { p.standardError = stderr }

    ProcessRegistry.shared.add(p)
    try p.run()
    p.waitUntilExit()
    ProcessRegistry.shared.remove(p)
    return p.terminationStatus
}

func runFfmpegToWhisperPipeline(
    ffmpeg: String,
    whisperCLI: String,
    inputFile: String,
    modelPath: String,
    sourceLang: String,
    batchSize: Int,
    entropyThreshold: Double,
    outputPrefix: String,
    extraWhisperArgs: [String] = []
) throws {
    // Many whisper-cli builds are more reliable when given a WAV file path (instead of stdin).
    // So we first extract a temp 16kHz mono WAV with ffmpeg, then run whisper-cli on that file.

    let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("WhisperSRTTool", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

    let wavURL = tmpDir.appendingPathComponent(UUID().uuidString).appendingPathExtension("wav")
    let wavPath = wavURL.path

    // Optionally keep wav for debugging
    let keepWav = (env("KEEP_WAV") == "1")
    defer {
        if !keepWav {
            try? FileManager.default.removeItem(atPath: wavPath)
        }
    }

    // ---- Step A: ffmpeg → WAV file
    let ffmpegProc = Process()

    if ffmpeg.contains("/") {
        ffmpegProc.executableURL = URL(fileURLWithPath: ffmpeg)
        ffmpegProc.arguments = [
            "-nostdin",
            "-y",
            "-i", inputFile,
            "-f", "wav",
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            "-loglevel", "error",
            wavPath
        ]
    } else {
        ffmpegProc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        ffmpegProc.arguments = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-i", inputFile,
            "-f", "wav",
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            "-loglevel", "error",
            wavPath
        ]
    }

    ffmpegProc.standardOutput = FileHandle.standardOutput
    ffmpegProc.standardError = FileHandle.standardError

    print("🎧  Ekstraherer lyd (WAV): \(wavPath)")
    ProcessRegistry.shared.add(ffmpegProc)
    try ffmpegProc.run()
    ffmpegProc.waitUntilExit()
    ProcessRegistry.shared.remove(ffmpegProc)

    if ffmpegProc.terminationStatus != 0 {
        throw RuntimeError(description: "ffmpeg feilet (exit \(ffmpegProc.terminationStatus)).")
    }

    guard fileExists(wavPath) else {
        throw RuntimeError(description: "ffmpeg fullførte, men fant ikke WAV: \(wavPath)")
    }

    // ---- Step B: whisper-cli on WAV file
    let whisperProc = Process()
    whisperProc.executableURL = URL(fileURLWithPath: whisperCLI)
    whisperProc.arguments = [
        "-m", modelPath,
        "-l", sourceLang,
        "-bs", String(batchSize),
        "-et", String(entropyThreshold),
        "-osrt",
        "-f", wavPath,
        "-of", outputPrefix
    ] + extraWhisperArgs
    whisperProc.standardOutput = FileHandle.standardOutput
    whisperProc.standardError = FileHandle.standardError

    print("📝  Kjører whisper-cli på WAV...")
    ProcessRegistry.shared.add(whisperProc)
    try whisperProc.run()
    whisperProc.waitUntilExit()
    ProcessRegistry.shared.remove(whisperProc)

    if whisperProc.terminationStatus != 0 {
        throw RuntimeError(description: "whisper-cli feilet (exit \(whisperProc.terminationStatus)).")
    }
}

// MARK: - CLI parsing

struct ParsedArgs {
    var positionals: [String] = []
    var options: [String: String] = [:]
    var flags: Set<String> = []
}

func parseArgs(_ raw: [String]) throws -> ParsedArgs {
    var out = ParsedArgs()
    var i = 0
    while i < raw.count {
        let a = raw[i]
        if a.hasPrefix("--") {
            let key = String(a.dropFirst(2))
            // boolean flags
            if key == "no-translate" || key == "srt-only" || key == "help"
                || key == "suppress-nst" || key == "no-fallback" || key == "clean" {
                out.flags.insert(key)
                i += 1
                continue
            }
            // key=value support
            if let eq = key.firstIndex(of: "=") {
                let k = String(key[..<eq])
                let v = String(key[key.index(after: eq)...])
                out.options[k] = v
                i += 1
                continue
            }
            // consume next as value
            guard i + 1 < raw.count else {
                throw RuntimeError(description: "Mangler verdi for --\(key)")
            }
            out.options[key] = raw[i + 1]
            i += 2
        } else if a.hasPrefix("-") {
            // small set of short flags: -h
            if a == "-h" {
                out.flags.insert("help")
                i += 1
            } else {
                throw RuntimeError(description: "Ukjent flag: \(a)")
            }
        } else {
            out.positionals.append(a)
            i += 1
        }
    }
    return out
}

func usage() -> String {
    return #"""
WhisperSRTTool — Swift SPM CLI som kjører ffmpeg → whisper.cpp → OpenAI (Responses API)

Bruk:
  whisper-srt run <videofil> [til_språk] [fra_språk] [--opsjoner]
  whisper-srt run <videofil> [fra_språk] --srt-only [--opsjoner]
  whisper-srt transcribe <videofil> [fra_språk] [--opsjoner]
  whisper-srt translate <fil.srt> <til_språk> [--opsjoner]

Språk:
  --source <kode>          Talt språk i videoen (env/whisper -l). F.eks. da, en, no
  --lang <kode>            Alias for --source
  Tips: Sett alltid kildespråket for ikke-engelske filmer (f.eks. da for dansk),
        ellers kan auto-deteksjon feile og gi "(speaking in foreign language)".

Standard-opsjoner (kan også settes via miljøvariabler):
  --whisper-bin <path>     (env: WHISPER_BIN)
  --model <path>           (env: WHISPER_MODEL)
  --ffmpeg <path>          (env: FFMPEG_BIN, default: ffmpeg)
  --openai-model <name>    (env: OPENAI_MODEL, default: gpt-5-mini)
  --reasoning <level>      (env: OPENAI_REASONING_EFFORT, default: low)  // low|medium|high
  --max-output <tokens>    (env: OPENAI_MAX_OUTPUT_TOKENS, default: 1200)

Whisper tuning:
  --batch-size <int>       (default: 5)
  --entropy <double>       (default: 2.4)

Mot hallusinasjoner / gjentakelser (musikk/stillhet):
  --clean                  Forhåndsinnstilling: -sns og -mc 0 (anbefalt for film)
  --suppress-nst           Fjern ikke-tale-tokens, f.eks. (MUSIC), (FOOTSTEPS)
  --max-context <int>      whisper -mc (0 = ikke bær tekst videre, demper looping)
  --no-speech-thold <num>  whisper -nth (default 0.6)
  --temperature <num>      whisper -tp (default 0.0)
  --no-fallback            whisper -nf (ikke bruk temperatur-fallback)
  --prompt "<tekst>"       Initiell prompt til whisper
  --suppress-regex <re>    Undertrykk tokens som matcher regex

Pipeline:
  --no-translate           Bare lag .<fra>.original.srt
  --srt-only               Bare lag <videofil>.srt (ingen oversettelse).
                           Andre posisjon = kildespråk, f.eks. run film.mp4 da --srt-only

Eksempler:
  whisper-srt run film.mp4 no auto --whisper-bin ~/Developer/whisper.cpp/build/bin/whisper-cli --model ~/Developer/whisper.cpp/models/ggml-medium.bin
  whisper-srt run film.mp4 da --srt-only --clean --model ~/Developer/whisper.cpp/models/ggml-large-v3-turbo.bin
  OPENAI_API_KEY=... OPENAI_MODEL=gpt-5-mini whisper-srt translate film.auto.original.srt no
"""#
}

// MARK: - Commands

func resolveExecutable(_ nameOrPath: String) -> String {
    let p = expandTilde(nameOrPath)
    if p.contains("/") { return p }
    // Let /usr/bin/env find it
    return "/usr/bin/env"
}

func argsForEnvExec(_ nameOrPath: String, args: [String]) -> (String, [String]) {
    let p = expandTilde(nameOrPath)
    if p.contains("/") {
        return (p, args)
    }
    return ("/usr/bin/env", [p] + args)
}

func transcribeCommand(_ raw: [String]) throws -> String {
    let parsed = try parseArgs(raw)
    if parsed.flags.contains("help") {
        print(usage())
        exit(0)
    }
    guard parsed.positionals.count >= 1 else {
        throw RuntimeError(description: "Mangler videofil.\n\n\(usage())")
    }
    let inputFile = expandTilde(parsed.positionals[0])
    let sourceLang = parsed.positionals.count >= 2 ? parsed.positionals[1] : (parsed.options["source"] ?? "auto")

    guard fileExists(inputFile) else {
        throw RuntimeError(description: "Finner ikke filen: \(inputFile)")
    }

    let whisperBin = expandTilde(parsed.options["whisper-bin"] ?? env("WHISPER_BIN") ?? "")
    let modelPath = expandTilde(parsed.options["model"] ?? env("WHISPER_MODEL") ?? "")
    let ffmpegBin = parsed.options["ffmpeg"] ?? env("FFMPEG_BIN") ?? "ffmpeg"

    guard !whisperBin.isEmpty else {
        throw RuntimeError(description: "Mangler whisper-cli path. Sett --whisper-bin eller WHISPER_BIN")
    }
    guard !modelPath.isEmpty else {
        throw RuntimeError(description: "Mangler modell path. Sett --model eller WHISPER_MODEL")
    }

    let batchSize = Int(parsed.options["batch-size"] ?? "5") ?? 5
    let entropy = Double(parsed.options["entropy"] ?? "2.4") ?? 2.4

    // Extra whisper-cli tuning args, mainly to fight hallucinations and
    // repetition loops on music / non-speech stretches.
    var extraWhisperArgs: [String] = []
    let clean = parsed.flags.contains("clean")

    // --clean preset: suppress non-speech tokens (no more "(MUSIC)" / "(FOOTSTEPS)")
    // and stop carrying decoded text forward, which causes runaway repetition.
    if parsed.flags.contains("suppress-nst") || clean {
        extraWhisperArgs += ["-sns"]
    }
    if let mc = parsed.options["max-context"] {
        extraWhisperArgs += ["-mc", mc]
    } else if clean {
        extraWhisperArgs += ["-mc", "0"]
    }
    if let nth = parsed.options["no-speech-thold"] {
        extraWhisperArgs += ["-nth", nth]
    }
    if let temp = parsed.options["temperature"] {
        extraWhisperArgs += ["-tp", temp]
    }
    if parsed.flags.contains("no-fallback") {
        extraWhisperArgs += ["-nf"]
    }
    if let prompt = parsed.options["prompt"], !prompt.isEmpty {
        extraWhisperArgs += ["--prompt", prompt]
    }
    if let regex = parsed.options["suppress-regex"], !regex.isEmpty {
        extraWhisperArgs += ["--suppress-regex", regex]
    }

    let dir = (inputFile as NSString).deletingLastPathComponent
    let base = ((inputFile as NSString).lastPathComponent as NSString).deletingPathExtension
    let outputPrefix = parsed.options["output-prefix"]
        .map(expandTilde)
        ?? "\(dir)/\(base).\(sourceLang).original"

    try ensureParentDir(for: outputPrefix)

    print("========================================")
    print("🎬  Fil:    \((inputFile as NSString).lastPathComponent)")
    print("👂  Kilde:  \(sourceLang)")
    print("🧠  whisper: \(whisperBin)")
    print("📦  modell:  \(modelPath)")
    print("========================================")
    print("👂  Steg 1: Transkriberer til SRT...")

    try runFfmpegToWhisperPipeline(
        ffmpeg: ffmpegBin,
        whisperCLI: whisperBin,
        inputFile: inputFile,
        modelPath: modelPath,
        sourceLang: sourceLang,
        batchSize: batchSize,
        entropyThreshold: entropy,
        outputPrefix: outputPrefix,
        extraWhisperArgs: extraWhisperArgs
    )

    let originalSrt = outputPrefix + ".srt"
    if !fileExists(originalSrt) {
        throw RuntimeError(description: "Transkribering ferdig, men fant ikke: \(originalSrt)")
    }

    print("✅  Transkribering ferdig: \(originalSrt)")
    return originalSrt
}

func translateCommand(_ raw: [String]) throws {
    let parsed = try parseArgs(raw)
    if parsed.flags.contains("help") {
        print(usage())
        exit(0)
    }
    guard parsed.positionals.count >= 2 else {
        throw RuntimeError(description: "Mangler input.srt eller målspråk.\n\n\(usage())")
    }

    let srtFile = expandTilde(parsed.positionals[0])
    let targetLang = parsed.positionals[1]

    guard fileExists(srtFile) else {
        throw RuntimeError(description: "Finner ikke filen: \(srtFile)")
    }

    // Allow overriding OpenAI settings from CLI options or env
    if let m = parsed.options["openai-model"], !m.isEmpty {
        // We can't mutate env in-process; just inform.
        print("ℹ️  Model override: Sett OPENAI_MODEL=\(m) som miljøvariabel om du vil tvinge den modellen.")
    }

    try translateSrtNative(inputFile: srtFile, targetLang: targetLang)
}

func runCommand(_ raw: [String]) throws {
    let parsed = try parseArgs(raw)
    if parsed.flags.contains("help") {
        print(usage())
        exit(0)
    }
    guard parsed.positionals.count >= 1 else {
        throw RuntimeError(description: "Mangler videofil.\n\n\(usage())")
    }

    let srtOnly = parsed.flags.contains("srt-only")

    // Allow setting the source (spoken) language via --source/--lang for all modes.
    let sourceOption = parsed.options["source"] ?? parsed.options["lang"]

    let inputFile = parsed.positionals[0]
    let targetLang: String
    let sourceLang: String
    if srtOnly {
        // No translation: there is no target language, so an optional second
        // positional is interpreted as the SOURCE (spoken) language.
        targetLang = ""
        sourceLang = parsed.positionals.count >= 2 ? parsed.positionals[1]
            : (sourceOption ?? "auto")
    } else {
        // Match old bash UX: run <file> [target] [source]
        targetLang = parsed.positionals.count >= 2 ? parsed.positionals[1] : "no"
        sourceLang = parsed.positionals.count >= 3 ? parsed.positionals[2]
            : (sourceOption ?? "auto")
    }

    // Forward everything after the positional args (keep option values!)
    var forwarded = Array(raw.dropFirst(parsed.positionals.count))

    // --srt-only: transkriber uten oversettelse, og navngi resultatet som
    // videofilen men med .srt-ending (f.eks. film.mp4 -> film.srt).
    if srtOnly && parsed.options["output-prefix"] == nil {
        let expandedInput = expandTilde(inputFile)
        let dir = (expandedInput as NSString).deletingLastPathComponent
        let base = ((expandedInput as NSString).lastPathComponent as NSString).deletingPathExtension
        let prefix = (dir.isEmpty || dir == ".") ? base : "\(dir)/\(base)"
        forwarded += ["--output-prefix", prefix]
    }

    let originalSrt = try transcribeCommand([inputFile, sourceLang] + forwarded)

    if srtOnly {
        print("✨  Ferdig (ingen oversettelse). SRT: \(originalSrt)")
        return
    }

    if parsed.flags.contains("no-translate") {
        print("✨  Ferdig (ingen oversettelse). Original: \(originalSrt)")
        return
    }

    try translateCommand([originalSrt, targetLang] + forwarded)
    print("✨  Alt ferdig!")
}

// MARK: - Entry

@main
enum Main {
    static func main() {
        installSignalHandlers()
        do {
            let args = Array(CommandLine.arguments.dropFirst())
            if args.isEmpty {
                print(usage())
                return
            }

            let first = args[0]
            let rest = Array(args.dropFirst())

            switch first {
            case "help", "--help", "-h":
                print(usage())
            case "transcribe":
                _ = try transcribeCommand(rest)
            case "translate":
                try translateCommand(rest)
            case "run":
                try runCommand(rest)
            default:
                // Default to run for convenience: whisper-srt <file> no auto
                try runCommand(args)
            }
        } catch {
            let msg = String(describing: error)
            FileHandle.standardError.write(Data(("❌  \(msg)\n").utf8))
            exit(1)
        }
    }
}
