// Name in the author's project: RQ1 - Literature review/4_full_text_screening/read_with_models/ocr_pdf.swift. Copied for the public repository on 15 Dec 2026; not run again after copying.
// ocr_pdf.swift - OCR a PDF with the macOS Vision framework (on this Mac, nothing leaves it).
// Usage: swiftc -O ocr_pdf.swift -o ~/glp1_local/ocr_pdf ; ocr_pdf <in.pdf> <out.txt> <lang,lang,...> [firstPage lastPage]
import Foundation
import PDFKit
import Vision

let args = CommandLine.arguments
guard args.count >= 4, let doc = PDFDocument(url: URL(fileURLWithPath: args[1])) else { print("cannot open"); exit(1) }
let langs = args[3].split(separator: ",").map(String.init)
let first = args.count > 5 ? Int(args[4])! : 1
let last = args.count > 5 ? min(Int(args[5])!, doc.pageCount) : doc.pageCount
var out = ""
for i in (first - 1)..<last {
    guard let page = doc.page(at: i) else { continue }
    let box = page.bounds(for: .mediaBox)
    let scale: CGFloat = 2.8
    let w = Int(box.width * scale), h = Int(box.height * scale)
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                              space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { continue }
    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.scaleBy(x: scale, y: scale)
    page.draw(with: .mediaBox, to: ctx)
    guard let image = ctx.makeImage() else { continue }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.recognitionLanguages = langs
    try? VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    out += "=== page \(i + 1) ===\n" + lines.joined(separator: "\n") + "\n"
}
try? out.write(toFile: args[2], atomically: true, encoding: .utf8)
print("pages \(first)-\(last): \(out.count) characters")
