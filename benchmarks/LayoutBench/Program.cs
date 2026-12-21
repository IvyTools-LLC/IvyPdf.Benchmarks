using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using IvyPdf;
using IvyPdf.Layout;

var jsonOptions = new JsonSerializerOptions { WriteIndented = true, PropertyNameCaseInsensitive = true };
if (args.Length is not (3 or 4) || args[0] is not ("models" or "engine")
    || (args.Length == 4 && args[3] != "--markdown-only"))
{
    Console.Error.WriteLine("Usage: ivypdf-layout-bench <models|engine> <manifest.json> <new-output-directory> [--markdown-only]");
    return 2;
}

var mode = args[0];
var markdownOnly = args.Length == 4;
var exportFormats = markdownOnly ? new[] { "markdown" } : new[] { "json", "html", "markdown", "text" };
var manifestPath = Path.GetFullPath(args[1]);
var manifestDirectory = Path.GetDirectoryName(manifestPath)!;
var outputDirectory = Path.GetFullPath(args[2]);
var manifest = JsonSerializer.Deserialize<Manifest>(File.ReadAllText(manifestPath), jsonOptions)
    ?? throw new InvalidDataException("Manifest is empty.");
if (manifest.Documents.Count == 0) throw new InvalidDataException("Manifest contains no documents.");
var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
foreach (var document in manifest.Documents)
{
    if (!Regex.IsMatch(document.Id, @"^[a-zA-Z0-9][a-zA-Z0-9._-]*$") || !ids.Add(document.Id))
        throw new InvalidDataException("Document IDs must be unique safe filenames: " + document.Id);
    if (!File.Exists(Path.GetFullPath(document.Pdf, manifestDirectory)))
        throw new FileNotFoundException("Manifest PDF is missing.", document.Pdf);
}
if (Directory.Exists(outputDirectory) && Directory.EnumerateFileSystemEntries(outputDirectory).Any())
    throw new IOException("Output directory must be new or empty; existing benchmark results are never overwritten.");

// Windows user/machine fallback allows a newly configured variable without restarting the host.
IvyPdf.License.SetStatus(IvyPdf.LicenseStatus.Community);

Directory.CreateDirectory(outputDirectory);
string Hash(string path) { using var stream = File.OpenRead(path); return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant(); }
void Write(string filename, object value) => File.WriteAllText(Path.Combine(outputDirectory, filename), JsonSerializer.Serialize(value, jsonOptions));
var modelDirectory = Path.Combine(AppContext.BaseDirectory, "layout-models");
var modelHashes = Directory.Exists(modelDirectory)
    ? Directory.GetFiles(modelDirectory).OrderBy(p => p).ToDictionary(p => Path.GetFileName(p)!, Hash)
    : new Dictionary<string, string>();
var assembly = typeof(PdfLayout).Assembly;
var started = DateTimeOffset.UtcNow;
Write("run.json", new
{
    manifest.Name, Mode = mode, ExportFormats = exportFormats, StartedUtc = started,
    ManifestSha256 = Hash(manifestPath), LibrarySha256 = Hash(assembly.Location),
    LibraryVersion = assembly.GetName().Version?.ToString(), Models = modelHashes,
    Runtime = Environment.Version.ToString(), OperatingSystem = Environment.OSVersion.ToString(),
    GroundTruthAvailable = false,
    Note = "Extraction only; quality scores require the matching restored ground truth and scorer."
});
File.Copy(manifestPath, Path.Combine(outputDirectory, "input-manifest.json"));
var results = new List<object>();
var errors = 0;
using var modelSessions = new LayoutModelSessions();
var all = Stopwatch.StartNew();
foreach (var input in manifest.Documents)
{
    var pdf = Path.GetFullPath(input.Pdf, manifestDirectory);
    var folder = Path.Combine(outputDirectory, input.Id);
    Directory.CreateDirectory(folder);
    var timer = Stopwatch.StartNew();
    var allocated = GC.GetTotalAllocatedBytes();
    try
    {
        var parser = PdfLayout.Open(pdf);
        var parsedMs = timer.Elapsed.TotalMilliseconds;
        var options = mode == "engine" ? LayoutOptions.EngineOnly()
            : new LayoutOptions { RequireModels = true, ModelDirectory = modelDirectory, ModelSessions = modelSessions };
        var layout = parser.BuildLayout(options);
        var builtMs = timer.Elapsed.TotalMilliseconds;
        if (!markdownOnly) File.WriteAllText(Path.Combine(folder, "layout.json"), layout.ToJson());
        var export = new ExportOptions { PageHeaders = false, PageSeparators = false };
        if (!markdownOnly) File.WriteAllText(Path.Combine(folder, "layout.html"), layout.ToHtml(export));
        File.WriteAllText(Path.Combine(folder, "layout.md"), layout.ToMarkdown(export));
        if (!markdownOnly) File.WriteAllText(Path.Combine(folder, "layout.txt"), layout.ToText());
        var result = new
        {
            input.Id, input.Split, Status = "ok", PdfSha256 = Hash(pdf),
            Pages = layout.PageCount, ContentPages = layout.Pages.Count,
            Tokens = parser.AllTokens.Count, Blocks = layout.Pages.Sum(p => p.Blocks.Count),
            Tables = parser.Tables().Count(t => t.Type == BlockType.Table), layout.BuiltWith,
            ParseMs = parsedMs, LayoutMs = builtMs - parsedMs, TotalMs = timer.Elapsed.TotalMilliseconds,
            AllocatedBytes = GC.GetTotalAllocatedBytes() - allocated
        };
        results.Add(result);
        Console.WriteLine($"OK {input.Id}: {result.Pages} pages, {result.Tables} tables, {result.TotalMs:F0} ms");
    }
    catch (Exception error)
    {
        errors++;
        // License/API exceptions must never write keys into benchmark artifacts.
        results.Add(new { input.Id, input.Split, Status = "failed", ErrorType = error.GetType().FullName });
        Console.Error.WriteLine($"FAILED {input.Id}: {error.GetType().Name}; details suppressed");
    }
    Write("results.json", results);
}
using var process = Process.GetCurrentProcess();
process.Refresh();
Write("summary.json", new
{
    manifest.Name, Mode = mode, ExportFormats = exportFormats, Documents = manifest.Documents.Count, Failed = errors,
    ElapsedMs = all.Elapsed.TotalMilliseconds, PeakWorkingSetBytes = process.PeakWorkingSet64,
    CompletedUtc = DateTimeOffset.UtcNow, QualityScored = false
});
return errors == 0 ? 0 : 1;

sealed class Manifest
{
    public string Name { get; set; } = "unnamed";
    public List<InputDocument> Documents { get; set; } = new();
}
sealed class InputDocument
{
    public string Id { get; set; } = "";
    public string Pdf { get; set; } = "";
    public string Split { get; set; } = "dev";
}
