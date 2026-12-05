using System;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using dwd.core.match.messages.outgoing;
using Il2CppInterop.Runtime;
using Networking.selection.messages.outgoing;

namespace RootOracle;

// Ponte TCP locale (127.0.0.1:<porta>) fra HeadlessRunner e l'agente Python (T4.4(2), T4.7).
// Protocollo a righe JSON delimitate da '\n':
//   C# -> Py: {"type":"ready"}
//   Py -> C#: {"cmd":"start","template":"...","seed":N,"ai_level":2,"random_suits":true,"agent_faction":"MarquiseDeCat",
//             "seat_order":["WoodlandAlliance","Vagabond","MarquiseDeCat","EyrieDynasties"]}  (seat_order opzionale)
//             oppure {"cmd":"quit"}
//   C# -> Py: {"type":"msg","msg":<DWDEvent JSON>}          (flusso osservatore to == "")
//   C# -> Py: {"type":"checkpoint","prompt":"..."}          (prima di ogni scelta IA avversaria)
//   C# -> Py: {"type":"request","request":<SelectionMessage JSON>}
//   Py -> C#: {"kind":"SelectionWithTargets"|"GameCustomChoice","msg":<JSON>}
//   C# -> Py: {"type":"done","winner":"...","stalled":false,"game_id":"...","decisions":N}
internal static class BridgeClient
{
    // Timeout I/O socket (ms): evita che Unity resti bloccato per sempre sul main thread
    // se il processo Python si blocca o termina in modo anomalo. Tra una partita e l'altra
    // Python può impiegare decine di secondi per verificare il replay offline (ReadCommand).
    private const int DecisionTimeoutMs = 30_000;
    private const int CommandTimeoutMs = 300_000;
    private const int SendTimeoutMs = 30_000;

    private static readonly object SendLock = new();
    private static TcpClient? _client;
    private static StreamReader? _reader;
    private static StreamWriter? _writer;

    internal static bool Active => _client != null && _client.Connected;

    internal static void Connect(int port)
    {
        var client = new TcpClient();
        client.NoDelay = true;
        client.ReceiveTimeout = CommandTimeoutMs;
        client.SendTimeout = SendTimeoutMs;
        client.Connect("127.0.0.1", port);
        var stream = client.GetStream();
        _client = client;
        _reader = new StreamReader(stream, new UTF8Encoding(false), detectEncodingFromByteOrderMarks: false, bufferSize: 65536);
        _writer = new StreamWriter(stream, new UTF8Encoding(false), bufferSize: 65536) { AutoFlush = false };
        Plugin.Logger.LogInfo($"BridgeClient: connesso a 127.0.0.1:{port}");
    }

    internal static void Close()
    {
        lock (SendLock)
        {
            try { _writer?.Flush(); } catch { }
            try { _writer?.Dispose(); } catch { }
            try { _reader?.Dispose(); } catch { }
            try { _client?.Close(); } catch { }
            _writer = null;
            _reader = null;
            _client = null;
        }
    }

    private static void WriteLineLocked(string line, bool flush)
    {
        if (_writer == null) return;
        _writer.WriteLine(line);
        if (flush) _writer.Flush();
    }

    internal static void SendReady()
    {
        lock (SendLock) WriteLineLocked("{\"type\":\"ready\"}", flush: true);
    }

    internal static void SendObserverMsg(string rawMsgJson)
    {
        if (!Active) return;
        lock (SendLock) WriteLineLocked($"{{\"type\":\"msg\",\"msg\":{rawMsgJson}}}", flush: false);
    }

    internal static void SendCheckpoint(string promptId)
    {
        if (!Active) return;
        string esc = JsonSerializer.Serialize(promptId);
        lock (SendLock) WriteLineLocked($"{{\"type\":\"checkpoint\",\"prompt\":{esc}}}", flush: false);
    }

    internal static void SendDone(string winner, bool stalled, string gameId, int decisions, string? error = null)
    {
        if (!Active) return;
        string line = JsonSerializer.Serialize(new
        {
            type = "done",
            winner,
            stalled,
            game_id = gameId,
            decisions,
            error,
        });
        lock (SendLock) WriteLineLocked(line, flush: true);
    }

    internal static JsonDocument? ReadCommand()
    {
        if (_reader == null || _client == null) return null;
        try
        {
            _client.ReceiveTimeout = CommandTimeoutMs;
            string? line = _reader.ReadLine();
            if (string.IsNullOrWhiteSpace(line)) return null;
            return JsonDocument.Parse(line);
        }
        catch (IOException ex)
        {
            Plugin.Logger.LogWarning($"BridgeClient.ReadCommand I/O: {ex.Message}");
            return null;
        }
    }

    internal static (string kind, string msgJson)? RequestDecision(string selectionJson)
    {
        if (_reader == null || _writer == null || _client == null) return null;
        try
        {
            _client.ReceiveTimeout = DecisionTimeoutMs;
            lock (SendLock)
            {
                WriteLineLocked($"{{\"type\":\"request\",\"request\":{selectionJson}}}", flush: true);
            }
            string? reply = _reader.ReadLine();
            if (string.IsNullOrWhiteSpace(reply)) return null;
            using var doc = JsonDocument.Parse(reply);
            string kind = doc.RootElement.GetProperty("kind").GetString() ?? "";
            string msgJson = doc.RootElement.GetProperty("msg").GetRawText();
            return (kind, msgJson);
        }
        catch (IOException ex)
        {
            Plugin.Logger.LogWarning($"BridgeClient.RequestDecision I/O: {ex.Message}");
            return null;
        }
    }

    internal static Il2CppSystem.Object? DeserializeResponse(string kind, string msgJson)
    {
        Il2CppSystem.Type targetType = kind switch
        {
            "SelectionWithTargets" => Il2CppType.Of<SelectionWithTargets>(),
            "GameCustomChoice" => Il2CppType.Of<GameCustomChoice>(),
            _ => throw new InvalidOperationException($"Tipo risposta bridge sconosciuto: {kind}"),
        };
        return Canis.json.JSON.Deserialize(msgJson, targetType);
    }
}
