using System.Text.Json;
using Zune.Tokenizer;

var tokenizer = new ByteTokenizer();

while (await Console.In.ReadLineAsync() is { } line)
{
    await HandleRequestAsync(line, tokenizer);
}

static async Task HandleRequestAsync(string line, ByteTokenizer tokenizer)
{
    JsonElement? requestId = null;

    try
    {
        using var document = JsonDocument.Parse(line);
        var root = document.RootElement;
        requestId = root.TryGetProperty("id", out var id) ? id.Clone() : JsonDocument.Parse("null").RootElement.Clone();

        var method = root.GetProperty("method").GetString()
            ?? throw new ArgumentException("The method field must be a string.");
        var parameters = root.TryGetProperty("params", out var suppliedParams)
            ? suppliedParams
            : default;

        object result = method switch
        {
            "core.ping" => new
            {
                status = "ok",
                version = "0.1.0-dev",
                runtime = ".NET 10",
            },
            "model.info" => new
            {
                available = false,
                message = "The C# model implementation has not been added yet.",
            },
            "tokenizer.encode" => Encode(parameters, tokenizer),
            "tokenizer.decode" => Decode(parameters, tokenizer),
            _ => throw new UnknownMethodException(method),
        };

        await WriteResponseAsync(new { jsonrpc = "2.0", id = requestId, result });
    }
    catch (UnknownMethodException exception)
    {
        await WriteResponseAsync(new
        {
            jsonrpc = "2.0",
            id = requestId,
            error = new { code = -32601, message = exception.Message },
        });
    }
    catch (Exception exception) when (
        exception is JsonException or KeyNotFoundException or InvalidOperationException
            or ArgumentException or FormatException)
    {
        await WriteResponseAsync(new
        {
            jsonrpc = "2.0",
            id = requestId,
            error = new { code = -32602, message = exception.Message },
        });
    }
}

static object Encode(JsonElement parameters, ByteTokenizer tokenizer)
{
    var text = parameters.GetProperty("text").GetString()
        ?? throw new ArgumentException("params.text must be a string.");
    var addBos = parameters.TryGetProperty("add_bos", out var bos) && bos.GetBoolean();
    var addEos = parameters.TryGetProperty("add_eos", out var eos) && eos.GetBoolean();
    return new { tokens = tokenizer.Encode(text, addBos, addEos) };
}

static object Decode(JsonElement parameters, ByteTokenizer tokenizer)
{
    var tokens = parameters.GetProperty("tokens").EnumerateArray()
        .Select(value => value.GetInt32());
    return new { text = tokenizer.Decode(tokens) };
}

static async Task WriteResponseAsync<T>(T response)
{
    await Console.Out.WriteLineAsync(JsonSerializer.Serialize(response));
    await Console.Out.FlushAsync();
}

sealed class UnknownMethodException(string method)
    : Exception($"Unknown method: {method}");
