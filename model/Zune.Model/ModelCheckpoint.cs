using System.Text.Json;

namespace Zune.Model;

/// <summary>Saves and restores TorchSharp model weights alongside their architecture configuration.</summary>
public static class ModelCheckpoint
{
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    public static void Save(ZuneTransformer model, ModelConfig config, string checkpointPath)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        config.Validate();

        string fullPath = Path.GetFullPath(checkpointPath);
        string? directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);

        model.save(fullPath);
        File.WriteAllText(GetConfigPath(fullPath), JsonSerializer.Serialize(config, JsonOptions));
    }

    public static (ZuneTransformer Model, ModelConfig Config) Load(string checkpointPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        string fullPath = Path.GetFullPath(checkpointPath);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException("Zune checkpoint weights were not found.", fullPath);

        string configPath = GetConfigPath(fullPath);
        if (!File.Exists(configPath))
            throw new FileNotFoundException("Checkpoint configuration file was not found.", configPath);

        ModelConfig config = JsonSerializer.Deserialize<ModelConfig>(File.ReadAllText(configPath))
            ?? throw new InvalidDataException("Checkpoint configuration is empty or invalid.");
        config.Validate();

        var model = new ZuneTransformer(config);
        try
        {
            model.load(fullPath);
            model.eval();
            return (model, config);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    private static string GetConfigPath(string checkpointPath) => checkpointPath + ".json";
}
