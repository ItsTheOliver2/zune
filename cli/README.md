# Zune CLI

The Zune command-line application is written in C# and targets .NET 10.

## Build

From the repository root:

```bash
dotnet build cli/Zune.Cli/Zune.Cli.csproj -c Release
```

## Run

```bash
dotnet run --project cli/Zune.Cli -- --help
dotnet run --project cli/Zune.Cli -- --version
dotnet run --project cli/Zune.Cli -- model info
dotnet run --project cli/Zune.Cli -- chat
```

## Publish a self-contained Linux binary

This bundles the .NET runtime, so users do not need to install .NET:

```bash
dotnet publish cli/Zune.Cli/Zune.Cli.csproj \
  --configuration Release \
  --runtime linux-x64 \
  --self-contained true \
  -p:PublishSingleFile=true \
  -p:PublishTrimmed=false \
  --output publish/linux-x64

./publish/linux-x64/zune --help
```

The initial CLI provides command discovery, version reporting, and model status. Chat/inference will become functional when the Zune runtime is integrated.
